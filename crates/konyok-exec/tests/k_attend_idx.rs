// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! `attend` with a selection (`idx`) as second input: kernel `k_attend_idx` against `Brick::eval`
//! on seeded inputs, over key blocks of one and of four positions. The keys before the call are in
//! the cache, two sequences of different length share a call, and the records of the call must hold a
//! dispatch of launcher `attn.attend_idx`. The kernel runs on CubeCL devices only (`KONYOK_EXEC_DEVICE`,
//! else cube-cpu when it is compiled in); without one its tests say that they checked nothing.
//!
//! The reference half pins what a selection means (module doc of the launcher) on the brick itself.
//! Run: `KONYOK_EXEC_DEVICE=cpu cargo test --features konyok-backend/cube-cpu -p konyok-exec
//! --test k_attend_idx`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;

use common::{Built, Case, a, act, i, n, seeded, w};
use konyok_backend::ltrace;
use konyok_cache::{PagedConfig, PagedKvStore, PagedSequenceCache, Unlimited};
use konyok_exec::Dyn;
use konyok_ir::kernel::{Backend, LoadCx, Numerics, SelectCx};
use konyok_ir::ty::{Attrs, Dim, HostVal, SeqRows, VKind, VTy};
use konyok_ir::{BrickRegistry, CallClass, Kernel, KernelRegistry, SeqBucket, TBucket};
use konyok_mdf::resolved::StateTy;
use std::ops::Range;
use std::sync::Mutex;

const LAUNCHER: &str = "attn.attend_idx";
const HEADS: usize = 4;
const KEY_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
/// Ids per row of a selection.
const KEEP: usize = 256;
/// Tokens per page of the paged storage.
const PAGE: usize = 8;
const TOLERANCE: f32 = 1e-5;
/// The value ids of the graph: query, key, value, selection, output.
const QUERY: u32 = 1;
const KEY: u32 = 2;
const VALUE: u32 = 3;
const KEPT: u32 = 4;
const OUT: usize = 5;

/// The launch records are process-wide: one kernel run at a time.
static RECORDS: Mutex<()> = Mutex::new(());

/// Which of the complete blocks a row lists.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Pick {
    /// None: `count` 0, no restriction.
    Empty,
    /// All of them.
    All,
    /// Two of three.
    Sparse,
    /// Two of three, then the block that is still open and one far ahead: those add nothing.
    Ahead,
}

/// One sequence of a call: the keys it holds and the rows it adds.
#[derive(Debug, Clone, Copy)]
struct Span {
    held: usize,
    rows: usize,
}

const fn span(held: usize, rows: usize) -> Span {
    Span { held, rows }
}

/// One call of the `kv_append`, `attend` pair.
#[derive(Debug, Clone)]
struct Setup {
    spans: Vec<Span>,
    block: usize,
    pick: Pick,
    sinks: bool,
    half: bool,
    /// 0: no window.
    window: usize,
    /// Keys and values in shared pages of [`PAGE`] tokens instead of one buffer per sequence.
    paged: bool,
}

impl Setup {
    fn new(spans: &[Span], block: usize, pick: Pick) -> Setup {
        Setup {
            spans: spans.to_vec(),
            block,
            pick,
            sinks: false,
            half: false,
            window: 0,
            paged: false,
        }
    }

    /// The sequences of a call that adds `rows` of each span at `first` of it.
    fn seqs(&self, first: impl Fn(&Span) -> usize, rows: impl Fn(&Span) -> usize) -> Vec<SeqRows> {
        let mut start = 0;
        let mut seqs = Vec::new();
        for (slot, held) in self.spans.iter().enumerate() {
            let count = rows(held);
            if count > 0 {
                seqs.push(SeqRows {
                    rows: start..start + count,
                    pos0: first(held),
                    slot,
                    shift: 0,
                });
            }
            start += count;
        }
        seqs
    }

    /// The selection of the call, one row per query row.
    fn selection(&self) -> HostVal {
        let rows: Vec<Vec<u32>> = self
            .spans
            .iter()
            .flat_map(|held| held.held..held.held + held.rows)
            .map(|position| listed(self.pick, (position + 1) / self.block))
            .collect();
        selection(&rows)
    }
}

/// The blocks `pick` lists when `complete` blocks are complete.
fn listed(pick: Pick, complete: usize) -> Vec<u32> {
    let complete = complete as u32;
    let ahead = [complete, complete + 40];
    (0..complete)
        .filter(|block| match pick {
            Pick::Empty => false,
            Pick::All => true,
            Pick::Sparse | Pick::Ahead => block % 3 != 1,
        })
        .chain(ahead.into_iter().filter(|_| pick == Pick::Ahead))
        .collect()
}

/// The host form of a selection: count, ids, `u32::MAX` padding.
fn selection(rows: &[Vec<u32>]) -> HostVal {
    let mut data = Vec::new();
    for row in rows {
        assert!(row.len() <= KEEP, "{} ids in a row of {KEEP}", row.len());
        data.push(row.len() as u32);
        data.extend(row);
        data.resize(data.len() + KEEP - row.len(), u32::MAX);
    }
    HostVal::U32 {
        shape: vec![rows.len(), 1 + KEEP],
        data,
    }
}

fn floats(host: &HostVal) -> &[f32] {
    match host {
        HostVal::F32 { data, .. } => data,
        other => panic!("not f32: {other:?}"),
    }
}

/// Seeded keys or values `[rows, KEY_HEADS, HEAD_DIM]`, exact in f16 when `half` is set.
fn rows_of(rows: usize, seed: u64, half: bool) -> HostVal {
    let mut data = seeded(rows * KEY_HEADS * HEAD_DIM, seed, 1.0);
    if half {
        for value in &mut data {
            *value = half::f16::from_f32(*value).to_f32();
        }
    }
    HostVal::F32 {
        shape: vec![rows, KEY_HEADS, HEAD_DIM],
        data,
    }
}

/// The graph of `setup` with the inputs of its call; the sequences are those of the call.
fn graph_case(setup: &Setup) -> Case {
    let total: usize = setup.spans.iter().map(|held| held.rows).sum();
    let mut append = n("kv_append", a(&[]), &[KEY, VALUE]);
    append.state = Some(0);
    let mut attrs = a(&[("mask", w("causal")), ("block", i(setup.block as i64))]);
    if setup.window > 0 {
        attrs.push(("window".to_string(), i(setup.window as i64)));
    }
    let mut attend = n("attend", attrs, &[QUERY, KEPT]);
    attend.state = Some(0);
    if setup.sinks {
        attend.w = vec![("sinks", vec![HEADS as u64], seeded(HEADS, 7, 1.0))];
    }
    let mut case = Case::new(
        vec![
            act(&[total, HEADS, HEAD_DIM], 1),
            rows_of(total, 2, setup.half),
            rows_of(total, 3, setup.half),
            setup.selection(),
        ],
        vec![append, attend],
    );
    case.tys[3] = Some(VTy::new(VKind::Idx, &[Dim::T, Dim::C(KEEP as u32)]));
    case.states = vec![StateTy::Kv {
        heads: KEY_HEADS as u64,
        dim: HEAD_DIM as u64,
        round: None,
    }];
    if setup.half {
        case.kv_dtype = konyok_core::DType::F16;
    }
    case.seqs = setup.seqs(|held| held.held, |held| held.rows);
    case
}

/// Host value `host` as value `id` of the graph, on both sides.
fn put(built: &mut Built, id: u32, host: HostVal) {
    let id = id as usize;
    let device = built.e.device.clone();
    built.e.vals[id] = Some(common::to_device(&host, &built.g.vals[id].ty, &device));
    built.host[id] = Some(host);
}

/// Paged caches of one store, one per slot; empty when `setup` is not paged.
fn paged_caches(setup: &Setup, built: &Built) -> Vec<PagedSequenceCache> {
    if !setup.paged {
        return Vec::new();
    }
    let (layout, device) = (&built.layout, &built.e.device);
    let pages = PagedConfig::for_sequences(PAGE, setup.spans.len(), KEEP, 0).unwrap();
    let store = PagedKvStore::new(layout, pages, device, &Unlimited, "test").unwrap();
    let cache = |_| PagedSequenceCache::new(&store, layout, KEEP).unwrap();
    setup.spans.iter().map(cache).collect()
}

/// `setup` built on a device, with the caches its kernels use.
struct Filled {
    built: Built,
    case: Case,
    paged: Vec<PagedSequenceCache>,
}

impl Filled {
    fn run(&mut self, kernel: &dyn Kernel, node: usize) {
        let hit = common::single_match(&self.built.g, node);
        if self.paged.is_empty() {
            common::run_kernel(&mut self.built, &self.case, kernel, &hit);
        } else {
            common::run_kernel_on(&mut self.built, &self.case, kernel, &hit, &mut self.paged);
        }
    }

    /// Node `kv_append` through its kernel and its brick, for the sequences of the case.
    fn append(&mut self) {
        self.run(common::single("kv_append", 2), 0);
        common::host_eval(&mut self.built, &self.case, 0);
    }
}

/// `setup` on `device` up to its `attend` node: the held keys, then the keys of the call.
fn filled(setup: &Setup, device: &str) -> Filled {
    common::link();
    let case = graph_case(setup);
    let opened = konyok_backend::open_with_caps(&device.parse().unwrap()).unwrap();
    let built = common::build_on(&case, opened);
    let paged = paged_caches(setup, &built);
    let mut state = Filled { built, case, paged };
    let held: usize = setup.spans.iter().map(|held| held.held).sum();
    if held > 0 {
        let call = std::mem::replace(&mut state.case.seqs, setup.seqs(|_| 0, |held| held.held));
        put(&mut state.built, KEY, rows_of(held, 4, setup.half));
        put(&mut state.built, VALUE, rows_of(held, 5, setup.half));
        state.append();
        state.case.seqs = call;
        put(&mut state.built, KEY, state.case.ins[1].clone());
        put(&mut state.built, VALUE, state.case.ins[2].clone());
    }
    state.append();
    state
}

/// Brick `attend` on the host state of `built`; `kept` `None`: without the selection input.
fn reference(built: &mut Built, case: &Case, setup: &Setup, kept: Option<HostVal>) -> Vec<f32> {
    let mut attrs = a(&[("mask", w("causal"))]);
    let mut ins = vec![case.ins[0].clone()];
    if let Some(kept) = kept {
        attrs.push(("block".to_string(), i(setup.block as i64)));
        ins.push(kept);
    }
    let outs = BrickRegistry::require("attend")
        .unwrap()
        .eval(
            &Attrs(attrs),
            &ins,
            &[],
            Some(&mut built.hstates[0]),
            &case.seqs,
        )
        .unwrap();
    floats(&outs[0]).to_vec()
}

fn kernel() -> &'static dyn Kernel {
    KernelRegistry::get("k_attend_idx").expect("kernel k_attend_idx registered")
}

fn select(graph: &konyok_ir::ty::Graph) -> SelectCx<'_> {
    SelectCx {
        g: graph,
        class: CallClass {
            t: TBucket::One,
            seqs: SeqBucket::One,
            tapped: false,
            adapters: false,
            chain: false,
            replay: false,
        },
        numerics: Numerics::Exact,
        backend: Backend::Burn,
        caps: None,
    }
}

/// The kernel's output for `setup` on `device`, held against the reference's; the call must have
/// dispatched the launcher.
fn attend(setup: &Setup, device: &str) -> Vec<f32> {
    let _one = common::open_locked(device, &RECORDS);
    let mut state = filled(setup, device);
    let hit = common::single_match(&state.built.g, 1);
    assert!(
        kernel().guard(&hit, &select(&state.built.g)),
        "{setup:?}: the guard refuses the node"
    );
    ltrace::begin();
    state.run(kernel(), 1);
    let records = ltrace::end();
    assert!(
        records
            .iter()
            .any(|call| call.w == LAUNCHER && !call.d.is_empty()),
        "{setup:?} on {device}: no dispatch of {LAUNCHER}"
    );
    let want = common::host_eval(&mut state.built, &state.case, 1);
    let got = state.built.e.vals[OUT].as_ref().unwrap().to_host().unwrap();
    common::same(&format!("{setup:?} on {device}"), &got, &want[0], TOLERANCE);
    floats(&got).to_vec()
}

/// Every setup of `calls` over blocks of one and four keys, on the CubeCL device of the run.
fn check(calls: &[&[Span]], pick: Pick, change: impl Fn(&mut Setup)) {
    if let Some(device) = common::launcher_device() {
        for spans in calls {
            for block in [1, 4] {
                let mut setup = Setup::new(spans, block, pick);
                change(&mut setup);
                attend(&setup, &device);
            }
        }
    }
}

/// Decode calls: one sequence, one that starts empty, two of different length, a few rows at once,
/// and enough keys that the walk of a row is split.
const DECODE: &[&[Span]] = &[
    &[span(37, 1)],
    &[span(0, 1)],
    &[span(37, 1), span(6, 1)],
    &[span(21, 3), span(40, 5)],
    &[span(250, 1)],
    &[span(201, 3), span(130, 1)],
];

#[test]
fn decode_empty() {
    check(DECODE, Pick::Empty, |_| {});
}

/// A row that lists all its complete blocks gives the bits of a row without a restriction (the
/// same keys in the same order), and both are dense attention.
#[test]
fn decode_all_keys_equals_dense() {
    if let Some(device) = common::launcher_device() {
        for spans in DECODE {
            for block in [1, 4] {
                let all = Setup::new(spans, block, Pick::All);
                let listed_all = attend(&all, &device);
                let unrestricted = attend(&Setup::new(spans, block, Pick::Empty), &device);
                assert!(
                    listed_all
                        .iter()
                        .zip(&unrestricted)
                        .all(|(left, right)| left.to_bits() == right.to_bits()),
                    "{all:?} on {device}: all blocks listed differs from no restriction"
                );
                let mut state = filled(&all, "flex");
                let dense = reference(&mut state.built, &state.case, &all, None);
                let host = |data: Vec<f32>| HostVal::F32 {
                    shape: vec![data.len() / (HEADS * HEAD_DIM), HEADS, HEAD_DIM],
                    data,
                };
                common::same("dense", &host(listed_all), &host(dense), TOLERANCE);
            }
        }
    }
}

#[test]
fn decode_sparse() {
    check(DECODE, Pick::Sparse, |_| {});
    check(DECODE, Pick::Ahead, |_| {});
}

#[test]
fn decode_sinks() {
    for pick in [Pick::Empty, Pick::Sparse] {
        check(DECODE, pick, |setup| setup.sinks = true);
    }
}

/// Keys and values stored as f16 are read in place.
#[test]
fn decode_half_keys() {
    check(DECODE, Pick::Sparse, |setup| setup.half = true);
}

/// A window drops keys from the front, inside a listed block too.
#[test]
fn decode_window() {
    for pick in [Pick::Empty, Pick::Sparse] {
        for window in [1, 6, 150] {
            check(DECODE, pick, |setup| setup.window = window);
        }
    }
}

/// Two sequences whose pages alternate in one pool.
#[test]
fn decode_pages() {
    for pick in [Pick::Empty, Pick::Sparse] {
        check(DECODE, pick, |setup| {
            setup.paged = true;
            setup.half = true;
        });
    }
}

/// Nine rows, each with its own list: from an empty cache, behind held keys, and in two sequences.
#[test]
#[ignore = "PERF-101c"]
fn prefill_t9() {
    let calls: &[&[Span]] = &[&[span(0, 9)], &[span(30, 9)], &[span(30, 9), span(5, 9)]];
    for pick in [Pick::Empty, Pick::All, Pick::Sparse] {
        check(calls, pick, |_| {});
    }
    check(calls, Pick::Sparse, |setup| setup.sinks = true);
}

/// The reference output of a one-row call at position 37, the last of 38, over blocks of four, after `change` has
/// edited the host state (`[position][key row, value row]`).
fn at_last_position(kept: Option<HostVal>, change: Option<Range<usize>>) -> Vec<f32> {
    let setup = Setup::new(&[span(37, 1)], 4, Pick::Sparse);
    let Filled {
        mut built, case, ..
    } = filled(&setup, "flex");
    let row = 2 * KEY_HEADS * HEAD_DIM;
    if let Some(positions) = change {
        for value in &mut built.hstates[0].per_seq[0][positions.start * row..positions.end * row] {
            *value += 1.0;
        }
    }
    reference(&mut built, &case, &setup, kept)
}

/// Position 37 sees 38 keys: blocks 0..=8 are complete, keys 36 and 37 are the open tail.
#[test]
fn selection_names_blocks_and_the_tail_stays() {
    let kept = || Some(selection(&[vec![2, 5]]));
    let base = at_last_position(kept(), None);
    for dropped in [0..8, 12..20, 24..36] {
        let same = at_last_position(kept(), Some(dropped.clone()));
        assert_eq!(base, same, "keys {dropped:?} are in no listed block");
    }
    for read in [8..12, 20..24, 36..37, 37..38] {
        let other = at_last_position(kept(), Some(read.clone()));
        assert_ne!(base, other, "keys {read:?} must be read");
    }
}

#[test]
fn empty_selection_and_open_blocks() {
    let dense = at_last_position(None, None);
    let close = |what: &str, got: Vec<f32>| {
        let host = |data| HostVal::F32 {
            shape: vec![1, HEADS, HEAD_DIM],
            data,
        };
        common::same(what, &host(got), &host(dense.clone()), TOLERANCE);
    };
    close(
        "count 0",
        at_last_position(Some(selection(&[vec![]])), None),
    );
    let all: Vec<u32> = (0..9).collect();
    close(
        "all blocks",
        at_last_position(Some(selection(&[all])), None),
    );
    let few = at_last_position(Some(selection(&[vec![2, 5]])), None);
    let open = at_last_position(Some(selection(&[vec![2, 5, 9, 40]])), None);
    assert_eq!(few, open, "blocks that are not complete add nothing");
    assert_ne!(few, dense, "a sparse selection must drop keys");
}

/// A selection is an I32 `[T, 1 + K]` tensor on every device; `u32::MAX` padding survives as -1.
#[test]
fn selection_is_i32_on_the_device() {
    let host = selection(&[vec![0, 3, 9], vec![], (0..KEEP as u32).collect()]);
    let HostVal::U32 { shape, data } = &host else {
        panic!("selection: {host:?}")
    };
    for name in [Some("flex".to_string()), common::launcher_device()]
        .into_iter()
        .flatten()
    {
        let (device, _) = konyok_backend::open_with_caps(&name.parse().unwrap()).unwrap();
        let value = Dyn::idx_from_host(data, shape[1], &device).unwrap();
        assert_eq!(value.rows(), 3);
        assert_eq!(value.idx().unwrap().dtype(), burn::tensor::DType::I32);
        assert_eq!(value.to_host().unwrap(), host, "{name}");
        assert!(value.a2().is_err() && value.ids().is_err());
        assert!(Dyn::idx_from_host(data, shape[1] - 1, &device).is_err());
        assert!(Dyn::idx_from_host(data, 0, &device).is_err());
    }
}

/// No other `attend` kernel takes a node with a selection: they would attend to dropped keys.
#[test]
fn other_kernels_refuse_a_selection() {
    let built = filled(&Setup::new(&[span(6, 1)], 4, Pick::Sparse), "flex").built;
    let hit = common::single_match(&built.g, 1);
    let others: Vec<&'static dyn Kernel> = KernelRegistry::all()
        .into_iter()
        .filter(|kernel| kernel.id().starts_with("k_attend") && kernel.id() != "k_attend_idx")
        .collect();
    assert!(!others.is_empty());
    for other in others {
        assert!(!other.guard(&hit, &select(&built.g)), "{}", other.id());
    }
}

/// Without CubeCL there is no launcher: the load fails, not the first call.
#[test]
fn a_device_without_cubecl_is_refused_at_load() {
    let mut built = filled(&Setup::new(&[span(6, 1)], 4, Pick::Sparse), "flex").built;
    let hit = common::single_match(&built.g, 1);
    let mut load = LoadCx {
        g: &built.g,
        x: &mut built.ld,
    };
    let refused = kernel().prepare(&hit, &mut load);
    assert!(matches!(refused, Err(konyok_core::Error::Unsupported(_))));
}
