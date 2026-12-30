// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Kernel `k_attend_block`: `attend` with one input and `mask: block:N` against `Brick::eval` on
//! seeded inputs. Run: `KONYOK_EXEC_DEVICE=cpu cargo test --features konyok-backend/cube-cpu
//! -p konyok-exec --test k_attend_block`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;

use common::{Built, Case, a, act, i, n, seeded, w};
use konyok_backend::ltrace;
use konyok_ir::kernel::{Backend, Numerics, SelectCx};
use konyok_ir::ty::{Attrs, HostVal, SeqRows};
use konyok_ir::{BrickRegistry, CallClass, Kernel, KernelRegistry, SeqBucket, TBucket};
use konyok_mdf::resolved::{AttrVal, StateTy, Val};
use std::sync::Mutex;

const LAUNCHER: &str = "attn.attend_idx";
const HEADS: usize = 4;
const KEY_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
const TOLERANCE: f32 = 1e-5;
/// The value ids of the graph: query, key, value, output (`kv_append` has no output).
const QUERY: u32 = 1;
const KEY: u32 = 2;
const VALUE: u32 = 3;
const OUT: usize = 4;

/// The launch records are process-wide: one kernel run at a time.
static RECORDS: Mutex<()> = Mutex::new(());

/// One sequence of a call: the keys it holds and the rows it adds.
#[derive(Debug, Clone, Copy)]
struct Span {
    held: usize,
    rows: usize,
}

const fn span(held: usize, rows: usize) -> Span {
    Span { held, rows }
}

/// Seeded keys or values `[rows, KEY_HEADS, HEAD_DIM]`.
fn rows_of(rows: usize, seed: u64) -> HostVal {
    HostVal::F32 {
        shape: vec![rows, KEY_HEADS, HEAD_DIM],
        data: seeded(rows * KEY_HEADS * HEAD_DIM, seed, 1.0),
    }
}

fn floats(host: &HostVal) -> &[f32] {
    match host {
        HostVal::F32 { data, .. } => data,
        other => panic!("not f32: {other:?}"),
    }
}

/// Host value `host` as value `id` of the graph, on both sides.
fn put(built: &mut Built, id: u32, host: HostVal) {
    let id = id as usize;
    let device = built.e.device.clone();
    built.e.vals[id] = Some(common::to_device(&host, &built.g.vals[id].ty, &device));
    built.host[id] = Some(host);
}

/// The sequences of a call: one per span, contiguous rows, `pos0` and the count from `first`
/// and `rows`.
fn seqs_of(
    spans: &[Span],
    first: impl Fn(&Span) -> usize,
    rows: impl Fn(&Span) -> usize,
) -> Vec<SeqRows> {
    let mut start = 0;
    let mut seqs = Vec::new();
    for (slot, held) in spans.iter().enumerate() {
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

/// The `kv_append` + `attend` graph of one call; the sequences are those of the call.
fn case_of(
    block: usize,
    window: Option<usize>,
    from_block: bool,
    sinks: bool,
    spans: &[Span],
) -> Case {
    let total: usize = spans.iter().map(|held| held.rows).sum();
    let mut append = n("kv_append", a(&[]), &[KEY, VALUE]);
    append.state = Some(0);
    let mut attrs = a(&[("mask", w(&format!("block:{block}")))]);
    if let Some(window) = window {
        attrs.push(("window".to_string(), i(window as i64)));
    }
    if from_block {
        attrs.push((
            "window_from_block".to_string(),
            AttrVal::Val(Val::Bool(true)),
        ));
    }
    let mut attend = n("attend", attrs, &[QUERY]);
    attend.state = Some(0);
    if sinks {
        attend.w = vec![("sinks", vec![HEADS as u64], seeded(HEADS, 7, 1.0))];
    }
    let mut case = Case::new(
        vec![
            act(&[total, HEADS, HEAD_DIM], 1),
            rows_of(total, 2),
            rows_of(total, 3),
        ],
        vec![append, attend],
    );
    case.states = vec![StateTy::Kv {
        heads: KEY_HEADS as u64,
        dim: HEAD_DIM as u64,
        round: None,
    }];
    case.seqs = seqs_of(spans, |held| held.held, |held| held.rows);
    case
}

/// `case_of` built on a device, with the caches its kernels use.
struct Filled {
    built: Built,
    case: Case,
}

impl Filled {
    /// Node 0 (`kv_append`) through its kernel and the brick, for the case's sequences.
    fn append(&mut self) {
        let hit = common::single_match(&self.built.g, 0);
        common::run_kernel(
            &mut self.built,
            &self.case,
            common::single("kv_append", 2),
            &hit,
        );
        common::host_eval(&mut self.built, &self.case, 0);
    }
}

/// The case of `spans` on `device` up to its `attend` node: the held keys appended at position 0,
/// then the call's rows at their `pos0`.
fn filled(
    block: usize,
    window: Option<usize>,
    from_block: bool,
    sinks: bool,
    spans: &[Span],
    device: &str,
) -> Filled {
    common::link();
    let case = case_of(block, window, from_block, sinks, spans);
    let opened = konyok_backend::open_with_caps(&device.parse().unwrap()).unwrap();
    let built = common::build_on(&case, opened);
    let mut state = Filled { built, case };
    let held: usize = spans.iter().map(|held| held.held).sum();
    if held > 0 {
        let call = std::mem::replace(
            &mut state.case.seqs,
            seqs_of(spans, |_| 0, |held| held.held),
        );
        put(&mut state.built, KEY, rows_of(held, 4));
        put(&mut state.built, VALUE, rows_of(held, 5));
        state.append();
        state.case.seqs = call;
        put(&mut state.built, KEY, state.case.ins[1].clone());
        put(&mut state.built, VALUE, state.case.ins[2].clone());
    }
    state.append();
    state
}

fn kernel() -> &'static dyn Kernel {
    KernelRegistry::get("k_attend_block").expect("kernel k_attend_block registered")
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

/// The kernel's output for the filled call against the brick's; the call must have dispatched the
/// launcher.
fn attend(state: &mut Filled, device: &str) -> Vec<f32> {
    let hit = common::single_match(&state.built.g, 1);
    assert!(
        kernel().guard(&hit, &select(&state.built.g)),
        "on {device}: the guard refuses the node"
    );
    ltrace::begin();
    common::run_kernel(&mut state.built, &state.case, kernel(), &hit);
    let records = ltrace::end();
    assert!(
        records
            .iter()
            .any(|call| call.w == LAUNCHER && !call.d.is_empty()),
        "on {device}: no dispatch of {LAUNCHER}"
    );
    let want = common::host_eval(&mut state.built, &state.case, 1);
    let got = state.built.e.vals[OUT].as_ref().unwrap().to_host().unwrap();
    common::same("k_attend_block", &got, &want[0], TOLERANCE);
    floats(&got).to_vec()
}

/// The brick with `mask: causal` on the filled host state.
fn causal_reference(state: &mut Filled) -> Vec<f32> {
    let outs = BrickRegistry::require("attend")
        .unwrap()
        .eval(
            &Attrs(a(&[("mask", w("causal"))])),
            &[state.case.ins[0].clone()],
            &[],
            Some(&mut state.built.hstates[0]),
            &state.case.seqs,
        )
        .unwrap();
    floats(&outs[0]).to_vec()
}

/// Every row sees the prefix and its own block, later rows of the block included.
#[test]
fn block_sees_prefix_and_itself() {
    if let Some(device) = common::launcher_device() {
        let _one = common::open_locked(&device, &RECORDS);
        for block in [4, 8, 16] {
            for (held, rows) in [(0, 16), (37, 16), (37, 5), (200, 8)] {
                let spans = [span(held, rows)];
                let mut state = filled(block, None, false, false, &spans, &device);
                let got = attend(&mut state, &device);
                if block == 4 && (held, rows) == (37, 16) {
                    let causal = causal_reference(&mut state);
                    let first = HEADS * HEAD_DIM;
                    assert!(
                        got[..first]
                            .iter()
                            .zip(&causal[..first])
                            .any(|(left, right)| (left - right).abs() > 1e-3),
                        "row 0 of the block call equals the causal reference"
                    );
                }
            }
        }
    }
}

/// The window counts back from the block's end; with `window_from_block` it counts the block's
/// own rows too.
#[test]
fn window_counts_back_from_the_block_end() {
    if let Some(device) = common::launcher_device() {
        let _one = common::open_locked(&device, &RECORDS);
        let spans = [span(37, 6)];
        for block in [4, 16] {
            for window in [1, 6, 150] {
                for from_block in [false, true] {
                    let mut state = filled(block, Some(window), from_block, false, &spans, &device);
                    attend(&mut state, &device);
                }
            }
        }
    }
}

/// The form of the block drafter: a block of 16 rows, a window that counts the block's rows, and
/// the sink logits in the softmax.
#[test]
fn sinks_join_the_softmax() {
    if let Some(device) = common::launcher_device() {
        let _one = common::open_locked(&device, &RECORDS);
        let spans = [span(37, 5)];
        let mut state = filled(16, Some(20), true, true, &spans, &device);
        attend(&mut state, &device);
    }
}

/// Two sequences of one call: each sequence's blocks start at its own first row.
#[test]
fn two_sequences_have_their_own_blocks() {
    if let Some(device) = common::launcher_device() {
        let _one = common::open_locked(&device, &RECORDS);
        let spans = [span(21, 5), span(40, 7)];
        let mut state = filled(4, None, false, false, &spans, &device);
        attend(&mut state, &device);
    }
}

/// The guards do not overlap: `k_attend_block` refuses the masks it does not run, and of all
/// `k_attend` kernels only it takes a `block:4` node.
#[test]
fn guards_do_not_overlap() {
    common::link();
    let spans = [span(6, 1)];
    for mask in ["causal", "none", "window:3"] {
        let mut case = case_of(4, None, false, false, &spans);
        case.nodes[1].attrs = a(&[("mask", w(mask))]);
        let built = common::build_on(
            &case,
            konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap(),
        );
        let hit = common::single_match(&built.g, 1);
        assert!(
            !kernel().guard(&hit, &select(&built.g)),
            "k_attend_block accepts mask {mask:?}"
        );
    }
    let built = common::build_on(
        &case_of(4, None, false, false, &spans),
        konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap(),
    );
    let hit = common::single_match(&built.g, 1);
    let taking: Vec<&str> = KernelRegistry::all()
        .into_iter()
        .filter(|kernel| kernel.id().starts_with("k_attend"))
        .filter(|kernel| kernel.guard(&hit, &select(&built.g)))
        .map(|kernel| kernel.id())
        .collect();
    assert_eq!(taking, ["k_attend_block"]);
}
