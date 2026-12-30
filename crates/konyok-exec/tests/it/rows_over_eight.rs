// SPDX-License-Identifier: Apache-2.0

//! A decode call of more than eight sequences (`plan::opts::CALL_ROWS`): every row runs the decode
//! kernels of a call of at most eight rows, so it keeps the bits of its solo run, and the work that
//! takes any number of rows stays one launch. Launch lists only: nothing runs on a device.

#![cfg(target_vendor = "apple")]

use crate::{m3, mk_q, plugged};

use konyok_core::Result;
use konyok_exec::metal::cube::CubeEntryRegistry;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_exec::plan::opts::CALL_ROWS;
use konyok_exec::plan::run::{CallKind, PlanModel};
use konyok_ir::kernel::{BufRef, Encoder, HostJob, Launch, LoadCx, PsoId, StepCx};
use konyok_ir::ty::SeqRows;
use konyok_ir::{Kernel, KernelRegistry, SeqBucket};
use std::collections::BTreeSet;

/// The kernels of a decode step.
const STEP: [&str; 10] = [
    "q_embed", "q_ple", "q_hc", "q_gdn", "q_attn", "q_router", "q_moe", "q_last", "q_rows",
    "q_pick",
];
/// The words a launch can carry inline.
const INFO_WORDS: usize = 512;

/// A decode call of one row per slot, every slot's state in one buffer.
struct Call {
    trace: TraceEnc,
    whole: StepCx,
    current: StepCx,
    focused: Option<usize>,
    seqs: Vec<SeqRows>,
    tokens: Vec<Vec<u32>>,
    entries: Vec<String>,
}

impl Call {
    fn new(row: &m3::Row, slots: usize) -> Call {
        let mut whole = m3::step(slots.min(8), 0, row.max_t, row.max_ctx);
        whole.nt = slots;
        whole.want = (0..slots as u32).collect();
        whole.class.seqs = SeqBucket::Many;
        let seqs = (0..slots)
            .map(|slot| SeqRows {
                rows: slot..slot + 1,
                pos0: 3 + slot,
                slot,
                shift: 0,
            })
            .collect();
        Call {
            trace: TraceEnc::new(whole.clone(), None),
            current: whole.clone(),
            whole,
            focused: None,
            seqs,
            tokens: (0..slots).map(|slot| vec![7; 4 + slot]).collect(),
            entries: Vec::new(),
        }
    }

    /// A call of one sequence: `rows` drafts, or `rows` tokens of its prompt.
    fn alone(row: &m3::Row, rows: usize) -> Call {
        let mut call = Call::new(row, 1);
        call.whole = m3::step(rows, 0, row.max_t.max(rows), row.max_ctx);
        call.whole.want = (0..rows.min(8) as u32).collect();
        call.current = call.whole.clone();
        call.trace = TraceEnc::new(call.whole.clone(), None);
        call.seqs[0].rows = 0..rows;
        call.tokens = vec![vec![7; 4 + rows]];
        call
    }

    fn entry(&mut self, name: &str, pipeline: PsoId) {
        let at = pipeline as usize;
        if at == self.entries.len() {
            self.entries.push(name.to_owned());
        }
        assert_eq!(self.entries[at], name);
    }
}

impl Encoder for Call {
    fn step(&self) -> &StepCx {
        &self.current
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        let pipeline = self.trace.pso(entry)?;
        self.entry(entry, pipeline);
        Ok(pipeline)
    }
    fn pso_src(&mut self, entry: &str, src: &str) -> Result<PsoId> {
        let pipeline = self.trace.pso_src(entry, src)?;
        self.entry(entry, pipeline);
        Ok(pipeline)
    }
    fn launch(&mut self, launch: Launch) {
        self.trace.launch(launch);
    }
    fn write(&mut self, to: BufRef, data: &[u8]) -> Result<()> {
        self.trace.write(to, data)
    }
    fn commit(&mut self) {}
    fn barrier(&mut self) {}
    fn wait(&mut self, _event: u8, _value: u64) {}
    fn signal(&mut self, _event: u8, _value: u64) {}
    fn host(&mut self, _job: HostJob) -> Result<()> {
        panic!("a host island in a decode call");
    }
    fn at_start(&mut self, _uses: &[BufRef], _job: HostJob) -> Result<()> {
        Ok(())
    }
    fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
        self.trace.regs(key)
    }
    fn tap(&mut self, _: &str, _: i32, _: BufRef, _: usize, _: usize) -> Result<()> {
        Ok(())
    }
    fn history(&self) -> &[u32] {
        &self.tokens[self.focused.unwrap_or(0)]
    }
    fn seqs(&self) -> &[SeqRows] {
        &self.seqs
    }
    fn focus(&mut self, place: Option<usize>) -> Result<()> {
        self.focused = place;
        self.current = self.whole.clone();
        if let Some(place) = place {
            self.current.nt = self.seqs[place].rows.len();
            self.current.p0 = self.seqs[place].pos0;
        }
        Ok(())
    }
    fn state_delta(&mut self, _state: BufRef) -> Option<u64> {
        let slot = self.focused.map_or(0, |place| self.seqs[place].slot);
        Some(4096 * slot as u64)
    }
}

/// Each launch of the matches of `kernel` on `row` in a call of `slots` slots, with its pipeline.
fn launches(row: &m3::Row, kernel: &str, slots: usize) -> Vec<(String, Launch)> {
    launches_on(row, kernel, slots, false, false)
}

/// [`launches`] of a call that may round its products (`fast`), on a GPU with or without matrix
/// `units`.
fn launches_on(
    row: &m3::Row,
    kernel: &str,
    slots: usize,
    fast: bool,
    units: bool,
) -> Vec<(String, Launch)> {
    emitted(row, kernel, slots, units, || {
        let mut call = Call::new(row, slots);
        call.whole.fast = fast;
        call.current.fast = fast;
        call
    })
}

/// Each launch of the matches of `kernel` on `row` in calls made by `call`, which hold up to `rows`
/// rows.
fn emitted(
    row: &m3::Row,
    kernel: &str,
    rows: usize,
    units: bool,
    call: impl Fn() -> Call,
) -> Vec<(String, Launch)> {
    let found: &'static dyn Kernel = KernelRegistry::require(kernel).unwrap();
    let mut load = mk_q::load_of(row, row.max_t.max(rows));
    load.set_call_rows(rows);
    load.set_tops(units);
    let mut out = Vec::new();
    for (_, matched) in mk_q::matches(row, kernel) {
        let mut context = LoadCx {
            g: &row.g,
            x: &mut load,
        };
        let part = found.prepare(&matched, &mut context).unwrap();
        let mut call = call();
        found.emit(&matched, &part, &mut call).unwrap();
        let named = call.trace.launches().iter().map(|launch| {
            let entry = call.entries[launch.pso as usize].clone();
            (entry, launch.clone())
        });
        out.extend(named);
    }
    out
}

/// A Q8_0 GEMV of a call of eight rows whose weight rows are long: a wide call reads the weight once,
/// with the bits of the narrow launch (`cube_weight_rows`).
fn long(entry: &str, launch: &Launch) -> bool {
    entry.starts_with("q_gemvt_q8_")
        && launch.params[0] >= 16 * (launch.params[1] + launch.params[2])
}

/// The launches that take at most eight rows, one per group.
fn grouped(entry: &str, launch: &Launch) -> bool {
    let narrow = ["q_gemvt_q8_", "gemv_rows_q6k_"];
    narrow.iter().any(|name| entry.starts_with(name)) && !long(entry, launch)
}

/// The fewest rows of a call that runs its experts for two rows at once (`PAIRED_ROWS` in `mk/q.rs`).
const PAIRED: usize = 16;

/// The kernel that runs the experts row by row with the bits of `entry`, which runs them for two rows
/// at once (`cube_weight_rows`); `None`: a launch only the latter need.
fn by_row(entry: &str) -> Option<String> {
    if entry == "couple_pairs" || entry == "add_experts" {
        None
    } else if let Some(format) = entry.strip_prefix("gate_experts_") {
        Some(format!("swiglu_shared_rows_{format}"))
    } else if let Some(name) = entry.strip_prefix("project_experts_") {
        let (format, parts) = name.split_at(3);
        Some(format!("down_rows_{format}_q8{parts}"))
    } else {
        Some(entry.to_owned())
    }
}

/// The pipelines of a call, as a wide call that runs its experts row by row names them.
fn entries(list: &[(String, Launch)]) -> BTreeSet<String> {
    list.iter()
        .filter_map(|(entry, launch)| {
            if long(entry, launch) {
                Some("gemv_rounds_q8".to_owned())
            } else {
                by_row(entry)
            }
        })
        .collect()
}

/// A call of 12, 16 or 32 slots uses the pipelines of the calls of 8 and of its last group
/// ([`entries`]), and no other: those are the ones whose rows are checked against solo runs.
#[test]
fn wide_calls_use_the_kernels_of_narrow_ones() {
    for name in mk_q::ROWS {
        let row = m3::row(name);
        for kernel in STEP {
            let (eight, four) = (launches(&row, kernel, 8), launches(&row, kernel, 4));
            for slots in [12, 16, CALL_ROWS] {
                let wide = launches(&row, kernel, slots);
                let known: BTreeSet<String> = if slots % 8 == 0 {
                    entries(&eight)
                } else {
                    &entries(&eight) | &entries(&four)
                };
                assert_eq!(entries(&wide), known, "{name} {kernel}: {slots} slots");
                assert!(
                    wide.iter()
                        .all(|(_, launch)| launch.params.len() <= INFO_WORDS)
                );
            }
        }
    }
}

/// Only the kernels of at most eight rows launch once per group; each other launch of a step takes
/// every row of the call.
#[test]
fn only_grouped_kernels_launch_again() {
    for name in mk_q::ROWS {
        let row = m3::row(name);
        for kernel in STEP {
            let eight = launches(&row, kernel, 8);
            let count = |list: &[(String, Launch)], in_groups: bool| {
                list.iter()
                    .filter(|(entry, _)| by_row(entry).is_some())
                    .filter(|(entry, launch)| grouped(entry, launch) == in_groups)
                    .count()
            };
            for groups in [2, 4] {
                let wide = launches(&row, kernel, 8 * groups);
                let what = format!("{name} {kernel}: {groups} groups");
                assert_eq!(count(&wide, false), count(&eight, false), "{what}");
                assert_eq!(count(&wide, true), groups * count(&eight, true), "{what}");
            }
        }
    }
}

/// The drafts of one sequence read a large weight once. The rows of a prompt keep the
/// matrix products: a kernel that reads the weight once for decode rows never runs for them.
#[test]
fn drafts_of_one_sequence_share_a_read_and_a_prompt_keeps_its_products() {
    let row = m3::row("q4-t8");
    let read_once = |kernel: &str, rows: usize| -> Vec<u64> {
        let list = emitted(&row, kernel, rows, false, || Call::alone(&row, rows));
        assert!(!list.is_empty(), "{kernel}: {rows} rows");
        list.iter()
            .filter(|(entry, _)| entry.starts_with("gemv_rows_"))
            .map(|(_, launch)| launch.params[7])
            .collect()
    };
    for rows in 2..=8 {
        assert_eq!(read_once("q_pick", rows), [rows as u64], "{rows} drafts");
    }
    for kernel in ["q_ple", "q_attn", "q_gdn"] {
        assert_eq!(read_once(kernel, 64), [0u64; 0], "{kernel}");
    }
}

/// The groups of a weight cover the rows of the call, each row once.
#[test]
fn groups_cover_every_row() {
    let row = m3::row("q4-t8");
    let picked = launches(&row, "q_pick", 19);
    let head: Vec<&Launch> = picked
        .iter()
        .filter(|(entry, _)| entry.starts_with("gemv_rows_q6k_"))
        .map(|(_, launch)| launch)
        .collect();
    let rows: Vec<u64> = head.iter().map(|launch| launch.params[7]).collect();
    assert_eq!(rows, [8, 8, 3]);
    for (at, stride) in [(1, head[0].params[0]), (2, head[0].params[1])] {
        let starts: Vec<u64> = head
            .iter()
            .map(|launch| (launch.bufs[at].off - head[0].bufs[at].off) / (4 * stride))
            .collect();
        assert_eq!(starts, [0, 8, 16], "buffer {at}");
    }
}

/// The up projection of the streams takes every row of a call in one launch per site.
#[test]
fn up_projections_take_every_row() {
    let row = m3::row("q4-t8");
    let up = |slots: usize| -> Vec<u64> {
        let mixed = launches(&row, "q_hc", slots);
        let up = mixed
            .iter()
            .filter(|(entry, _)| entry.starts_with("q_hc_upmix_"));
        up.map(|(_, launch)| launch.params[4]).collect()
    };
    let sites = up(8).len();
    assert!(sites > 0);
    for slots in [8, 12, CALL_ROWS] {
        assert_eq!(up(slots), vec![slots as u64; sites], "{slots} slots");
    }
}

/// A call that rounds its products rounds the up projection too and mixes from the stored gates, which
/// hold every row; an exact call and one on a device without the products keep the staged kernel.
#[test]
fn rounding_calls_multiply_the_up_projection() {
    let row = m3::row("q4-t8");
    let count = |list: &[(String, Launch)], name: &str| {
        list.iter()
            .filter(|(entry, _)| entry.starts_with(name))
            .count()
    };
    let sites = count(&launches(&row, "q_hc", 8), "q_hc_upmix_");
    assert!(sites > 0);
    for (slots, fast, units) in [
        (WIDE - 1, true, true),
        (WIDE, false, true),
        (CALL_ROWS, false, true),
        (CALL_ROWS, true, false),
    ] {
        let list = launches_on(&row, "q_hc", slots, fast, units);
        assert_eq!(
            count(&list, "q_hc_upmix_"),
            sites,
            "{slots} slots, fast {fast}"
        );
        assert_eq!(count(&list, "q_hc_mixed"), 0, "{slots} slots, fast {fast}");
    }
    for slots in [WIDE, 32, 64, CALL_ROWS] {
        let list = launches_on(&row, "q_hc", slots, true, true);
        assert_eq!(count(&list, "q_hc_upmix_"), 0, "{slots} slots");
        let mixes: Vec<usize> = (0..list.len())
            .filter(|&at| list[at].0 == "q_hc_mixed")
            .collect();
        assert_eq!(mixes.len(), sites, "{slots} slots");
        for at in mixes {
            let (mix, (entry, product)) = (&list[at].1, &list[at - 1]);
            assert!(entry.starts_with("half_kq_gemm_"), "{entry}");
            let gates = mix.params[0] * mix.params[1] * slots as u64 * 4;
            assert_eq!(product.params[1], slots as u64);
            assert_eq!(product.bufs[3].id, mix.bufs[1].id);
            assert!(mix.bufs[1].len >= gates, "{slots} slots");
            assert_eq!(mix.grid[1] as usize, slots);
        }
    }
}

/// The router's per-row counters hold every row of the widest call.
#[test]
fn counters_hold_every_row() {
    let row = m3::row("q4-t8");
    for slots in [8, 16, CALL_ROWS] {
        let routed = launches(&row, "q_router", slots);
        let (_, launch) = routed
            .iter()
            .find(|(entry, _)| entry == "q_router_route")
            .unwrap();
        assert_eq!(launch.grid[2], slots as u32);
        assert!(launch.bufs[7].len >= 4 * slots as u64, "{slots} slots");
    }
}

/// A call runs its experts for two rows at once from [`PAIRED`] rows on, exact or not.
#[test]
fn experts_are_paired_from_one_width() {
    let row = m3::row("q4-t8");
    let layers = mk_q::matches(&row, "q_moe").len();
    for (slots, fast) in [
        (1, false),
        (8, false),
        (PAIRED - 1, false),
        (PAIRED, false),
        (WIDE, true),
        (CALL_ROWS, false),
    ] {
        let list = launches_on(&row, "q_moe", slots, fast, true);
        for (entry, count) in [
            ("couple_pairs", 1),
            ("add_experts", 1),
            ("gate_experts_", 1),
            ("project_experts_", 1),
        ] {
            let found = list.iter().filter(|(name, _)| name.starts_with(entry));
            let wanted = if slots >= PAIRED { count * layers } else { 0 };
            assert_eq!(found.count(), wanted, "{slots} slots: {entry}");
        }
    }
}

/// One launch gates the experts of every row, however many rows the call has.
#[test]
fn experts_of_every_row_share_a_launch() {
    let row = m3::row("q4-t8");
    let layers = mk_q::matches(&row, "q_moe").len();
    for slots in [8, 16, CALL_ROWS] {
        let gated: Vec<Launch> = launches(&row, "q_moe", slots)
            .into_iter()
            .filter_map(|(entry, launch)| Some((by_row(&entry)?, launch)))
            .filter(|(entry, _)| entry.starts_with("swiglu_shared_rows_"))
            .map(|(_, launch)| launch)
            .collect();
        assert_eq!(gated.len(), layers);
        for launch in gated {
            let experts = launch.params[6];
            assert_eq!(u64::from(launch.grid[2]), slots as u64 * experts + 1);
        }
    }
}

/// The launches of the experts' output projections of a call of `slots` slots.
fn projections(slots: usize) -> Vec<(String, Launch)> {
    launches(&m3::row("q4-t8"), "q_moe", slots)
        .into_iter()
        .filter_map(|(entry, launch)| Some((by_row(&entry)?, launch)))
        .filter(|(entry, _)| {
            !entry.starts_with("swiglu_shared_rows_") && !entry.starts_with("q_glu2_")
        })
        .collect()
}

/// A layer reads the shared expert's output weights in one launch for all rows, then the routed
/// experts' in one more, which has the weight tiles of the one-row launch for each row, or for each
/// expert of a row.
#[test]
fn output_projections_cover_every_row() {
    let layers = mk_q::matches(&m3::row("q4-t8"), "q_moe").len();
    let alone = projections(1);
    assert_eq!(alone.len(), layers);
    for slots in [2, 8, CALL_ROWS] {
        let list = projections(slots);
        assert_eq!(list.len(), 2 * layers, "{slots} slots");
        for (pair, (_, one)) in list.chunks(2).zip(&alone) {
            let (shared, routed) = (&pair[0], &pair[1]);
            assert_eq!(shared.0, "gemv_rows_q8_tiles");
            assert_eq!(shared.1.params[7], slots as u64);
            assert!(routed.0.starts_with("down_rows_"), "{}", routed.0);
            let slices = if slots >= PAIRED {
                slots * one.params[4] as usize
            } else {
                slots
            };
            assert_eq!(routed.1.grid[2] as usize, slices);
            let parts: u64 = routed
                .0
                .split('_')
                .nth(4)
                .map_or(1, |count| count.parse().unwrap());
            let columns = routed.1.params[0];
            assert_eq!(parts, (1024 / columns).max(1), "{columns} columns");
            assert_eq!(routed.1.grid[0], one.grid[0].div_ceil(parts as u32));
        }
    }
}

/// In a call of one sequence the output projections keep their kernel.
#[test]
fn one_sequence_keeps_its_output_projections() {
    for (entry, _) in projections(1) {
        assert!(entry.starts_with("q_down_"), "{entry}");
    }
}

/// Entry, grid and words of every launch of a decode step.
fn step(row: &m3::Row, slots: usize, fast: bool, units: bool) -> Vec<(String, Launch)> {
    STEP.iter()
        .flat_map(|kernel| launches_on(row, kernel, slots, fast, units))
        .collect()
}

fn shapes(list: &[(String, Launch)]) -> Vec<(&str, [u32; 3], &[u64])> {
    list.iter()
        .map(|(entry, launch)| (entry.as_str(), launch.grid, &launch.params[..]))
        .collect()
}

/// The fewest rows of a call that rounds (`PRODUCT_ROWS` in `mk/q.rs`).
const WIDE: usize = 24;
/// The fewest rows of a call that rounds the products of its experts (`EXPERT_PRODUCT_ROWS`).
const WIDE_EXPERTS: usize = 40;

/// A call that may round keeps the launches of an exact one where those are faster (fewer rows than
/// [`WIDE`]) and where the GPU has no matrix units.
#[test]
fn a_fast_call_rounds_only_when_it_is_wide() {
    let row = m3::row("q4-t8");
    for (slots, units) in [(8, true), (WIDE - 1, true), (CALL_ROWS, false)] {
        let (exact, fast) = (
            step(&row, slots, false, units),
            step(&row, slots, true, units),
        );
        assert_eq!(shapes(&fast), shapes(&exact), "{slots} slots");
    }
}

/// From [`WIDE`] rows on such a call runs the matrix products, from [`WIDE_EXPERTS`] on also for its
/// experts, all of them `#[cube]` kernels, and an exact call of as many rows none.
#[test]
fn a_wide_fast_call_runs_registered_products() {
    let row = m3::row("q4-t8");
    let product = |entry: &str| entry.starts_with("half_") || entry.starts_with("konyok_");
    for slots in [WIDE, 32, WIDE_EXPERTS - 1, WIDE_EXPERTS, CALL_ROWS] {
        let exact = step(&row, slots, false, true);
        assert!(!exact.iter().any(|(entry, _)| product(entry)));
        let fast = step(&row, slots, true, true);
        assert!(
            fast.iter()
                .any(|(entry, _)| entry.starts_with("half_kq_gemm_"))
        );
        assert_eq!(
            fast.iter()
                .any(|(entry, _)| entry.starts_with("half_moe_gemm_")),
            slots >= WIDE_EXPERTS,
            "{slots} slots"
        );
        let text: BTreeSet<&str> = fast
            .iter()
            .map(|(entry, _)| entry.as_str())
            .filter(|entry| CubeEntryRegistry::get(entry).is_none())
            .collect();
        assert!(text.is_empty(), "{slots} slots: Metal text: {text:?}");
    }
}

/// The pipelines of the head's pass over one row of each of 32 requests, on a GPU with or without
/// matrix `units`; the head is open before the model learns which it is.
fn head_pass(units: bool) -> BTreeSet<String> {
    const REQUESTS: usize = 32;
    let source = plugged::header();
    let resolved = m3::resolve("qwen4exp", source.as_ref());
    let mut model = PlanModel::header(resolved, source, 64, 512).unwrap();
    model.set_call_rows(REQUESTS);
    model.set_tops(units);
    let mut call = Call::new(&m3::row(mk_q::ROWS[0]), REQUESTS);
    for step in [&mut call.whole, &mut call.current] {
        (step.max_t, step.max_ctx, step.fast) = (64, 512, true);
    }
    let passes = model.mtp_drafts(3, 1).unwrap();
    *call.regs("q.mtp.pass") = passes[0].1;
    model.emit(CallKind::Draft, &mut call).unwrap();
    call.entries.into_iter().collect()
}

/// A wide pass of the head runs the matrix products of the trunk's calls where the GPU has the units.
#[test]
fn a_wide_head_pass_runs_the_products_of_the_trunk() {
    let by_rows = |entry: &String| entry.starts_with("gemv_rows_") || entry.starts_with("q_gemvt_");
    assert!(head_pass(false).iter().any(by_rows));
    let left: Vec<String> = head_pass(true).into_iter().filter(by_rows).collect();
    assert!(left.is_empty(), "{left:?}");
}
