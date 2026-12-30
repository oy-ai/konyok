// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The eager kernels over the shared device launchers (`src/eager/launch.rs`): each equals
//! `Brick::eval` on seeded inputs for one row and for nine, two runs are bit-identical, and the
//! launch record proves which path ran: the launcher on a CubeCL device, the brick on the host
//! elsewhere (without a configured device, both are checked). A kernel with a conv history runs two
//! sequences with different histories, and a call of nine rows equals a call of four and one of
//! five.
//!
//! Run on the CubeCL CPU runtime: `KONYOK_EXEC_DEVICE=cpu cargo test --features
//! konyok-backend/cube-cpu -p konyok-exec --test k_launched -- --test-threads=1`; without
//! `KONYOK_EXEC_DEVICE` on flex and on the CubeCL device that is compiled in.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;

use burn::tensor::{Tensor, TensorData};
use common::{Case, N, a, act, f, seeded, w};
use konyok_backend::ltrace::{self, Rec};
use konyok_exec::Dyn;
use konyok_graph::SequenceCache;
use konyok_ir::kernel::{Backend, Numerics};
use konyok_ir::ty::{HostVal, SeqRows};
use konyok_ir::{CallClass, SelectCx, SeqBucket, TBucket};
use konyok_mdf::resolved::StateTy;
use std::ops::Range;
use std::sync::Mutex;

/// The tolerance of `tests/c_hc_post.rs`, relative to `max(|want|, 1)`.
const EXACT_TOLERANCE: f32 = 1e-6;

/// Streams and stream width: a small odd shape and Qwen4's.
const SHAPES: [[usize; 2]; 2] = [[3, 37], [4, 2048]];
const ROWS: [usize; 2] = [1, 9];

type Attributes = Vec<(String, konyok_mdf::resolved::AttrVal)>;

/// The launch record is one per process.
static RECORDER: Mutex<()> = Mutex::new(());

/// The devices of a run: the configured one, and the launchers' device where that is another one.
fn devices() -> Vec<String> {
    let mut names = vec![common::device_name()];
    names.extend(common::launcher_device());
    names.dedup();
    names
}

/// What a kernel run left: the node's output, the history of every slot, the launches and whether
/// the device is a CubeCL one.
struct Outcome {
    on_cube: bool,
    output: HostVal,
    histories: Vec<Vec<f32>>,
    records: Vec<Rec>,
}

/// The case's only node through its eager kernel on the device `name`, slot `s` starting from
/// `histories[s]` (none: fresh).
fn launched(name: &str, case: &Case, histories: &[Vec<f32>]) -> Outcome {
    let (opened, _one) = common::open_locked(name, &RECORDER);
    let on_cube = opened.1.cubecl_kernels;
    let mut built = common::build_on(case, opened);
    let device = built.ld.device.clone();
    for (cache, history) in built.caches.iter_mut().zip(histories) {
        let window = Tensor::from_data(
            TensorData::new(history.clone(), [1, history.len()]),
            &device,
        );
        let cells = Tensor::zeros([1, 1, 0], &device);
        cache.state(0).unwrap().set(window, cells).unwrap();
    }
    let root = &built.g.nodes[0];
    let (kernel, output) = (common::single(root.op, root.ins.len()), root.outs[0]);
    let found = common::single_match(&built.g, 0);
    assert!(guard(case, |_| ()), "{}: the guard refuses", kernel.id());
    ltrace::begin();
    common::run_kernel(&mut built, case, kernel, &found);
    let output = built.e.vals[output as usize].as_ref().map(Dyn::to_host);
    let records = ltrace::end();
    let mut histories = Vec::new();
    if !case.states.is_empty() {
        for cache in &mut built.caches {
            let (window, _) = cache.state(0).unwrap().get().unwrap().unwrap();
            histories.push(konyok_ops::tensor::to_host(window).unwrap());
        }
    }
    Outcome {
        on_cube,
        output: output.unwrap().unwrap(),
        histories,
        records,
    }
}

/// What the guard of the node's kernel says after `edit` changed the node's attributes.
fn guard(case: &Case, edit: impl FnOnce(&mut Attributes)) -> bool {
    let mut graph = common::build(case).g;
    let root = &mut graph.nodes[0];
    let kernel = common::single(root.op, root.ins.len());
    edit(&mut root.attrs.0);
    let class = CallClass {
        t: TBucket::One,
        seqs: SeqBucket::One,
        tapped: false,
        adapters: false,
        chain: false,
        replay: false,
    };
    let select = SelectCx {
        g: &graph,
        class,
        numerics: Numerics::Exact,
        backend: Backend::Burn,
        caps: None,
    };
    kernel.guard(&common::single_match(&graph, 0), &select)
}

fn bits(value: &HostVal) -> Vec<u32> {
    match value {
        HostVal::F32 { data, .. } => data.iter().map(|value| value.to_bits()).collect(),
        other => panic!("not f32: {other:?}"),
    }
}

/// The kernel equals the brick (outputs and new histories), runs bit for bit the same twice, and
/// launched each of `launchers` once per sequence with a dispatch when the device is a CubeCL one,
/// else nothing; on each of [`devices`].
fn check(what: &str, case: &Case, histories: &[Vec<f32>], launchers: &[&str]) {
    check_within(what, case, histories, launchers, EXACT_TOLERANCE);
}

/// [`check`] with another tolerance, relative to `max(|want|, 1)`.
fn check_within(
    what: &str,
    case: &Case,
    histories: &[Vec<f32>],
    launchers: &[&str],
    tolerance: f32,
) {
    for name in devices() {
        let what = format!("{what} on {name}");
        let got = launched(&name, case, histories);
        let mut built = common::build(case);
        if !histories.is_empty() {
            built.hstates[0].per_seq = histories.to_vec();
        }
        let want = common::host_eval(&mut built, case, 0).remove(0);
        common::same(&what, &got.output, &want, tolerance);
        for (slot, history) in got.histories.iter().enumerate() {
            let host = |data: &Vec<f32>| HostVal::F32 {
                shape: vec![data.len()],
                data: data.clone(),
            };
            let want = &built.hstates[0].per_seq[slot];
            let what = format!("{what}: history {slot}");
            common::same(&what, &host(history), &host(want), tolerance);
        }
        let records = &got.records;
        if got.on_cube {
            let want = launchers.len() * case.seqs.len();
            assert_eq!(records.len(), want, "{what}: launches {records:?}");
            for launcher in launchers {
                let ran = records.iter().filter(|record| record.w == *launcher);
                let ran = ran.filter(|record| !record.d.is_empty()).count();
                assert_eq!(ran, case.seqs.len(), "{what}: {launcher} in {records:?}");
            }
        } else {
            assert!(
                records.is_empty(),
                "{what}: launches on the host: {records:?}"
            );
        }
        let again = launched(&name, case, histories);
        assert_eq!(bits(&got.output), bits(&again.output), "{what}: two runs");
        assert_eq!(
            got.histories, again.histories,
            "{what}: two runs, histories"
        );
    }
}

/// Seeded gates in (0, 1), as the mix brick's sigmoid leaves them.
fn gates(rows: usize, width: usize, seed: u64) -> HostVal {
    HostVal::F32 {
        shape: vec![rows, width],
        data: seeded(rows * width, seed, 4.0)
            .into_iter()
            .map(sigmoid)
            .collect(),
    }
}

fn post_case(rows: usize, [streams, width]: [usize; 2]) -> Case {
    let node = common::n("hc_post", a(&[("kind", w("lowrank"))]), &[1, 2, 3]);
    let inputs = vec![
        act(&[rows, streams, width], 3),
        act(&[rows, width], 5),
        gates(rows, streams * width + streams, 7),
    ];
    Case::new(inputs, vec![node])
}

/// `post`: the mix carries the `L` post weights after the gates.
fn collapse_case(rows: usize, [streams, width]: [usize; 2], post: bool) -> Case {
    let gate = streams * width;
    let mix = if post { gate + streams } else { gate };
    let mut node: N = common::n(
        "hc_collapse",
        a(&[("kind", w("lowrank")), ("norm_eps", f(1e-5))]),
        &[1, 2],
    );
    node.w = vec![("norm", vec![gate as u64], seeded(gate, 11, 1.0))];
    let inputs = vec![act(&[rows, streams, width], 13), gates(rows, mix, 17)];
    Case::new(inputs, vec![node])
}

const TAPS: usize = 4;
const DILATION: usize = 3;

/// A conv `ngram_gate` over rows `span` of nine seeded rows per sequence, one sequence per slot.
fn gate_case(span: Range<usize>, sequences: usize, [streams, width]: [usize; 2]) -> Case {
    let channels = streams * width;
    let rows = |columns: usize, seed: u64| {
        let all = seeded(sequences * 9 * columns, seed, 1.0);
        let picked = all.chunks_exact(9 * columns);
        picked
            .flat_map(|own| own[span.start * columns..span.end * columns].to_vec())
            .collect::<Vec<f32>>()
    };
    let scale = |seed| {
        seeded(channels, seed, 0.25)
            .iter()
            .map(|value| 1.0 + value)
            .collect()
    };
    let attrs = [
        ("kind", w("conv")),
        ("taps", common::i(TAPS as i64)),
        ("dil", common::i(DILATION as i64)),
    ];
    let mut node = common::n("ngram_gate", a(&attrs), &[1, 2]);
    node.state = Some(0);
    node.w = vec![
        ("nk", vec![channels as u64], scale(21)),
        ("nq", vec![channels as u64], scale(22)),
        ("nc", vec![channels as u64], scale(23)),
        (
            "conv",
            vec![channels as u64, TAPS as u64],
            seeded(channels * TAPS, 24, 0.5),
        ),
    ];
    let total = sequences * span.len();
    let inputs = vec![
        HostVal::F32 {
            shape: vec![total, streams, width],
            data: rows(channels, 11),
        },
        HostVal::F32 {
            shape: vec![total, channels + width],
            data: rows(channels + width, 12),
        },
    ];
    let mut case = Case::new(inputs, vec![node]);
    case.states = vec![StateTy::Recurrent {
        window: ((TAPS - 1) * DILATION * channels) as u64,
        cells: 0,
    }];
    case.seqs = (0..sequences)
        .map(|slot| SeqRows {
            rows: slot * span.len()..(slot + 1) * span.len(),
            pos0: span.start,
            slot,
            shift: 0,
        })
        .collect();
    case
}

/// A different seeded history per slot.
fn histories(sequences: usize, [streams, width]: [usize; 2]) -> Vec<Vec<f32>> {
    let count = (TAPS - 1) * DILATION * streams * width;
    (0..sequences)
        .map(|slot| seeded(count, 31 + slot as u64, 1.0))
        .collect()
}

const GATE_LAUNCHERS: [&str; 2] = ["ops.ngram_gate", "ops.ngram_conv"];

/// The bound against the brick for rows wider than 256 columns. The launcher adds a row in 256
/// partial sums, the brick from left to right: one order up to 256 columns, where
/// [`EXACT_TOLERANCE`] holds; a wider row differs by the rounding of its sums. [`launcher_order`]
/// has no such difference.
const WIDE_TOLERANCE: f32 = 2e-6;

fn values(value: &HostVal) -> &[f32] {
    match value {
        HostVal::F32 { data, .. } => data,
        other => panic!("not f32: {other:?}"),
    }
}

/// A sum over the columns of a row in the launcher's order: a partial sum per column modulo 256
/// (or the next power of two of a narrower row), then the partial sums in turn.
fn partial_sums(width: usize, term: impl Fn(usize) -> f32) -> f32 {
    let parts = width.next_power_of_two().clamp(1, 256);
    let part = |first: usize| {
        let columns = (first..width).step_by(parts);
        columns.fold(0.0, |sum, column| sum + term(column))
    };
    (0..parts).fold(0.0, |total, first| total + part(first))
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// The gated rows and the normalised rows of a [`gate_case`], in f32 and in the launcher's order.
fn gated_rows(case: &Case, [streams, width]: [usize; 2]) -> [Vec<f32>; 2] {
    let channels = streams * width;
    let weight = |index: usize| &case.nodes[0].w[index].2;
    let (norm_key, norm_query, norm_conv) = (weight(0), weight(1), weight(2));
    let scale = |row: &[f32]| {
        let squares = partial_sums(width, |column| row[column] * row[column]);
        1.0 / (squares / width as f32 + 1e-6).sqrt()
    };
    let (mut gated, mut normed) = (Vec::new(), Vec::new());
    let embeds = values(&case.ins[1]).chunks_exact(channels + width);
    for (x, embed) in values(&case.ins[0]).chunks_exact(channels).zip(embeds) {
        let (keys, value) = embed.split_at(channels);
        for lane in (0..channels).step_by(width) {
            let (key, query) = (&keys[lane..lane + width], &x[lane..lane + width]);
            let (key_scale, query_scale) = (scale(key), scale(query));
            let dot = partial_sums(width, |column| {
                (key[column] * key_scale * norm_key[lane + column])
                    * (query[column] * query_scale * norm_query[lane + column])
            }) / (width as f32).sqrt();
            let sign = if dot == 0.0 { 0.0 } else { dot.signum() };
            let gate = sigmoid(sign * dot.abs().max(1e-6).sqrt());
            let row: Vec<f32> = value.iter().map(|value| value * gate).collect();
            let row_scale = scale(&row);
            let conv = &norm_conv[lane..lane + width];
            normed.extend(
                row.iter()
                    .zip(conv)
                    .map(|(value, norm)| value * row_scale * norm),
            );
            gated.extend(row);
        }
    }
    [gated, normed]
}

/// The output and the new histories of a [`gate_case`] by the brick's formula in the launcher's
/// order.
fn launcher_order(case: &Case, start: &[Vec<f32>], shape: [usize; 2]) -> (Vec<f32>, Vec<Vec<f32>>) {
    let channels = shape[0] * shape[1];
    let depth = (TAPS - 1) * DILATION;
    let [gated, normed] = gated_rows(case, shape);
    let (x, conv) = (values(&case.ins[0]), &case.nodes[0].w[3].2);
    let (mut out, mut histories) = (Vec::new(), Vec::new());
    for seq in &case.seqs {
        let fresh = || vec![0.0; depth * channels];
        let mut rows = start.get(seq.slot).cloned().unwrap_or_else(fresh);
        let span = seq.rows.start * channels..seq.rows.end * channels;
        rows.extend(&normed[span.clone()]);
        for at in span {
            let (row, channel) = (at / channels - seq.rows.start, at % channels);
            let total = (0..TAPS).fold(0.0, |sum, tap| {
                let past = rows[(row + tap * DILATION) * channels + channel];
                sum + past * conv[channel * TAPS + tap]
            });
            out.push(x[at] + (gated[at] + total * sigmoid(total)));
        }
        histories.push(rows.split_off(seq.rows.len() * channels));
    }
    (out, histories)
}

#[test]
fn gate_equals_the_brick_on_two_histories() {
    for shape in [SHAPES[0], [4, 256], SHAPES[1]] {
        for rows in ROWS {
            let case = gate_case(0..rows, 2, shape);
            let wide = shape[1] > 256;
            let tolerance = if wide {
                WIDE_TOLERANCE
            } else {
                EXACT_TOLERANCE
            };
            for (start, from) in [(histories(2, shape), "held"), (Vec::new(), "fresh")] {
                let what = format!("ngram_gate {shape:?} T {rows} {from}");
                check_within(&what, &case, &start, &GATE_LAUNCHERS, tolerance);
            }
        }
    }
}

/// The launchers against the same arithmetic in their own order: the exact tolerance at every
/// width.
#[test]
fn gate_equals_its_own_order() {
    let Some(name) = common::launcher_device() else {
        return;
    };
    let flat = |data: Vec<f32>| HostVal::F32 {
        shape: vec![1, data.len()],
        data,
    };
    for shape in [SHAPES[0], [4, 256], SHAPES[1]] {
        for rows in ROWS {
            let case = gate_case(0..rows, 2, shape);
            for (start, from) in [(histories(2, shape), "held"), (Vec::new(), "fresh")] {
                let what = format!("ngram_gate {shape:?} T {rows} {from}, launcher order");
                let got = launched(&name, &case, &start);
                let (want, moved) = launcher_order(&case, &start, shape);
                let output = flat(values(&got.output).to_vec());
                let history = flat(got.histories.concat());
                common::same(&what, &output, &flat(want), EXACT_TOLERANCE);
                common::same(&what, &history, &flat(moved.concat()), EXACT_TOLERANCE);
            }
        }
    }
}

/// Four rows and then five give the bits of nine, outputs and histories.
#[test]
fn gate_in_two_calls_equals_one() {
    let shape = SHAPES[0];
    for name in devices() {
        let whole = launched(&name, &gate_case(0..9, 1, shape), &histories(1, shape));
        let first = launched(&name, &gate_case(0..4, 1, shape), &histories(1, shape));
        let second = launched(&name, &gate_case(4..9, 1, shape), &first.histories);
        let mut split = bits(&first.output);
        split.extend(bits(&second.output));
        assert_eq!(split, bits(&whole.output));
        assert_eq!(second.histories, whole.histories);
    }
}

#[test]
fn stream_update_equals_the_brick() {
    for shape in SHAPES {
        for rows in ROWS {
            let what = format!("hc_post {shape:?} T {rows}");
            check(
                &what,
                &post_case(rows, shape),
                &[],
                &["ops.hc_post_lowrank"],
            );
        }
    }
}

#[test]
fn stream_collapse_equals_the_brick() {
    for shape in SHAPES {
        for (rows, post) in [(1, true), (1, false), (9, true), (9, false)] {
            let what = format!("hc_collapse {shape:?} T {rows} post {post}");
            check(
                &what,
                &collapse_case(rows, shape, post),
                &[],
                &["ops.hc_collapse_lowrank"],
            );
        }
    }
}

/// Without `norm_eps` the kernel takes the brick's default.
#[test]
fn stream_collapse_takes_the_default_eps() {
    let mut case = collapse_case(2, SHAPES[0], true);
    case.nodes[0].attrs.retain(|(name, _)| name == "kind");
    if let HostVal::F32 { data, .. } = &mut case.ins[0] {
        data.iter_mut().for_each(|value| *value *= 1e-3);
    }
    check(
        "hc_collapse default eps",
        &case,
        &[],
        &["ops.hc_collapse_lowrank"],
    );
}

/// An activation whose trailing sizes are flattened (`Dyn::A2`) gives the same bits.
#[test]
fn flattened_streams_give_the_same_bits() {
    let [streams, width] = SHAPES[0];
    for name in devices() {
        for mut case in [post_case(9, SHAPES[0]), collapse_case(9, SHAPES[0], true)] {
            let stacked = launched(&name, &case, &[]).output;
            let ty = common::build(&case).g.vals[1].ty.clone();
            case.tys[0] = Some(ty);
            if let HostVal::F32 { shape, .. } = &mut case.ins[0] {
                *shape = vec![9, streams * width];
            }
            let flat = launched(&name, &case, &[]).output;
            assert_eq!(stacked, flat, "{}", case.nodes[0].op);
        }
    }
}

#[test]
fn guards_refuse_other_forms() {
    let flat = |attrs: &mut Attributes| attrs[1].1 = common::i(1);
    assert!(
        !guard(&gate_case(0..1, 1, SHAPES[0]), flat),
        "a conv of one tap"
    );
    let unknown = |attrs: &mut Attributes| attrs.push(("window".to_string(), common::i(4)));
    let other = |attrs: &mut Attributes| attrs[0].1 = w("sinkhorn");
    let none = |attrs: &mut Attributes| attrs.retain(|(name, _)| name != "kind");
    let cases = [
        post_case(1, SHAPES[0]),
        collapse_case(1, SHAPES[0], true),
        gate_case(0..1, 1, SHAPES[0]),
    ];
    for case in cases {
        let op = case.nodes[0].op;
        assert!(guard(&case, |_| ()), "{op}: the served form");
        assert!(!guard(&case, unknown), "{op}: an unknown attribute");
        assert!(!guard(&case, other), "{op}: another kind");
        assert!(!guard(&case, none), "{op}: no kind");
    }
}
