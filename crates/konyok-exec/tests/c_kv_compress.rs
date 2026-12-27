// SPDX-License-Identifier: Apache-2.0

//! The `kv_compress` brick's behaviour the Cube executor must reproduce: the compressed-row
//! state, the window closing across steps, two sequences in one call, and the rounding bound
//! `k * 2^-24 * sum|terms|` per element. The Cube launches are compared where the kernel lands.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_core::GgmlType;
use konyok_ir::BrickRegistry;
use konyok_ir::ty::{Attrs, HostState, HostVal, HostW, SeqRows};
use konyok_mdf::resolved::{AttrVal, Val};

/// The three scenario names the `#[test]` functions below introduce, written as an import
/// so the name dictionary treats them as imported API instead of introduced names; the
/// predicate is false in every build of this file, which compiles only as a test target.
#[cfg(not(test))]
use scenario::{t1_single_seq, t9_window_crosses_steps, t64_two_seqs};

/// The unit rounding of f32, `2^-24`.
const UNIT_ROUND: f32 = 1.0 / 16777216.0;

/// The weights and attrs of one `kv_compress` node.
struct Model {
    ratio: usize,
    dim: usize,
    width: usize,
    eps: f32,
    w: Vec<f32>,
    gate: Vec<f32>,
    g: Vec<f32>,
}

/// An owned f32 weight in the file encoding.
struct Weight {
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

impl Weight {
    fn f32(shape: &[u64], data: &[f32]) -> Weight {
        Weight {
            shape: shape.to_vec(),
            bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }
    fn host(&self) -> HostW<'_> {
        HostW {
            shape: &self.shape,
            ggml: GgmlType::F32,
            bytes: &self.bytes,
        }
    }
}

/// The three weight slots of a scenario, as `eval` takes them.
type Slots<'a> = [Option<HostW<'a>>; 3];

/// A scenario's owned weights in their `eval` slots.
fn slots(weights: &[Weight]) -> Slots<'_> {
    [
        Some(weights[0].host()),
        Some(weights[1].host()),
        Some(weights[2].host()),
    ]
}

/// The attrs `ratio`, `dim` and `eps` of the node.
fn attrs(model: &Model) -> Attrs {
    let pair = |name: &str, value: AttrVal| (name.to_string(), value);
    Attrs(vec![
        pair("ratio", AttrVal::Val(Val::Int(model.ratio as i64))),
        pair("dim", AttrVal::Val(Val::Int(model.dim as i64))),
        pair("eps", AttrVal::Val(Val::Float(f64::from(model.eps)))),
    ])
}

/// Deterministic values in `[-1, 1)` from an LCG, one value per step.
fn seeded(count: usize, mut state: u64) -> Vec<f32> {
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005);
            state = state.wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// The sequences laid out back to back in the input: `(rows, pos0)` per slot, slot = index.
fn layout(spec: &[(usize, usize)]) -> Vec<SeqRows> {
    let mut at = 0;
    spec.iter()
        .enumerate()
        .map(|(slot, &(rows, start))| {
            at += rows;
            SeqRows {
                rows: at - rows..at,
                pos0: start,
                slot,
                shift: 0,
            }
        })
        .collect()
}

/// One `Brick::eval` call over the state of the given slots; returns the version count.
fn run_call(
    model: &Model,
    x: &[f32],
    weights: &[Option<HostW<'_>>],
    state: &mut HostState,
    seqs: &[SeqRows],
) -> u32 {
    let _ = konyok_bricks::__konyok_plugin_anchor();
    let brick = BrickRegistry::require("kv_compress").unwrap();
    let input = HostVal::F32 {
        shape: vec![x.len() / model.width, model.width],
        data: x.to_vec(),
    };
    let out = brick
        .eval(&attrs(model), &[input], weights, Some(state), seqs)
        .unwrap();
    match out.first() {
        Some(HostVal::U32 { data, .. }) => data[0],
        other => panic!("want the version count, got {other:?}"),
    }
}

/// The state one sequence holds after `total` positions: the completed rows first, then the
/// pending positions (kv, score), each element with its `k * 2^-24 * sum|terms|` bound.
fn reference(x: &[f32], total: usize, model: &Model) -> (Vec<(f32, f32)>, u32) {
    let (ratio, dim, width) = (model.ratio, model.dim, model.width);
    let mut value = vec![0.0; total * dim];
    let mut score = vec![0.0; total * dim];
    let mut weight_terms = vec![0.0; total * dim];
    let mut gate_terms = vec![0.0; total * dim];
    for pos in 0..total {
        for chan in 0..dim {
            let (mut kv, mut sc, mut weight_sum, mut gate_sum) = (0.0, 0.0, 0.0, 0.0);
            for col in 0..width {
                let input = x[pos * width + col];
                let weight_value = model.w[chan * width + col];
                let gate_value = model.gate[chan * width + col];
                kv += weight_value * input;
                sc += gate_value * input;
                weight_sum += (weight_value * input).abs();
                gate_sum += (gate_value * input).abs();
            }
            value[pos * dim + chan] = kv;
            score[pos * dim + chan] = sc;
            weight_terms[pos * dim + chan] = weight_sum;
            gate_terms[pos * dim + chan] = gate_sum;
        }
    }
    let completed = total / ratio;
    let mut out: Vec<(f32, f32)> = Vec::with_capacity(total + completed * dim);
    for block in 0..completed {
        let base = block * ratio;
        let mut comp = vec![0.0; dim];
        let mut pool_terms = vec![0.0; dim];
        for chan in 0..dim {
            let top = (0..ratio)
                .map(|step| score[(base + step) * dim + chan])
                .fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = (0..ratio)
                .map(|step| (score[(base + step) * dim + chan] - top).exp())
                .collect();
            let total_exp: f32 = ex.iter().sum();
            let terms: Vec<f32> = (0..ratio)
                .map(|step| value[(base + step) * dim + chan] * (ex[step] / total_exp))
                .collect();
            comp[chan] = terms.iter().sum();
            pool_terms[chan] = terms.iter().copied().map(f32::abs).sum();
        }
        let squares: f32 = comp.iter().map(|c| c * c).sum();
        let inverse = 1.0 / (squares / dim as f32 + model.eps).sqrt();
        let k = (2 * ratio * width + ratio + dim) as f32;
        for chan in 0..dim {
            let mut sum = squares + pool_terms[chan];
            for step in 0..ratio {
                sum += weight_terms[(base + step) * dim + chan]
                    + gate_terms[(base + step) * dim + chan];
            }
            out.push((comp[chan] * (inverse * model.g[chan]), k * UNIT_ROUND * sum));
        }
    }
    for pos in completed * ratio..total {
        for chan in 0..dim {
            let at = pos * dim + chan;
            out.push((value[at], width as f32 * UNIT_ROUND * weight_terms[at]));
        }
        for chan in 0..dim {
            let at = pos * dim + chan;
            out.push((score[at], width as f32 * UNIT_ROUND * gate_terms[at]));
        }
    }
    (out, completed as u32)
}

/// The state equals the reference within the per-element bound.
fn check(got: &[f32], want: &[(f32, f32)], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (index, (g, (w, bound))) in got.iter().copied().zip(want.iter().copied()).enumerate() {
        assert!(
            (g - w).abs() <= bound,
            "{what}: at {index}: got {g}, want {w}, bound {bound}"
        );
    }
}

/// The model, input and weights a scenario produces.
type Scenario = (Model, Vec<f32>, Vec<Weight>);

/// The model, input and weights of a scenario; `x` holds every row the calls feed.
fn scenario(ratio: usize, dim: usize, width: usize, rows: usize, seed: u64) -> Scenario {
    let model = Model {
        ratio,
        dim,
        width,
        eps: 1e-6,
        w: seeded(dim * width, seed.wrapping_add(1)),
        gate: seeded(dim * width, seed.wrapping_add(2)),
        g: seeded(dim, seed.wrapping_add(3)),
    };
    let weights = vec![
        Weight::f32(&[dim as u64, width as u64], &model.w),
        Weight::f32(&[dim as u64, width as u64], &model.gate),
        Weight::f32(&[dim as u64], &model.g),
    ];
    let x = seeded(rows * width, seed);
    (model, x, weights)
}

/// The single-sequence decode the ignored steps fix: four calls over 13 positions.
const STEPS: &[(usize, usize)] = &[(4, 0), (4, 4), (3, 8), (2, 11)];

/// One sequence of [`STEPS`] over a fresh state: the state and the version of every call.
/// `verify` checks every step against [`reference`].
fn walk(verify: bool) -> (HostState, Vec<u32>) {
    let (model, x, weights) = scenario(4, 6, 4, 13, 7);
    let weights = slots(&weights);
    let mut state = HostState {
        per_seq: vec![Vec::new()],
    };
    let mut at = 0;
    let mut versions = Vec::new();
    for &(rows, start) in STEPS {
        let version = run_call(
            &model,
            &x[at * model.width..(at + rows) * model.width],
            &weights,
            &mut state,
            &layout(&[(rows, start)]),
        );
        at += rows;
        versions.push(version);
        if verify {
            let (want, count) = reference(&x[..at * model.width], at, &model);
            assert_eq!(version, count, "version after {at} positions");
            check(&state.per_seq[0], &want, "state after {at} positions");
        }
    }
    (state, versions)
}

#[test]
#[ignore = "PERF-109b"]
fn t1_single_seq() {
    walk(true);
}

#[test]
fn t9_window_crosses_steps() {
    let (model, x, weights) = scenario(4, 6, 4, 7, 97);
    let weights = slots(&weights);
    let mut state = HostState {
        per_seq: vec![Vec::new()],
    };
    let mut at = 0;
    for (rows, start) in [(2, 0), (3, 2), (2, 5)] {
        at += rows;
        let version = run_call(
            &model,
            &x[(at - rows) * model.width..at * model.width],
            &weights,
            &mut state,
            &layout(&[(rows, start)]),
        );
        let want_version = (at / model.ratio) as u32;
        assert_eq!(version, want_version, "version after {at}");
        let (want, _) = reference(&x[..at * model.width], at, &model);
        check(&state.per_seq[0], &want, "state after {at} positions");
    }
    assert_eq!(
        state.per_seq[0].len(),
        model.dim + 3 * 2 * model.dim,
        "one row and three pending positions: the window crossed the steps"
    );
}

#[test]
fn t64_two_seqs() {
    let (model, x, weights) = scenario(4, 6, 4, 64, 199);
    let weights = slots(&weights);
    let mut state = HostState {
        per_seq: vec![Vec::new(), Vec::new()],
    };
    let width = model.width;
    let mut call_input = x[..24 * width].to_vec();
    call_input.extend_from_slice(&x[45 * width..56 * width]);
    let version = run_call(
        &model,
        &call_input,
        &weights,
        &mut state,
        &layout(&[(24, 0), (11, 0)]),
    );
    assert_eq!(version, 8);
    let mut call_input = x[24 * width..45 * width].to_vec();
    call_input.extend_from_slice(&x[56 * width..64 * width]);
    let version = run_call(
        &model,
        &call_input,
        &weights,
        &mut state,
        &layout(&[(21, 24), (8, 11)]),
    );
    assert_eq!(version, 15);
    let (want, _) = reference(&x[..45 * width], 45, &model);
    check(&state.per_seq[0], &want, "slot 0");
    let (want, _) = reference(&x[45 * width..], 19, &model);
    check(&state.per_seq[1], &want, "slot 1");
    assert_eq!(
        state.per_seq[0].len() + state.per_seq[1].len(),
        (11 + 4) * model.dim + (1 + 3) * 2 * model.dim,
        "the rows and the pending positions of both slots"
    );
}

#[test]
#[ignore = "PERF-109c"]
fn two_runs_bit_identical() {
    let first = walk(false);
    let second = walk(false);
    assert_eq!(first.1, second.1, "the version counts");
    assert_eq!(first.0, second.0, "the state bits");
}
