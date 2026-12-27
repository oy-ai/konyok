// SPDX-License-Identifier: Apache-2.0

//! Decode calls that may round their products ([`VerifyCall::fast`]) on a truncated Qwen4
//! checkpoint: an exact request keeps its bits beside fast ones, and a row of a fast call does not
//! depend on what the other rows hold.
//!
//! The checkpoint is read from `KONYOK_M3_TRUNC`; without `--ignored` the tests are ignored.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/real.rs"]
mod real;

use konyok_exec::plan::run::PlanModel;
use konyok_graph::{DeviceDecode, VerifyCall};
use real::{checkpoint, open_pooled};
use std::time::Instant;

const FILE: &str = "qwen4-t8.gguf";
/// The first eight layers of a second model of the family: other widths, expert counts and formats.
const SECOND: &str = "qwen38fn-t8.gguf";
const WHOLE: &str = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
const CONTEXT: usize = 256;
const STEPS: usize = 16;
/// The fewest rows of a call that rounds (`PRODUCT_ROWS` in `mk/q.rs`).
const WIDE: usize = 24;
/// The fewest rows of a call that rounds the products of its experts (`EXPERT_PRODUCT_ROWS`).
const WIDE_EXPERTS: usize = 40;

fn model(file: &str, slots: usize) -> PlanModel {
    let sizes = (slots, slots * CONTEXT);
    open_pooled("qwen4exp", &checkpoint(file), sizes, (CONTEXT, 64))
}

/// The prompt number `seed`.
fn prompt(seed: usize) -> Vec<u32> {
    let length = 17 + seed % 5;
    (0..length)
        .map(|at| 10 + ((at * 7919 + seed * 104_729) % 30_000) as u32)
        .collect()
}

/// Prefills a slot per prompt; the first token of each.
fn start(model: &mut PlanModel, prompts: &[Vec<u32>]) -> Vec<u32> {
    let mut first = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        model.truncate(0);
        let calls = prompt.chunks(64);
        let last = calls.len() - 1;
        for (at, call) in calls.enumerate() {
            model.prefill(call, None, at == last, None, &[]).unwrap();
        }
        first.push(model.chosen());
    }
    first
}

/// [`start`] of a slot per number in `seeds`.
fn begin(model: &mut PlanModel, seeds: &[usize]) -> Vec<Vec<u32>> {
    let prompts: Vec<Vec<u32>> = seeds.iter().map(|&seed| prompt(seed)).collect();
    let first = start(model, &prompts);
    first.into_iter().map(|token| vec![token]).collect()
}

/// `steps` calls of all `runs`; `fast` says which slots take rounded products.
fn advance(
    model: &mut PlanModel,
    runs: &mut [Vec<u32>],
    steps: usize,
    fast: impl Fn(usize) -> bool,
) {
    for _ in 0..steps {
        let last: Vec<[u32; 1]> = runs.iter().map(|run| [run[run.len() - 1]]).collect();
        let calls: Vec<VerifyCall<'_>> = last
            .iter()
            .enumerate()
            .map(|(slot, tokens)| VerifyCall {
                slot,
                toks: tokens,
                fast: fast(slot),
                ..VerifyCall::default()
            })
            .collect();
        for (run, step) in runs.iter_mut().zip(model.verify_many(&calls).unwrap()) {
            run.extend(step.chosen);
        }
    }
}

/// The greedy tokens of a slot per number in `seeds`, all in one call per step; `fast` says which
/// take rounded products.
fn decode(
    model: &mut PlanModel,
    seeds: &[usize],
    ahead: bool,
    fast: impl Fn(usize) -> bool,
) -> Vec<Vec<u32>> {
    model.set_encode_ahead(ahead);
    let mut runs = begin(model, seeds);
    advance(model, &mut runs, STEPS, fast);
    runs
}

#[test]
#[ignore = "needs KONYOK_M3_TRUNC"]
fn an_exact_request_makes_its_call_exact() {
    for slots in [WIDE, 32, 64] {
        let seeds: Vec<usize> = (0..slots).collect();
        let mut model = model(FILE, slots);
        let exact = decode(&mut model, &seeds, false, |_| false);
        for ahead in [false, true] {
            let mixed = decode(&mut model, &seeds, ahead, |slot| slot != 5);
            assert_eq!(mixed, exact, "{slots} slots, ahead {ahead}");
            model.set_exact(true);
            let forbidden = decode(&mut model, &seeds, ahead, |_| true);
            assert_eq!(
                forbidden, exact,
                "{slots} slots, ahead {ahead}, exact model"
            );
            model.set_exact(false);
        }
    }
}

/// One row fewer than [`WIDE`]: the bits of an exact call. With [`WIDE`] rows: others.
#[test]
#[ignore = "needs KONYOK_M3_TRUNC"]
fn rounding_starts_at_one_width() {
    let mut model = model(FILE, WIDE);
    for slots in [WIDE - 1, WIDE] {
        let seeds: Vec<usize> = (0..slots).collect();
        let mut logits = |fast| {
            let first: Vec<u32> = begin(&mut model, &seeds).concat();
            rows(&mut model, &first, fast)
        };
        let (exact, fast) = (logits(false), logits(true));
        assert_eq!(fast == exact, slots < WIDE, "{slots} rows");
    }
}

#[test]
#[ignore = "needs KONYOK_M3_TRUNC"]
fn rows_of_a_fast_call_do_not_see_each_other() {
    for slots in [WIDE, WIDE + 1, WIDE_EXPERTS, 64] {
        let kept = [0, 7, slots - 1];
        let seeds: Vec<usize> = (0..slots).collect();
        let others: Vec<usize> = (0..slots)
            .map(|slot| {
                if kept.contains(&slot) {
                    slot
                } else {
                    slot + 1000
                }
            })
            .collect();
        let mut model = model(FILE, slots);
        let first = decode(&mut model, &seeds, true, |_| true);
        let second = decode(&mut model, &others, true, |_| true);
        assert_ne!(
            first, second,
            "{slots} slots: the other prompts changed nothing"
        );
        for slot in kept {
            assert_eq!(second[slot], first[slot], "{slots} slots: slot {slot}");
        }
    }
}

/// How far llama.cpp 0.9.0 on Metal (M5 Ultra, 2026-12-26) is from the exact rows of
/// [`fast_rows_stay_nearer_than_the_peer`]: the mean and the largest KL divergence of a row (nats,
/// whole vocabulary), the rows above 0.1 and the rows with another best token. The rule is in
/// the quality budgets.
const PEER_MEAN: f64 = 5.17e-3;
const PEER_MOST: f64 = 0.737;
const PEER_FAR: usize = 13;
const PEER_OTHER: usize = 32;

/// Log probabilities of a row of logits.
fn logs(row: &[f32]) -> Vec<f64> {
    let top = f64::from(row.iter().copied().fold(f32::MIN, f32::max));
    let total: f64 = row.iter().map(|x| (f64::from(*x) - top).exp()).sum();
    row.iter()
        .map(|x| f64::from(*x) - top - total.ln())
        .collect()
}

fn best<T: PartialOrd>(row: &[T]) -> usize {
    (0..row.len()).fold(0, |top, at| if row[at] > row[top] { at } else { top })
}

fn best_of(rows: &[Vec<f32>]) -> Vec<u32> {
    rows.iter().map(|row| best(row) as u32).collect()
}

/// The rows of a call that feeds each slot its token of `fed`.
fn rows(model: &mut PlanModel, fed: &[u32], fast: bool) -> Vec<Vec<f32>> {
    let mut runs: Vec<Vec<u32>> = fed.iter().map(|&token| vec![token]).collect();
    advance(model, &mut runs, 1, |_| fast);
    (0..fed.len())
        .map(|row| model.logits_row(row).unwrap())
        .collect()
}

/// Exact and fast calls that continue the same prompts of the quality gate with the same tokens.
#[test]
#[ignore = "the whole checkpoint in KONYOK_M3_TRUNC: `cargo heavy`"]
fn fast_rows_stay_nearer_than_the_peer() {
    const SLOTS: usize = 64;
    const CALLS: usize = 32;
    let path = checkpoint(WHOLE);
    let source = konyok_loader::open_weights(&path).unwrap();
    let tokenizer = konyok_tokenizer::tokenizer_for(source.as_ref()).unwrap();
    let corpus = include_str!("../../konyok-bench/data/quality/corpus.jsonl");
    let mut model = open_pooled("qwen4exp", &path, (SLOTS, SLOTS * 1024), (1024, 64));
    model.set_encode_ahead(false);
    let prompts: Vec<Vec<u32>> = corpus
        .lines()
        .step_by(200 / SLOTS)
        .take(SLOTS)
        .map(|line| {
            let case: serde_json::Value = serde_json::from_str(line).unwrap();
            let text = case["text"].as_str().unwrap();
            tokenizer.encode(text, true).unwrap()
        })
        .collect();
    let mut fed = vec![start(&mut model, &prompts)];
    let mut exact = Vec::new();
    for step in 0..CALLS {
        exact.push(rows(&mut model, &fed[step], false));
        fed.push(best_of(&exact[step]));
    }
    start(&mut model, &prompts);
    let (mut sum, mut most, mut far, mut other) = (0.0, 0.0f64, 0, 0);
    for (want, tokens) in exact.iter().zip(&fed) {
        for (want, got) in want.iter().zip(rows(&mut model, tokens, true)) {
            let (want, got) = (logs(want), logs(&got));
            let apart: f64 = want.iter().zip(&got).map(|(w, g)| w.exp() * (w - g)).sum();
            assert!(apart.is_finite());
            sum += apart;
            most = most.max(apart);
            far += usize::from(apart > 0.1);
            other += usize::from(best(&want) != best(&got));
        }
    }
    let mean = sum / (SLOTS * CALLS) as f64;
    eprintln!("mean {mean:.3e}, largest {most:.3e}, above 0.1: {far}, other best token: {other}");
    assert!(mean > 0.0, "the fast rows are the exact ones");
    assert!(mean <= PEER_MEAN, "mean {mean:.3e}");
    assert!(most <= PEER_MOST, "largest {most:.3e}");
    assert!(far <= PEER_FAR, "{far} rows above 0.1");
    assert!(other <= PEER_OTHER, "{other} rows with another best token");
}

/// The first layers stay exact where [`PlanModel::set_exact_layers`] says so: each of them brings
/// the rows of a fast call nearer to the exact ones, and an exact call does not change.
#[test]
#[ignore = "needs KONYOK_M3_TRUNC"]
fn the_first_layers_may_stay_exact() {
    for slots in [WIDE, 64] {
        let seeds: Vec<usize> = (0..slots).collect();
        let mut model = model(FILE, slots);
        let mut logits = |layers, fast| {
            model.set_exact_layers(layers);
            let first: Vec<u32> = begin(&mut model, &seeds).concat();
            rows(&mut model, &first, fast)
        };
        let exact = logits(0, false);
        assert_eq!(logits(4, false), exact, "{slots} rows, an exact call");
        let apart = [0, 4, 8].map(|layers| {
            let rows = logits(layers, true);
            let pairs = exact.iter().flatten().zip(rows.iter().flatten());
            pairs
                .map(|(e, f)| f64::from(e - f).powi(2))
                .sum::<f64>()
                .sqrt()
        });
        eprintln!("{slots} rows, 0, 4 and 8 exact layers: {apart:.3?} apart");
        assert!(
            apart[0] > apart[1] && apart[1] > apart[2],
            "{slots} rows: {apart:?}"
        );
    }
}

/// Fast rows of [`SECOND`] against its exact ones: near them, and other bits from [`WIDE`] on only.
/// Eight layers predict next to nothing, so their rows say little about the quality of a whole model.
#[test]
#[ignore = "needs KONYOK_M3_TRUNC"]
fn a_second_model_rounds_from_the_same_widths() {
    let mut model = model(SECOND, 64);
    for slots in [WIDE - 1, WIDE, 32, WIDE_EXPERTS, 64] {
        let seeds: Vec<usize> = (0..slots).collect();
        let first: Vec<u32> = begin(&mut model, &seeds).concat();
        let exact = rows(&mut model, &first, false);
        let first: Vec<u32> = begin(&mut model, &seeds).concat();
        let fast = rows(&mut model, &first, true);
        assert_eq!(fast == exact, slots < WIDE, "{slots} rows");
        let apart = exact.iter().zip(&fast).map(|(exact, fast)| {
            let (exact, fast) = (logs(exact), logs(fast));
            exact
                .iter()
                .zip(&fast)
                .map(|(e, f)| e.exp() * (e - f))
                .sum::<f64>()
        });
        let most = apart.fold(0.0, f64::max);
        eprintln!("{slots} rows: largest {most:.3e}");
        assert!(most < 1e-5, "{slots} rows: largest {most:.3e}");
    }
}

/// The experts run for two rows at once from 16 rows on; an exact row has the bits of a call of eight
/// rows, which runs them row by row, in both models.
#[test]
#[ignore = "needs KONYOK_M3_TRUNC"]
fn paired_experts_keep_the_bits_of_narrow_calls() {
    for file in [FILE, SECOND] {
        let mut model = model(file, 32);
        let seeds: Vec<usize> = (0..32).collect();
        let first: Vec<u32> = begin(&mut model, &seeds).concat();
        let wide = rows(&mut model, &first, false);
        for (part, seeds) in seeds.chunks(8).enumerate() {
            let first: Vec<u32> = begin(&mut model, seeds).concat();
            let narrow = rows(&mut model, &first, false);
            assert!(
                narrow == wide[8 * part..][..8],
                "{file}: rows from {}",
                8 * part
            );
        }
    }
}

/// Milliseconds per step of the whole checkpoint by row count, exact and fast in turns: what
/// `PRODUCT_ROWS` and `EXPERT_PRODUCT_ROWS` (`mk/q.rs`) are chosen by.
#[test]
#[ignore = "a measurement on the whole checkpoint in KONYOK_M3_TRUNC: `cargo heavy`, the GPU idle"]
fn step_times_by_row_count() {
    print_step_times(WHOLE);
}

/// [`step_times_by_row_count`] of the first eight layers of a second model.
#[test]
#[ignore = "a measurement, needs KONYOK_M3_TRUNC and the GPU idle"]
fn step_times_of_a_second_model() {
    print_step_times(SECOND);
}

fn print_step_times(file: &str) {
    const TURNS: usize = 3;
    let mut model = model(file, 64);
    model.set_encode_ahead(true);
    for slots in [
        1,
        8,
        16,
        WIDE - 1,
        WIDE,
        32,
        WIDE_EXPERTS - 1,
        WIDE_EXPERTS,
        48,
        64,
    ] {
        let seeds: Vec<usize> = (0..slots).collect();
        let mut runs = begin(&mut model, &seeds);
        let mut times = [Vec::new(), Vec::new()];
        for _ in 0..TURNS {
            for (fast, times) in [false, true].into_iter().zip(&mut times) {
                advance(&mut model, &mut runs, 4, |_| fast);
                let start = Instant::now();
                advance(&mut model, &mut runs, STEPS, |_| fast);
                times.push(start.elapsed().as_secs_f64() * 1e3 / STEPS as f64);
            }
        }
        for (label, mut times) in ["exact", "fast"].into_iter().zip(times) {
            times.sort_by(f64::total_cmp);
            let rate = slots as f64 / times[TURNS / 2] * 1e3;
            eprintln!("{slots} rows, {label}: {times:.2?} ms, median {rate:.0} tokens/s");
        }
    }
}
