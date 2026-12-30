// SPDX-License-Identifier: Apache-2.0

//! R03-g4alloc: gemma4 Q8_0 decode replay on CUDA with the prompts whose captures were refused
//! (`alloc_in_window`, "No room for 512 bytes in the memory held, and no page may be added"): a
//! prompt of 4 and of 16 tokens, then [`STEPS`] one-token decode steps, replay on vs off. Asserts
//! (1) logits bit for bit equal to eager, (2) at least `STEPS − NOT_REPLAYED` steps replayed. A
//! refused capture costs that step plus a new warm-up and recording (≥ 3 eager steps), so the bound
//! also means: no capture was refused. Sliding layers of head dim 32 (the CUDA vec attention's),
//! window 64 (as `replay_arch_cuda`'s `gemma4_q8`), Q8_0 (device expert banks, so steps record).
//! Red before R03-g4alloc on the 3090 (every run of 3, at least one prompt; base `f295dc13`): the
//! recorded run needs 1–2 more pages of the 512 B size bucket than the prepared runs left
//! (cubecl-server's `SPARE_PAGES` = 2; the churn is the portable MoE GLU's `gelu_tanh`
//! temporaries), so captures are refused and 0–43 of 48 steps replay.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_graph::{CausalLm, LoadOptions};
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;

const VOCAB: usize = 277;
/// Decode steps per run.
const STEPS: u32 = 48;
/// Steps a replayed run may decode eagerly: the warm-up and the recording (R03-pos / R03-win
/// measured 2 on every arch that records).
const NOT_REPLAYED: u32 = 2;

const GEMMA4_W64: &[(&str, u64)] = &[
    ("gemma4.attention.key_length_swa", 32),
    ("gemma4.attention.value_length_swa", 32),
    ("gemma4.rope.dimension_count_swa", 32),
    ("gemma4.attention.sliding_window", 64),
];

fn decode(lm: &dyn CausalLm, replay: bool, n_prompt: usize) -> Vec<Vec<f32>> {
    konyok_exec::replay::set_on(Some(replay));
    hg::set_mode(Some(replay));
    let mut c = new_cache(lm);
    let mut out = forward(lm, &[(&prompt(n_prompt, VOCAB), false)], &mut [&mut c]);
    for j in 0..STEPS {
        out.extend(forward(
            lm,
            &[(&[(j * 7 + 3) % VOCAB as u32], false)],
            &mut [&mut c],
        ));
    }
    hg::set_mode(None);
    konyok_exec::replay::set_on(None);
    out
}

fn same(n_prompt: usize) {
    konyok_exec::replay::allow_any_arch(true);
    let o = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    let path = tiny_with("gemma4", true, "-g4alloc", GEMMA4_W64);
    let g = load_graph("gemma4", &path, &o);
    let lm = g.as_causal_lm().unwrap();
    let before = hg::replays();
    let on = decode(lm, true, n_prompt);
    let n = hg::replays() - before;
    let off = decode(lm, false, n_prompt);
    konyok_exec::replay::allow_any_arch(false);
    assert_eq!(on.len(), off.len());
    let mut first = None;
    let mut max = 0f32;
    for (i, (a, b)) in on.iter().zip(&off).enumerate() {
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        if a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
            first.get_or_insert(i);
        }
        max = max.max(d);
    }
    eprintln!(
        "gemma4 prompt {n_prompt}: {n} of {STEPS} steps replayed; first differing step {first:?}; max |d| {max:e}"
    );
    assert!(
        first.is_none(),
        "gemma4 prompt {n_prompt}: replayed logits differ from eager from step {first:?} (max |d| {max:e})"
    );
    let (device, _) = dev();
    assert!(
        hg::is_cuda(&device),
        "R03-g4alloc runs on a CUDA device (KONYOK_EXEC_DEVICE=cuda:0), not {}",
        device_name()
    );
    assert!(
        n >= u64::from(STEPS - NOT_REPLAYED),
        "gemma4 prompt {n_prompt}: {n} of {STEPS} steps replayed (want >= {}): a capture was refused",
        STEPS - NOT_REPLAYED
    );
}

#[test]
#[ignore = "R03-g4alloc: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn gemma4_q8_prompt4_replays_without_refusal() {
    same(4);
}

#[test]
#[ignore = "R03-g4alloc: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn gemma4_q8_prompt16_replays_without_refusal() {
    same(16);
}
