// SPDX-License-Identifier: Apache-2.0

//! R03-win: windowed attention keeps replaying after its sliding window fills. A prompt of 4
//! tokens, then [`STEPS`] one-token decode steps on dory (head dims 32, the CUDA vec attention's)
//! with a sliding window of 8, full from the 5th step, so 68 steps decode with a moving window
//! start. Asserts (1) the replayed logits equal the eager ones (replay off) bit for bit, (2) on
//! CUDA at least `STEPS − NOT_REPLAYED` steps were replayed: only the warm-up / recording steps
//! run eagerly, none after the window fills. Red before R03-win: a full window's step uploads its
//! key range from the host (`konyok-attn` `baked_ranges`, `konyok_ops::graph::note_baked`), so the runner
//! keeps every step after the fill eager (2 of 72 replayed).
//! gemma4 Q8_0 is not a case here: its captures are refused at random (`alloc_in_window`, "No room
//! for 512 bytes"), also before R03-win and in `replay_arch_cuda`'s `gemma4_q8` (3 of 4 runs on
//! the 3090, 12-11): a separate finding.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_graph::{CausalLm, LoadOptions};
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;

const VOCAB: usize = 277;
/// Decode steps.
const STEPS: u32 = 72;
/// Steps that may run eagerly in a replayed run: the warm-up and the recording (R03-pos measured 2
/// of 40 on toyllama / qwen3; one more for slack). A re-recording when the window fills costs
/// these again and fails the bound.
const NOT_REPLAYED: u32 = 3;

/// dory with head dims of 32 (the CUDA vec attention's) and a window of 8.
const DORY_W8: &[(&str, u64)] = &[
    ("dory.attention.key_length", 32),
    ("dory.attention.value_length", 32),
    ("dory.rope.dimension_count", 32),
    ("dory.attention.sliding_window", 8),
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

fn same(arch: &'static str, q8: bool, over: &[(&str, u64)], n_prompt: usize) {
    konyok_exec::replay::allow_any_arch(true);
    let o = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    let tag = format!(
        "-w{}",
        over.iter()
            .map(|(_, v)| v.to_string())
            .collect::<Vec<_>>()
            .join("-")
    );
    let path = tiny_with(arch, q8, &tag, over);
    let g = load_graph(arch, &path, &o);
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
        "{arch}: {n} of {STEPS} steps replayed; first differing step {first:?}; max |d| {max:e}"
    );
    assert!(
        first.is_none(),
        "{arch}: replayed logits differ from eager from step {first:?} (max |d| {max:e})"
    );
    let (device, _) = dev();
    assert!(
        hg::is_cuda(&device),
        "R03-win runs on a CUDA device (KONYOK_EXEC_DEVICE=cuda:0), not {}",
        device_name()
    );
    assert!(
        n >= u64::from(STEPS - NOT_REPLAYED),
        "{arch}: {n} of {STEPS} steps replayed (want >= {}): steps after the window filled ran eagerly",
        STEPS - NOT_REPLAYED
    );
}

#[test]
#[ignore = "R03-win: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn dory_window_replays_after_fill() {
    same("dory", false, DORY_W8, 4);
}
