// SPDX-License-Identifier: Apache-2.0

//! R03-pos: the graph model's decode replay (`konyok_exec::replay`, CUDA graphs) against its own eager
//! steps on the MDF tiny checkpoints of the archs X01 switches next: a prompt, then 40 one-token
//! decode steps (fixed tokens, so both runs see the same inputs), logits bit for bit, and on a
//! CUDA device steps were replayed. The replay arch allow-list is bypassed
//! (`replay::allow_any_arch`): this is the evidence an arch needs to join it. Red before R03-pos:
//! toyllama (`normal` RoPE built its angles on the host: baked into the recording), dory and
//! gemma4 (a windowed attention's key range and the full layers' `rope_freqs` angles likewise).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_graph::{CausalLm, LoadOptions};
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;

const VOCAB: usize = 277;
const STEPS: u32 = 40;

/// Head dims of 32 (the CUDA vec attention's); dory's window of 24 fills mid-run.
const DORY_D32: &[(&str, u64)] = &[
    ("dory.attention.key_length", 32),
    ("dory.attention.value_length", 32),
    ("dory.rope.dimension_count", 32),
    ("dory.attention.sliding_window", 24),
];
/// gemma4 with a 64-key window (it stays open over the run) and qwen35moe with GDN dims the fused
/// decode takes (state written in place, so steps record).
const GEMMA4_W64: &[(&str, u64)] = &[
    ("gemma4.attention.key_length_swa", 32),
    ("gemma4.attention.value_length_swa", 32),
    ("gemma4.rope.dimension_count_swa", 32),
    ("gemma4.attention.sliding_window", 64),
];
const QWEN35MOE_D32: &[(&str, u64)] = &[
    ("qwen35moe.ssm.state_size", 32),
    ("qwen35moe.ssm.inner_size", 128),
];
const GEMMA4_D32: &[(&str, u64)] = &[
    ("gemma4.attention.key_length_swa", 32),
    ("gemma4.attention.value_length_swa", 32),
    ("gemma4.rope.dimension_count_swa", 32),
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

/// `arch`'s tiny checkpoint with `over`, a prompt of `n_prompt` tokens; `replays`: steps must
/// have been replayed on CUDA. A step whose attention key range comes from the host (head dims
/// the CUDA vec attention does not take, or a full sliding window: its split cuts the key axis
/// from 0) runs eagerly, so with the tiny head dims (16) dory and gemma4 do not replay at all;
/// with 32 dory replays until its window (24 here) is full, then decodes eagerly.
fn same(arch: &'static str, over: &[(&str, u64)], n_prompt: usize, replays: bool) {
    same_ckpt(arch, false, over, n_prompt, replays);
}

/// [`same`] on the Q8_0 checkpoint (device expert banks).
fn same_q8(arch: &'static str, over: &[(&str, u64)], n_prompt: usize, replays: bool) {
    same_ckpt(arch, true, over, n_prompt, replays);
}

fn same_ckpt(arch: &'static str, q8: bool, over: &[(&str, u64)], n_prompt: usize, replays: bool) {
    konyok_exec::replay::allow_any_arch(true);
    let o = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    let tag = format!(
        "-r{}",
        over.iter()
            .map(|(_, v)| v.to_string())
            .collect::<Vec<_>>()
            .join("-")
    );
    let path = if over.is_empty() {
        tiny(arch, q8)
    } else {
        tiny_with(arch, q8, &tag, over)
    };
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
    eprintln!("{arch}: {n} replayed steps; first differing step {first:?}; max |d| {max:e}");
    assert!(
        first.is_none(),
        "{arch}: replayed logits differ from eager from step {first:?} (max |d| {max:e})"
    );
    let (device, _) = dev();
    if hg::is_cuda(&device) && replays {
        assert!(n > 0, "{arch}: no step was replayed on {}", device_name());
    }
}

#[test]
#[ignore = "R03-pos: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn toyllama_replay_is_eager() {
    same("toyllama", &[], 9, true);
}

#[test]
#[ignore = "R03-pos: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn dory_replay_is_eager() {
    same("dory", &[], 9, false);
    same("dory", DORY_D32, 9, true);
}

#[test]
#[ignore = "R03-pos: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn gemma4_replay_is_eager() {
    same("gemma4", &[], 9, false);
    same("gemma4", GEMMA4_D32, 2, false);
}

#[test]
#[ignore = "R03-pos: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn qwen3_replay_is_eager() {
    same("qwen3", &[], 9, true);
}

#[test]
#[ignore = "R03-pos: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn qwen35moe_replay_is_eager() {
    same("qwen35moe", &[], 9, false);
}

#[test]
#[ignore = "R03-pos: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn gemma4_q8_replay_is_eager() {
    same_q8("gemma4", GEMMA4_W64, 9, true);
}

#[test]
#[ignore = "R03-pos: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn qwen35moe_q8_replay_is_eager() {
    same_q8("qwen35moe", QWEN35MOE_D32, 9, true);
}
