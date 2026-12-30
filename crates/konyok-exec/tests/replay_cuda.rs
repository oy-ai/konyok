// SPDX-License-Identifier: Apache-2.0

//! R03-bits: with replay forced on, the replayed decode steps give the
//! same logits, bit for bit, as the eager ones, and on a CUDA device steps were replayed.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_graph::CausalLm;
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;

fn decode(lm: &dyn CausalLm, graph: bool) -> Vec<Vec<u32>> {
    hg::set_mode(Some(graph));
    let mut c = new_cache(lm);
    let mut out = forward(lm, &[(&prompt(9, 277), false)], &mut [&mut c]);
    for j in 0..12u32 {
        out.extend(forward(lm, &[(&[j * 7 % 277], false)], &mut [&mut c]));
    }
    hg::set_mode(None);
    out.iter()
        .map(|v| v.iter().map(|x| x.to_bits()).collect())
        .collect()
}

#[test]
fn replayed_logits_equal_eager_on_cuda() {
    konyok_exec::replay::set_on(Some(true));
    let over = [
        ("qwen35.ssm.state_size", 32),
        ("qwen35.ssm.inner_size", 128),
    ];
    let g = load_graph(
        "qwen35",
        &tiny_with("qwen35", true, "-d32", &over),
        &tiny_opts(NumericsProfile::F32),
    );
    let lm = g.as_causal_lm().unwrap();
    let on = decode(lm, true);
    let n = hg::replays();
    let off = decode(lm, false);
    for (i, (a, b)) in on.iter().zip(&off).enumerate() {
        let max = a
            .iter()
            .zip(b)
            .map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs())
            .fold(0f32, f32::max);
        eprintln!("step {i}: max abs diff {max:e}");
    }
    assert!(on == off, "replayed logits differ from eager");
    let (device, _) = dev();
    if hg::is_cuda(&device) {
        assert!(n > 0, "no step was replayed on {}", device_name());
    } else {
        assert_eq!(n, 0, "a step was replayed on {}", device_name());
    }
}

/// Tokens, per-step logits (bits) and per-step decode seconds of one greedy run.
type Run = (Vec<u32>, Vec<Vec<u32>>, Vec<f64>);

/// One greedy decode of the real model: `n` tokens after the prompt; the token ids, every step's
/// logits (bits) and the wall time of each decode step.
fn greedy(lm: &dyn CausalLm, replay: bool, n: usize) -> Run {
    konyok_exec::replay::set_on(Some(replay));
    hg::set_mode(Some(replay));
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let mut c =
        konyok_cache::contiguous::ContiguousSequenceCache::new(&lm.cache_layout(s).unwrap(), 512);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |b, (i, x)| {
                if *x > b.1 { (i, *x) } else { b }
            })
            .0 as u32
    };
    let mut logits = forward(lm, &[(&prompt(16, 151_000), false)], &mut [&mut c]);
    let mut toks = vec![argmax(logits.last().unwrap())];
    let mut times = Vec::with_capacity(n);
    for _ in 1..n {
        let t0 = std::time::Instant::now();
        let out = forward(lm, &[(&[*toks.last().unwrap()], false)], &mut [&mut c]);
        times.push(t0.elapsed().as_secs_f64());
        toks.push(argmax(&out[0]));
        logits.extend(out);
    }
    hg::set_mode(None);
    konyok_exec::replay::set_on(None);
    let bits = logits
        .iter()
        .map(|v| v.iter().map(|x| x.to_bits()).collect())
        .collect();
    (toks, bits, times)
}

/// R03 follow-up: the real bonsai (qwen35, 27B PQ2_0) greedy-decodes the same tokens and logits,
/// bit for bit, with replay on and off, and prints decode tok/s both ways (3 runs each,
/// interleaved). Needs the GGUF mounted (`KONYOK_MOUNT_MODELS=1` → `KONYOK_MODELS_BONSAI`) and ~8 GB free
/// on the device. Run it alone (`-- --ignored bonsai`): a second thread's capture in the same
/// process fails (cross-thread capture bug, also in the old qwen35 runner), so with
/// `--include-ignored` the tiny test above, run after it on another test thread, fails.
#[test]
#[ignore = "real model: KONYOK_MODELS_BONSAI + a CUDA device"]
fn bonsai_replay_bits_and_speed() {
    let Some(path) = konyok_testkit::models::bonsai_gguf() else {
        eprintln!("skipped: no bonsai GGUF (KONYOK_MODELS_BONSAI)");
        return;
    };
    let opts = konyok_graph::LoadOptions {
        n_ctx: 512,
        ..konyok_graph::LoadOptions::default()
    };
    let g = load_graph("qwen35", &path, &opts);
    let lm = g.as_causal_lm().unwrap();
    const N: usize = 72;
    let _warm = greedy(lm, false, 8);
    let mut tps = [Vec::new(), Vec::new()];
    let mut first: [Option<Run>; 2] = [None, None];
    for _ in 0..3 {
        for (k, replay) in [false, true].into_iter().enumerate() {
            let r0 = hg::replays();
            let (toks, bits, times) = greedy(lm, replay, N);
            let n_rep = hg::replays() - r0;
            let total: f64 = times.iter().sum();
            let steady: f64 = times[16..].iter().sum();
            let (all, st) = (
                times.len() as f64 / total,
                (times.len() - 16) as f64 / steady,
            );
            eprintln!(
                "replay={replay}: {} steps, {n_rep} replays, {all:.2} tok/s all, {st:.2} tok/s steady (steps 17..)",
                times.len()
            );
            if replay {
                assert!(n_rep > 0, "no step was replayed (R03-g32?)");
            } else {
                assert_eq!(n_rep, 0);
            }
            tps[k].push((all, st));
            match &first[k] {
                None => first[k] = Some((toks, bits, times)),
                Some(f) => assert!(
                    f.0 == toks && f.1 == bits,
                    "run-to-run drift, replay={replay}"
                ),
            }
        }
    }
    let (off, on) = (first[0].as_ref().unwrap(), first[1].as_ref().unwrap());
    eprintln!("tokens: {:?}", off.0);
    for (i, (a, b)) in on.1.iter().zip(&off.1).enumerate() {
        if a != b {
            let max = a
                .iter()
                .zip(b)
                .map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs())
                .fold(0f32, f32::max);
            eprintln!("step {i}: max abs diff {max:e}");
        }
    }
    eprintln!("tok/s (all, steady) off: {:?}", tps[0]);
    eprintln!("tok/s (all, steady) on:  {:?}", tps[1]);
    assert!(on.0 == off.0, "replayed tokens differ from eager");
    assert!(on.1 == off.1, "replayed logits differ from eager");
}
