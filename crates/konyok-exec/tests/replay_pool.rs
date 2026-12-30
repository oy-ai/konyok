// SPDX-License-Identifier: Apache-2.0

//! R03-pool: device memory stays bounded under decode (replayed or eager). Many fresh sequences
//! of changing prompt lengths, 3-token chunks between decode steps (each one re-records): neither
//! the pool's reserved bytes nor the driver's used bytes may grow after warm-up.
//!
//! Root cause it guards (the Linux CUDA box 2026-12-10): cubecl-server's periodic pool cleanup only queued its
//! page deallocations in cubecl-cuda's `GpuStorage`, which frees on `flush`, and only an explicit
//! cleanup flushed: ~2.6 KiB of device memory per decode step stayed allocated (the R03-why soak:
//! ~1.45 GB/min, the pool's own report flat) until the device was full; then captures were refused.
//! Fixed in `vendor/cubecl-server` (`PATCHES.md`, R03-pool). The driver's used bytes are
//! device-wide: run it beside a resident model whose memory does not change.
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_graph::{CausalLm, LoadOptions, Model};
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn model() -> Box<dyn Model> {
    let over = [
        ("qwen35.ssm.state_size", 32),
        ("qwen35.ssm.time_step_rank", 4),
        ("qwen35.ssm.inner_size", 128),
    ];
    let opts = LoadOptions {
        n_ctx: 512,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    load_graph("qwen35", &tiny_with("qwen35", true, "-pool", &over), &opts)
}

/// (reserved bytes of the device pool, bytes the driver reports used on the device).
fn pool(device: &burn::tensor::Device) -> (u64, u64) {
    let reserved = device
        .memory_pool_usage()
        .map(|u| u.bytes_reserved)
        .unwrap_or(0);
    let used = konyok_backend::BackendRegistry::require("cuda")
        .and_then(|b| b.memory(0))
        .map(|m| m.total.0.saturating_sub(m.free.0))
        .unwrap_or(0);
    (reserved, used)
}

/// `seqs` fresh sequences of an 8-token prompt and `steps` decode steps; the pool after each.
fn run(
    lm: &dyn CausalLm,
    seqs: usize,
    steps: u32,
    device: &burn::tensor::Device,
) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for s in 0..seqs {
        let mut c = konyok_cache::contiguous::ContiguousSequenceCache::new(
            &lm.cache_layout(konyok_graph::ScheduleRegistry::require("sequential").unwrap())
                .unwrap(),
            512,
        );
        let k = env("KONYOK_POOL_LENS", 10).max(1);
        forward(
            lm,
            &[(&prompt(4 + s % k + if k == 1 { 4 } else { 0 }, 277), false)],
            &mut [&mut c],
        );
        let chunks = env("KONYOK_POOL_CHUNKS", 1) == 1;
        for j in 0..steps {
            if chunks && j % 10 == 9 {
                forward(lm, &[(&[1, 2, 3], false)], &mut [&mut c]);
            }
            forward(lm, &[(&[(j * 7 + s as u32) % 277], false)], &mut [&mut c]);
        }
        drop(c);
        out.push(pool(device));
    }
    out
}

#[test]
#[ignore = "R03-pool: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn pool_stays_bounded_under_replay() {
    let (device, _) = dev();
    assert!(
        hg::is_cuda(&device),
        "needs a CUDA device, got {}",
        device_name()
    );
    let seqs = env("KONYOK_POOL_SEQS", 160);
    let steps = env("KONYOK_POOL_STEPS", 60) as u32;
    let m = model();
    let lm = m.as_causal_lm().unwrap();
    let replay = env("KONYOK_POOL_REPLAY", 1) == 1;
    konyok_exec::replay::set_on(Some(replay));
    hg::set_mode(Some(replay));
    for k in 0..env("KONYOK_POOL_LOADS", 0) {
        let m2 = model();
        let l2 = m2.as_causal_lm().unwrap();
        run(l2, 1, 8, &device);
        drop(m2);
        let (r, u) = pool(&device);
        println!(
            "POOL load {k:3}: pool reserved {:8.1} MiB, device used {:8.1} MiB",
            r as f64 / 1048576.0,
            u as f64 / 1048576.0
        );
    }
    let r0 = hg::replays();
    let series = run(lm, seqs, steps, &device);
    let replays = hg::replays() - r0;
    hg::set_mode(None);
    konyok_exec::replay::set_on(None);
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    println!(
        "POOL device used: start {:.1} MiB, after warm-up {:.1} MiB, end {:.1} MiB",
        mib(series[0].1),
        mib(series[seqs / 4].1),
        mib(series[seqs - 1].1)
    );
    for (i, (r, u)) in series.iter().enumerate() {
        if i < 3 || i % 10 == 9 || i + 1 == series.len() {
            println!(
                "POOL seq {i:3}: pool reserved {:8.1} MiB, device used {:8.1} MiB",
                mib(*r),
                mib(*u)
            );
        }
    }
    let warm = series[seqs / 4].0;
    let last = series[seqs - 1].0;
    println!(
        "POOL replay={replay} {seqs} seqs x {steps} steps, {replays} replays: reserved after warm-up {:.1} MiB, at the end {:.1} MiB",
        mib(warm),
        mib(last)
    );
    assert!(!replay || replays > 0, "nothing replayed");
    assert!(
        last <= warm + warm / 5 + (16 << 20),
        "the pool grew from {:.1} MiB after warm-up to {:.1} MiB",
        mib(warm),
        mib(last)
    );
    let (used_warm, used_end) = (series[seqs / 4].1, series[seqs - 1].1);
    assert!(
        used_end <= used_warm + (8 << 20),
        "device memory grew {:.1} MiB after warm-up (pool flat): frees left queued?",
        mib(used_end.saturating_sub(used_warm))
    );
}

/// Diagnostic (R03-pool): the driver's used bytes over `KONYOK_MICRO_N` repetitions of one operation
/// (`KONYOK_MICRO` = `dl`: download a small tensor; `alloc`: make and drop one; `seq`: a fresh cache
/// with an 8-token prefill, eager).
#[test]
#[ignore = "R03-pool diagnostic"]
fn micro_driver_memory() {
    let (device, _) = dev();
    let what = std::env::var("KONYOK_MICRO").unwrap_or_else(|_| "dl".into());
    let n = env("KONYOK_MICRO_N", 2000);
    let m = model();
    let lm = m.as_causal_lm().unwrap();
    konyok_exec::replay::set_on(Some(false));
    hg::set_mode(Some(false));
    let t = burn::tensor::Tensor::<2>::ones([1, 277], &device);
    let before = pool(&device).1;
    for i in 0..n {
        match what.as_str() {
            "dl" => {
                konyok_ops::tensor::to_host(t.clone()).unwrap();
            }
            "alloc" => {
                let x = burn::tensor::Tensor::<2>::ones([1, 277 + i % 7], &device);
                drop(x);
            }
            "dec" => {
                thread_local! {
                    static C: std::cell::RefCell<Option<(konyok_cache::contiguous::ContiguousSequenceCache, u32)>> = const { std::cell::RefCell::new(None) };
                }
                C.with(|c| {
                    let mut c = c.borrow_mut();
                    if c.as_ref().is_none_or(|(_, k)| *k >= 200) {
                        let mut nc = new_cache(lm);
                        forward(lm, &[(&prompt(8, 277), false)], &mut [&mut nc]);
                        *c = Some((nc, 0));
                    }
                    if let Some((cc, k)) = c.as_mut() {
                        forward(lm, &[(&[(i % 277) as u32], false)], &mut [cc]);
                        *k += 1;
                    }
                });
            }
            _ => {
                let mut c = new_cache(lm);
                forward(lm, &[(&prompt(8, 277), false)], &mut [&mut c]);
            }
        }
        if i % (n / 5).max(1) == 0 {
            println!(
                "MICRO {what} {i:6}: device used +{:.1} MiB",
                (pool(&device).1 as f64 - before as f64) / 1048576.0
            );
        }
    }
    println!(
        "MICRO {what} {n}: device used +{:.1} MiB",
        (pool(&device).1 as f64 - before as f64) / 1048576.0
    );
    hg::set_mode(None);
    konyok_exec::replay::set_on(None);
}
