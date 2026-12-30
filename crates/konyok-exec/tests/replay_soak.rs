// SPDX-License-Identifier: Apache-2.0

//! R03-why soak: 2–3 graph models decoding at once on their own OS threads with replay on, for
//! `KONYOK_SOAK_SECS` (default 60; the R03-why / R03-free measurements run ≥ 1800), with a mix that makes the
//! step allocate: fresh sequences (prefill), long decodes (the contiguous KV grows, so its
//! storage moves and the runner records again), multi-token chunks in the middle of a sequence,
//! and (`KONYOK_SOAK_LOADER`, default on) a fourth thread that loads a model, runs it a little and
//! drops it every ~15 s (weights upload and frees from a thread that holds no capture lock).
//! Target: no refused capture and no failed forward. The counts by reason come from
//! `Model::mem_status` (`graph_capture_refused`, the `/metrics` counter).
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_graph::{CausalLm, LoadOptions, Model, SequenceCache};
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;
use std::sync::Mutex;
use std::time::{Duration, Instant};

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

const N_CTX: usize = 512;

fn model(tag: &str, over: &[(&str, u64)]) -> Box<dyn Model> {
    let opts = LoadOptions {
        n_ctx: N_CTX,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    load_graph("qwen35", &tiny_with("qwen35", true, tag, over), &opts)
}

fn small(tag: &str, rank: u64) -> Box<dyn Model> {
    model(
        tag,
        &[
            ("qwen35.ssm.state_size", 32),
            ("qwen35.ssm.time_step_rank", rank),
            ("qwen35.ssm.inner_size", 32 * rank),
        ],
    )
}

fn mid(tag: &str) -> Box<dyn Model> {
    model(
        tag,
        &[
            ("qwen35.embedding_length", 256),
            ("qwen35.feed_forward_length", 256),
            ("qwen35.block_count", 8),
            ("qwen35.ssm.state_size", 64),
            ("qwen35.ssm.time_step_rank", 4),
            ("qwen35.ssm.inner_size", 256),
        ],
    )
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n.max(1)
    }
}

/// One forward of `toks`; the logits downloaded. Every failure is an `Err`.
fn step(
    lm: &dyn CausalLm,
    toks: &[u32],
    c: &mut konyok_cache::contiguous::ContiguousSequenceCache,
) -> konyok_core::Result<()> {
    let batch = konyok_graph::ForwardBatch {
        seqs: vec![konyok_graph::SeqChunk {
            tokens: toks.to_vec(),
            pos0: c.n_past(),
            all_logits: false,
            adapter: None,
            media: Vec::new(),
        }],
    };
    let mut refs: Vec<&mut dyn SequenceCache> = vec![c];
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let out = lm.forward(
        &batch,
        &mut refs,
        &mut konyok_graph::ForwardCtx {
            schedule: s,
            tap: None,
        },
    )?;
    for t in out.logits {
        konyok_ops::tensor::to_host(t)?;
    }
    Ok(())
}

#[derive(Default)]
struct Tally {
    steps: u64,
    seqs: u64,
    errors: Vec<String>,
}

fn drive(lm: &dyn CausalLm, seed: u64, until: Instant, t: &Mutex<Tally>) {
    let mut rng = Lcg(seed);
    while Instant::now() < until {
        let mut c = konyok_cache::contiguous::ContiguousSequenceCache::new(
            &lm.cache_layout(konyok_graph::ScheduleRegistry::require("sequential").unwrap())
                .unwrap(),
            N_CTX,
        );
        let n0 = if env("KONYOK_SOAK_FIXED", 0) == 1 {
            8
        } else {
            4 + rng.next(44) as usize
        };
        let p: Vec<u32> = (0..n0).map(|_| rng.next(277) as u32).collect();
        let fail = |e: konyok_core::Error| {
            let mut g = t.lock().unwrap();
            g.errors
                .push(e.to_string().lines().next().unwrap_or("").to_string());
        };
        if let Err(e) = step(lm, &p, &mut c) {
            fail(e);
            continue;
        }
        let len = 16 + rng.next((N_CTX - n0 - 24) as u64) as usize;
        let mut done = 0;
        while done < len && Instant::now() < until {
            let k = if env("KONYOK_SOAK_FIXED", 0) == 0 && rng.next(10) == 0 {
                3
            } else {
                1
            };
            let toks: Vec<u32> = (0..k).map(|_| rng.next(277) as u32).collect();
            if let Err(e) = step(lm, &toks, &mut c) {
                fail(e);
                break;
            }
            done += k;
        }
        let mut g = t.lock().unwrap();
        g.steps += done as u64;
        g.seqs += 1;
    }
}

#[test]
#[ignore = "R03-why soak: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda), minutes"]
fn soak_concurrent_models_replay_on() {
    let (device, _) = dev();
    assert!(
        hg::is_cuda(&device),
        "needs a CUDA device, got {}",
        device_name()
    );
    let secs = env("KONYOK_SOAK_SECS", 60);
    let n = env("KONYOK_SOAK_MODELS", 3).clamp(1, 3) as usize;
    let loader = env("KONYOK_SOAK_LOADER", 1) == 1;
    let all = [small("-soak-a", 4), small("-soak-b", 8), mid("-soak-c")];
    let ms: Vec<&dyn Model> = all.iter().take(n).map(|m| m.as_ref()).collect();
    let replay = env("KONYOK_SOAK_REPLAY", 1) == 1;
    konyok_exec::replay::set_on(Some(replay));
    hg::set_mode(Some(replay));
    let r0 = hg::replays();
    let until = Instant::now() + Duration::from_secs(secs);
    let tallies: Vec<Mutex<Tally>> = (0..n).map(|_| Mutex::new(Tally::default())).collect();
    let loads = Mutex::new((0u64, Vec::<String>::new()));
    std::thread::scope(|s| {
        for (i, m) in ms.iter().enumerate() {
            let lm = m.as_causal_lm().unwrap();
            let t = &tallies[i];
            std::thread::Builder::new()
                .name(format!("soak-{i}"))
                .spawn_scoped(s, move || drive(lm, 17 + i as u64, until, t))
                .unwrap();
        }
        let mon = env("KONYOK_SOAK_MON", 0);
        if mon > 0 {
            let device = device.clone();
            std::thread::Builder::new()
                .name("soak-mon".into())
                .spawn_scoped(s, move || {
                    let t0 = Instant::now();
                    while Instant::now() + Duration::from_secs(mon) < until {
                        std::thread::sleep(Duration::from_secs(mon));
                        let (r, u) = device
                            .memory_pool_usage()
                            .map(|p| (p.bytes_reserved, p.bytes_in_use))
                            .unwrap_or((0, 0));
                        let used = konyok_backend::BackendRegistry::require("cuda")
                            .and_then(|b| b.memory(0))
                            .map(|m| m.total.0.saturating_sub(m.free.0))
                            .unwrap_or(0);
                        println!(
                            "SOAKMON {:5}s pool reserved {:8.1} MiB in use {:8.1} MiB, device used {:8.1} MiB",
                            t0.elapsed().as_secs(),
                            r as f64 / 1048576.0,
                            u as f64 / 1048576.0,
                            used as f64 / 1048576.0
                        );
                    }
                })
                .unwrap();
        }
        if loader {
            let loads = &loads;
            std::thread::Builder::new()
                .name("soak-loader".into())
                .spawn_scoped(s, move || {
                    let mut k = 0u64;
                    while Instant::now() + Duration::from_secs(20) < until {
                        std::thread::sleep(Duration::from_secs(15));
                        let m = small(&format!("-soak-l{}", k % 2), 4);
                        let lm = m.as_causal_lm().unwrap();
                        let mut c = new_cache(lm);
                        let r = step(lm, &prompt(32, 277), &mut c).and_then(|()| {
                            (0..4).try_for_each(|j| step(lm, &[j * 5 % 277], &mut c))
                        });
                        let mut g = loads.lock().unwrap();
                        g.0 += 1;
                        if let Err(e) = r {
                            g.1.push(e.to_string().lines().next().unwrap_or("").to_string());
                        }
                        k += 1;
                    }
                })
                .unwrap();
        }
    });
    let replays = hg::replays() - r0;
    hg::set_mode(None);
    konyok_exec::replay::set_on(None);
    let mut refused_total = 0u64;
    let mut errors_total = 0usize;
    for (i, m) in ms.iter().enumerate() {
        let t = tallies[i].lock().unwrap();
        let st = m.mem_status();
        let refused = st
            .as_ref()
            .and_then(|v| v.get("graph_capture_refused"))
            .cloned()
            .unwrap_or_default();
        refused_total += refused
            .as_object()
            .map(|o| o.values().filter_map(|v| v.as_u64()).sum::<u64>())
            .unwrap_or(0);
        errors_total += t.errors.len();
        let mut kinds: Vec<&String> = t.errors.iter().collect();
        kinds.sort();
        kinds.dedup();
        println!(
            "SOAK model {i}: {} seqs, {} tokens, refused {refused}, {} failed forwards {kinds:?}",
            t.seqs,
            t.steps,
            t.errors.len()
        );
    }
    let l = loads.lock().unwrap();
    println!(
        "SOAK {secs}s, {n} models, loader {loader}: {replays} replays, loader {} loads ({} failed {:?}), refused {refused_total}, failed forwards {errors_total}",
        l.0,
        l.1.len(),
        l.1
    );
    assert!(!replay || replays > 0, "nothing replayed");
    assert_eq!(errors_total + l.1.len(), 0, "failed forwards");
    assert_eq!(refused_total, 0, "refused captures");
}
