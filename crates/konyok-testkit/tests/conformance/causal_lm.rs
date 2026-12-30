// SPDX-License-Identifier: Apache-2.0

//! `CausalLm` conformance (task bonsai): every registered architecture whose spec family is
//! `causal_lm` must have a tiny checkpoint — its own `ModelArch::tiny_checkpoint` writer, or one in
//! `konyok_testkit::tiny` (listed in [`tiny_checkpoint`]) — and
//! satisfy the capability's contract on it, on flex, under the `GgmlCpu` and `F32` profiles:
//!
//! * the cache layout follows the schedule (one slot per visited layer, `slot_layer` = layer);
//! * `forward` returns `[1, vocab]` (last) or `[n, vocab]` (`all_logits`) per sequence and advances
//!   every cache by its chunk;
//! * prefill in one forward == token by token == two chunks (bit for bit under `GgmlCpu` below the
//!   64-query tiled-attention threshold, where llama.cpp also takes one path; ≤ 1e-4 under `F32`);
//! * a batch of two sequences == two separate forwards (same bars);
//! * the L4 scheduler (paged KV, `PagedView` reads) produces the same greedy tokens as the plain
//!   forward loop over a contiguous cache;
//! * bad input (empty chunk, wrong `pos0`, out-of-vocabulary id, missing cache) is an `Err` and
//!   leaves the caches untouched.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::linked;
use burn::tensor::Tensor;
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{
    Event, Scheduler, SchedulerConfig, SelectOutcome, SeqRequest, SlotConfig, SlotId,
    TokenSelector, Unlimited,
};
use konyok_graph::{
    ArchRegistry, CausalLm, ForwardBatch, ForwardCtx, LoadOptions, Model, ScheduleRegistry,
    SeqChunk, SequenceCache, load_model,
};
use konyok_loader::arch::ModelFamily;
use konyok_ops::NumericsProfile;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// The tiny checkpoint of an architecture: konyok-testkit's writers first, else the plugin's own
/// `ModelArch::tiny_checkpoint` (a new plugin ships its writer; no edit here).
fn tiny_checkpoint(arch: &str) -> Option<PathBuf> {
    let dir = konyok_testkit::tiny::scratch_dir(&format!("conf-{arch}"));
    match arch {
        "qwen35" => Some(konyok_testkit::tiny::qwen35::write(&dir, 3).expect("tiny qwen35")),
        "qwen3" | "qwen35moe" | "dory2" => {
            Some(konyok_testkit::tiny::mdf::write(arch, &dir, 3).expect("tiny mdf"))
        }
        _ if METAL_ONLY.contains(&arch) => {
            let doc = konyok_mdf::MdfRegistry::require(arch)
                .expect("mdf")
                .def()
                .yaml;
            Some(konyok_testkit::tiny::mdf::write_doc(arch, doc, &dir, 3).expect("tiny mdf"))
        }
        "toyllama" => Some(
            konyok_testkit::tiny::toyllama::write(&dir, &Default::default(), 7)
                .expect("tiny toyllama"),
        ),
        "gemma4" => Some(konyok_testkit::tiny::gemma4::write(&dir, 7).expect("tiny gemma4")),
        "dory" => Some(
            konyok_testkit::tiny::dory::write(
                &dir,
                &Default::default(),
                7,
                konyok_testkit::tiny::dory::Weights::F32,
            )
            .expect("tiny dory"),
        ),
        _ => ArchRegistry::require(arch)
            .ok()?
            .tiny_checkpoint(&dir)
            .map(|r| r.unwrap_or_else(|e| panic!("{arch}: tiny checkpoint: {e}"))),
    }
}

/// The architectures of `konyok_exec::arch_plan`: only the Metal plan executor runs them. The CPU
/// refuses their load ([`metal_only_archs_are_refused_on_the_cpu`]), so the behaviour tests below
/// run on [`cpu_archs`].
const METAL_ONLY: [&str; 3] = ["qwen4exp", "deepseek41", "hy_v4"];

fn cpu_archs() -> Vec<&'static str> {
    let mut archs = causal_archs();
    archs.retain(|arch| !METAL_ONLY.contains(arch));
    archs
}

fn causal_archs() -> Vec<&'static str> {
    let _ = linked();
    ArchRegistry::all()
        .into_iter()
        .filter(|a| a.spec().expect("spec").family == ModelFamily::CausalLm)
        .map(|a| konyok_core::Plugin::id(a))
        .filter(|id| *id != "mdf_embedded")
        .collect()
}

/// The architectures whose [`prefill_equals_incremental_and_chunked`] runs on an F32 cache under
/// the `F32` profile. dory2's two paths differ by f32 rounding alone, which moves
/// single keys or values over an F16 rounding boundary, and its loops amplify that beyond the bar.
/// Its F16 cache is checked against the f64 reference (`dory2_reference` in `konyok-exec`).
const PREFILL_ON_F32_CACHE: [&str; 1] = ["dory2"];

fn load(arch: &str, numerics: NumericsProfile) -> Box<dyn Model> {
    load_with_cache(arch, numerics, LoadOptions::default().kv_dtype)
}

fn load_with_cache(
    arch: &str,
    numerics: NumericsProfile,
    kv_dtype: konyok_core::DType,
) -> Box<dyn Model> {
    let path = tiny_checkpoint(arch).unwrap_or_else(|| panic!("{arch}: no tiny checkpoint"));
    let (dev, caps) = konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap();
    let opts = LoadOptions {
        n_ctx: 256,
        numerics,
        kv_dtype,
        ..LoadOptions::default()
    };
    load_model(&path, dev, caps, &opts).unwrap()
}

fn host(t: Tensor<2>) -> Vec<f32> {
    konyok_ops::tensor::to_host(t).unwrap()
}

fn cache(lm: &dyn CausalLm) -> ContiguousSequenceCache {
    let s = ScheduleRegistry::require("sequential").unwrap();
    ContiguousSequenceCache::new(&lm.cache_layout(s).unwrap(), 256)
}

fn run(
    lm: &dyn CausalLm,
    chunks: &[(&[u32], bool)],
    caches: &mut [&mut dyn SequenceCache],
) -> konyok_core::Result<Vec<Tensor<2>>> {
    let s = ScheduleRegistry::require("sequential").unwrap();
    let batch = ForwardBatch {
        seqs: chunks
            .iter()
            .zip(caches.iter())
            .map(|((t, all), c)| SeqChunk {
                tokens: t.to_vec(),
                pos0: c.n_past(),
                all_logits: *all,
                adapter: None,
                media: Vec::new(),
            })
            .collect(),
    };
    let mut ctx = ForwardCtx {
        schedule: s,
        tap: None,
    };
    Ok(lm.forward(&batch, caches, &mut ctx)?.logits)
}

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
}

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b as u32
}

const PROFILES: [(NumericsProfile, f32); 2] = [
    (NumericsProfile::GgmlCpu, 0.0),
    (NumericsProfile::F32, 1e-4),
];

#[test]
fn every_causal_arch_has_a_tiny_checkpoint() {
    let archs = causal_archs();
    assert!(archs.contains(&"qwen35"), "{archs:?}");
    for a in archs {
        assert!(tiny_checkpoint(a).is_some(), "{a}: add a tiny checkpoint");
    }
}

/// The load on the CPU is an error, not a model. An architecture that starts to load there leaves
/// [`METAL_ONLY`] and joins the behaviour tests.
#[test]
fn metal_only_archs_are_refused_on_the_cpu() {
    let archs = causal_archs();
    for arch in METAL_ONLY {
        assert!(archs.contains(&arch), "{arch} is not registered");
        let path = tiny_checkpoint(arch).unwrap();
        let (dev, caps) = konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap();
        match load_model(&path, dev, caps, &LoadOptions::default()) {
            Ok(_) => panic!("{arch} loads on the CPU: remove it from METAL_ONLY"),
            Err(e) => eprintln!("conformance: {arch} refused on the CPU: {e}"),
        }
    }
}

#[test]
fn layout_shapes_and_cache_advance() {
    for arch in cpu_archs() {
        let m = load(arch, NumericsProfile::GgmlCpu);
        let lm = m.as_causal_lm().unwrap();
        let s = ScheduleRegistry::require("sequential").unwrap();
        let layout = lm.cache_layout(s).unwrap();
        assert_eq!(layout.n_slots(), m.info().n_layers, "{arch}");
        assert_eq!(
            layout.slot_layer,
            (0..m.info().n_layers).collect::<Vec<_>>(),
            "{arch}"
        );
        let vocab = m.info().vocab_size.unwrap();
        assert_eq!(lm.tokenizer().vocab_size(), vocab, "{arch}");
        let ids = lm.tokenizer().encode("the hell in the end", false).unwrap();
        let text = lm.tokenizer().decode(&ids, false).unwrap();
        assert_eq!(text, "the hell in the end", "{arch}");
        let mut c = cache(lm);
        let out = run(lm, &[(&ids, true)], &mut [&mut c]).unwrap();
        assert_eq!(out[0].dims(), [ids.len(), vocab], "{arch}");
        assert_eq!(c.n_past(), ids.len(), "{arch}");
        let out = run(lm, &[(&ids[..2], false)], &mut [&mut c]).unwrap();
        assert_eq!(out[0].dims(), [1, vocab], "{arch}");
        assert_eq!(c.n_past(), ids.len() + 2, "{arch}");
    }
}

#[test]
fn prefill_equals_incremental_and_chunked() {
    for arch in cpu_archs() {
        for (p, tol) in PROFILES {
            let on_f32 = p == NumericsProfile::F32 && PREFILL_ON_F32_CACHE.contains(&arch);
            let kv_dtype = if on_f32 {
                konyok_core::DType::F32
            } else {
                LoadOptions::default().kv_dtype
            };
            let m = load_with_cache(arch, p, kv_dtype);
            let lm = m.as_causal_lm().unwrap();
            let ids = lm
                .tokenizer()
                .encode("the hell in the  the hello Привет мир", false)
                .unwrap();
            assert!(ids.len() < 64);
            let mut c = cache(lm);
            let all = host(run(lm, &[(&ids, true)], &mut [&mut c]).unwrap().remove(0));
            let v = all.len() / ids.len();
            let mut c1 = cache(lm);
            for (i, id) in ids.iter().enumerate() {
                let r = host(
                    run(lm, &[(std::slice::from_ref(id), false)], &mut [&mut c1])
                        .unwrap()
                        .remove(0),
                );
                assert!(
                    close(&r, &all[i * v..(i + 1) * v], tol),
                    "{arch} {p:?} pos {i}"
                );
            }
            let mut c2 = cache(lm);
            let a = host(
                run(lm, &[(&ids[..5], true)], &mut [&mut c2])
                    .unwrap()
                    .remove(0),
            );
            let b = host(
                run(lm, &[(&ids[5..], true)], &mut [&mut c2])
                    .unwrap()
                    .remove(0),
            );
            assert!(close(&a, &all[..5 * v], tol), "{arch} {p:?} chunk 1");
            assert!(close(&b, &all[5 * v..], tol), "{arch} {p:?} chunk 2");
        }
    }
}

#[test]
fn a_batch_equals_separate_forwards() {
    for arch in cpu_archs() {
        for (p, tol) in PROFILES {
            let m = load(arch, p);
            let lm = m.as_causal_lm().unwrap();
            let p1 = lm.tokenizer().encode("the hell in", false).unwrap();
            let p2 = lm.tokenizer().encode("Привет мир, the end", false).unwrap();
            let solo: Vec<Vec<f32>> = [&p1, &p2]
                .iter()
                .map(|t| {
                    let mut c = cache(lm);
                    host(run(lm, &[(t, true)], &mut [&mut c]).unwrap().remove(0))
                })
                .collect();
            let (mut a, mut b) = (cache(lm), cache(lm));
            let got: Vec<Vec<f32>> = run(lm, &[(&p1, true), (&p2, true)], &mut [&mut a, &mut b])
                .unwrap()
                .into_iter()
                .map(host)
                .collect();
            for i in 0..2 {
                assert!(close(&got[i], &solo[i], tol), "{arch} {p:?} sequence {i}");
            }
        }
    }
}

struct Greedy(Arc<Mutex<Vec<u32>>>);

impl TokenSelector for Greedy {
    fn select(&mut self, _slot: SlotId, logits: Tensor<2>) -> konyok_core::Result<SelectOutcome> {
        let id = argmax(&host(logits));
        self.0.lock().unwrap().push(id);
        Ok(SelectOutcome::Token { id, logprob: None })
    }
}

#[test]
fn the_scheduler_reproduces_the_forward_loop() {
    for arch in cpu_archs() {
        for (p, _) in PROFILES {
            let m = load(arch, p);
            let lm = m.as_causal_lm().unwrap();
            let prompts = [
                lm.tokenizer().encode("the hell in the end", false).unwrap(),
                lm.tokenizer().encode("Привет мир", false).unwrap(),
            ];
            let n_gen = 6;
            let want: Vec<Vec<u32>> = prompts
                .iter()
                .map(|t| {
                    let mut c = cache(lm);
                    let mut row = host(run(lm, &[(t, false)], &mut [&mut c]).unwrap().remove(0));
                    let mut out = Vec::new();
                    for _ in 0..n_gen {
                        let id = argmax(&row);
                        out.push(id);
                        row = host(run(lm, &[(&[id], false)], &mut [&mut c]).unwrap().remove(0));
                    }
                    out
                })
                .collect();
            let s = ScheduleRegistry::require("sequential").unwrap();
            let (dev, _) = konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap();
            let cfg = SchedulerConfig {
                slots: SlotConfig {
                    n_slots: 2,
                    step_tokens: 64,
                    prefill_chunk: 64,
                },
                n_ctx: 128,
                page_tokens: 8,
                ..SchedulerConfig::default()
            };
            let mut sched = Scheduler::new(lm, s, cfg, &dev, Arc::new(Unlimited)).unwrap();
            let got: Vec<Arc<Mutex<Vec<u32>>>> =
                (0..2).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
            for (i, t) in prompts.iter().enumerate() {
                sched
                    .submit(SeqRequest {
                        id: i as u64,
                        prompt: t.clone(),
                        max_tokens: n_gen,
                        selector: Box::new(Greedy(got[i].clone())),
                        adapter: None,
                        lease: None,
                        use_prompt_cache: false,
                        fast: false,
                        drafter: None,
                        stream: None,
                        media: Vec::new(),
                    })
                    .unwrap();
            }
            for rep in sched.run_until_idle(lm, 1000).unwrap() {
                for e in rep.events {
                    assert!(!matches!(e, Event::Failed { .. }), "{arch} {p:?}: {e:?}");
                }
            }
            for i in 0..2 {
                assert_eq!(*got[i].lock().unwrap(), want[i], "{arch} {p:?} request {i}");
            }
        }
    }
}

/// Proposes the plain run's continuation with a wrong token in every third draft (so the
/// scheduler both accepts and rejects).
struct Oracle {
    prompt_len: usize,
    want: Vec<u32>,
    calls: usize,
}

impl konyok_cache::Drafter for Oracle {
    fn propose(&mut self, history: &[u32], max: usize) -> konyok_core::Result<Vec<u32>> {
        self.calls += 1;
        let g = history.len() - self.prompt_len;
        let mut d: Vec<u32> = self.want.iter().skip(g).take(max).copied().collect();
        if self.calls.is_multiple_of(3)
            && let Some(x) = d.get_mut(max / 2)
        {
            *x = x.wrapping_add(1) % 64;
        }
        Ok(d)
    }

    fn accepted(&mut self, _n: usize) {}
}

#[test]
fn speculative_steps_reproduce_plain_decode() {
    for arch in cpu_archs() {
        for (p, _) in PROFILES {
            let m = load(arch, p);
            let lm = m.as_causal_lm().unwrap();
            let prompt = lm
                .tokenizer()
                .encode("the hell in the end of the", false)
                .unwrap();
            let n_gen = 14;
            let s = ScheduleRegistry::require("sequential").unwrap();
            let (dev, _) = konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap();
            let cfg = |spec: bool| SchedulerConfig {
                slots: SlotConfig {
                    n_slots: 1,
                    step_tokens: 64,
                    prefill_chunk: 64,
                },
                n_ctx: 128,
                page_tokens: 8,
                speculative: konyok_cache::SpecConfig {
                    enabled: spec,
                    max_draft: 3,
                    min_accept: 0.0,
                    ..konyok_cache::SpecConfig::default()
                },
                ..SchedulerConfig::default()
            };
            let mut runs = Vec::new();
            let mut want: Vec<u32> = Vec::new();
            for spec in [false, true] {
                let mut sched =
                    Scheduler::new(lm, s, cfg(spec), &dev, Arc::new(Unlimited)).unwrap();
                let got = Arc::new(Mutex::new(Vec::new()));
                sched
                    .submit(SeqRequest {
                        id: 0,
                        prompt: prompt.clone(),
                        max_tokens: n_gen,
                        selector: Box::new(Greedy(got.clone())),
                        adapter: None,
                        lease: None,
                        use_prompt_cache: false,
                        fast: false,
                        drafter: spec.then(|| {
                            Box::new(Oracle {
                                prompt_len: prompt.len(),
                                want: want.clone(),
                                calls: 0,
                            }) as Box<dyn konyok_cache::Drafter>
                        }),
                        stream: None,
                        media: Vec::new(),
                    })
                    .unwrap();
                let mut stats = None;
                let mut streamed = Vec::new();
                for rep in sched.run_until_idle(lm, 1000).unwrap() {
                    for e in rep.events {
                        match e {
                            Event::Failed { .. } => panic!("{arch} {p:?}: {e:?}"),
                            Event::Token { id, .. } => streamed.push(id),
                            Event::Finished { stats: st, .. } => stats = Some(st),
                        }
                    }
                }
                let got = got.lock().unwrap().clone();
                assert_eq!(streamed, got, "{arch} {p:?}: events vs selections");
                if !spec {
                    want = got.clone();
                }
                let stats = stats.unwrap_or_else(|| {
                    panic!("{arch} {p:?} spec={spec}: no Finished, got {got:?}")
                });
                runs.push((got, stats));
            }
            assert_eq!(runs[1].0, runs[0].0, "{arch} {p:?}: speculative vs plain");
            assert_eq!(runs[1].0.len(), n_gen);
            let st = &runs[1].1;
            if arch == "qwen35" {
                assert!(
                    st.spec_verifies > 0 && st.spec_accepted > 0,
                    "{arch} {p:?}: {st:?}"
                );
                assert!(st.spec_accepted < st.spec_drafted, "{arch} {p:?}: {st:?}");
            }
            eprintln!("{arch} {p:?}: {st:?}");
        }
    }
}

#[test]
fn bad_input_is_an_error_and_changes_nothing() {
    for arch in cpu_archs() {
        let m = load(arch, NumericsProfile::GgmlCpu);
        let lm = m.as_causal_lm().unwrap();
        let vocab = m.info().vocab_size.unwrap() as u32;
        let mut c = cache(lm);
        let s = ScheduleRegistry::require("sequential").unwrap();
        let mut ctx = ForwardCtx {
            schedule: s,
            tap: None,
        };
        let batch = |tokens: Vec<u32>, pos0| ForwardBatch {
            seqs: vec![SeqChunk {
                tokens,
                pos0,
                all_logits: false,
                adapter: None,
                media: Vec::new(),
            }],
        };
        assert!(
            lm.forward(&batch(vec![], 0), &mut [&mut c], &mut ctx)
                .is_err()
        );
        assert!(
            lm.forward(&batch(vec![1], 1), &mut [&mut c], &mut ctx)
                .is_err()
        );
        assert!(
            lm.forward(&batch(vec![vocab], 0), &mut [&mut c], &mut ctx)
                .is_err()
        );
        assert!(lm.forward(&batch(vec![1], 0), &mut [], &mut ctx).is_err());
        assert_eq!(c.n_past(), 0, "{arch}");
        assert!(
            lm.forward(&batch(vec![1, 2], 0), &mut [&mut c], &mut ctx)
                .is_ok()
        );
        assert_eq!(c.n_past(), 2, "{arch}");
    }
}
