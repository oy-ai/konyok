// SPDX-License-Identifier: Apache-2.0

//! X01 on the real backend (CUDA): `x01.rs` runs every switched id on the `flex` CPU backend
//! only. Here each id's MDF tiny checkpoint (F32) is loaded through `load_model` on `cuda:0`
//! AND on `flex`, and the same prompt (4 tokens) plus [`STEPS`] one-token decode steps run on
//! both (on CUDA the decode replay is on by default: the steps record and replay where the arch
//! is `replay::VERIFIED`). Asserts: finite logits, the same greedy token at every step, and a
//! relative difference (max |cuda − flex| over max |flex|) of at most [`REL`] per step.
//! Tiny models (n_ctx 64): fits beside a local endpoint (~2 GB of VRAM free on the 3090).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_graph::{ArchRegistry, ForwardBatch, ForwardCtx, LoadOptions, SeqChunk, SequenceCache};
use konyok_loader::MetaValue as M;
use std::path::PathBuf;

/// Decode steps after the prompt.
const STEPS: u32 = 8;
/// Largest relative logit difference CUDA vs flex per step (F32 weights; reduction orders
/// differ between the backends).
const REL: f32 = 1e-3;

/// `dir/tiny-<id>.gguf` from the compiled-in MDF `id` with konyok-testkit's tiny vocabulary (as
/// `x01.rs`).
fn tiny(id: &str) -> PathBuf {
    let dir = konyok_testkit::tiny::scratch_dir(&format!("x01-cuda-{id}"));
    let path = dir.join(format!("tiny-{id}.gguf"));
    let yaml = konyok_mdf::MdfRegistry::require(id).unwrap().def().yaml;
    let mut dims = konyok_mdf::tiny::tiny_dims(id).unwrap();
    let (toks, types) = konyok_testkit::tiny::qwen35::vocab();
    let strs = |v: Vec<String>| M::Array(v.into_iter().map(M::Str).collect());
    let merges = konyok_testkit::tiny::qwen35::MERGES
        .iter()
        .map(|(a, b)| format!("{a} {b}"));
    dims.extend([
        ("tokenizer.ggml.model".to_string(), M::Str("gpt2".into())),
        ("tokenizer.ggml.pre".to_string(), M::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".to_string(), strs(toks)),
        (
            "tokenizer.ggml.token_type".to_string(),
            M::Array(types.into_iter().map(|t| M::Int(i64::from(t))).collect()),
        ),
        ("tokenizer.ggml.merges".to_string(), strs(merges.collect())),
        ("tokenizer.ggml.eos_token_id".to_string(), M::UInt(0)),
    ]);
    let dims: Vec<(&str, M)> = dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes =
        konyok_mdf::tiny::tiny_gguf(yaml, &dims, &|_| konyok_core::GgmlType::F32, 7).unwrap();
    std::fs::write(&path, bytes).unwrap();
    path
}

/// The logits of the prompt's last token, then of each decode step, on `device`.
fn run(id: &str, path: &std::path::Path, device: &str) -> Vec<Vec<f32>> {
    let (d, caps) = konyok_backend::open_with_caps(&device.parse().unwrap())
        .unwrap_or_else(|e| panic!("{id}: open {device}: {e}"));
    let opts = LoadOptions {
        n_ctx: 64,
        ..LoadOptions::default()
    };
    let m = konyok_graph::load_model(path, d, caps, &opts).unwrap();
    let lm = m.as_causal_lm().unwrap();
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let mut c =
        konyok_cache::contiguous::ContiguousSequenceCache::new(&lm.cache_layout(s).unwrap(), 64);
    let mut out = Vec::new();
    let step = |tokens: Vec<u32>, pos0: usize, c: &mut dyn SequenceCache| {
        let mut ctx = ForwardCtx {
            schedule: s,
            tap: None,
        };
        let caches: &mut [&mut dyn SequenceCache] = &mut [c];
        let o = lm
            .forward(
                &ForwardBatch {
                    seqs: vec![SeqChunk {
                        tokens,
                        pos0,
                        all_logits: false,
                        adapter: None,
                        media: Vec::new(),
                    }],
                },
                caches,
                &mut ctx,
            )
            .unwrap_or_else(|e| panic!("{id} on {device}: forward at {pos0}: {e}"));
        o.logits[0].clone().into_data().try_to_vec::<f32>().unwrap()
    };
    out.push(step(vec![1, 2, 3, 4], 0, &mut c));
    for j in 0..STEPS {
        out.push(step(vec![(j * 7 + 5) % 200 + 1], 4 + j as usize, &mut c));
    }
    out
}

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

fn same_on_cuda(id: &str) {
    let _ = konyok_plugins::linked();
    let a = ArchRegistry::require(id).unwrap_or_else(|e| panic!("{id}: {e}"));
    assert!(
        konyok_core::Plugin::description(a).contains("M2a X01"),
        "{id}: the registry still serves the plugin ({})",
        konyok_core::Plugin::description(a)
    );
    let path = tiny(id);
    let want = run(id, &path, "flex");
    let before = konyok_ops::graph::replays();
    let got = run(id, &path, "cuda:0");
    let replays = konyok_ops::graph::replays() - before;
    assert_eq!(got.len(), want.len());
    let mut worst = 0f32;
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            !g.is_empty() && g.len() == w.len() && g.iter().all(|x| x.is_finite()),
            "{id}: step {k}: logits on cuda:0"
        );
        let top = w.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-30);
        let d = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        worst = worst.max(d / top);
        assert!(
            d / top <= REL,
            "{id}: step {k}: cuda:0 vs flex max |d| {d:e} over {top:e} (> {REL:e})"
        );
        assert_eq!(
            argmax(g),
            argmax(w),
            "{id}: step {k}: greedy token cuda:0 vs flex"
        );
    }
    eprintln!(
        "{id}: cuda:0 vs flex over {} steps: worst relative |d| {worst:e}; {replays} replayed",
        got.len()
    );
}

#[test]
#[ignore = "X01 on CUDA: a CUDA device (--features konyok-backend-cuda/cuda, scripts/cargo.sh --gpu)"]
fn x01_cuda_qwen35() {
    same_on_cuda("qwen35");
}

#[test]
#[ignore = "X01 on CUDA: a CUDA device (--features konyok-backend-cuda/cuda, scripts/cargo.sh --gpu)"]
fn x01_cuda_qwen3() {
    same_on_cuda("qwen3");
}

#[test]
#[ignore = "X01 on CUDA: a CUDA device (--features konyok-backend-cuda/cuda, scripts/cargo.sh --gpu)"]
fn x01_cuda_qwen35moe() {
    same_on_cuda("qwen35moe");
}

#[test]
#[ignore = "X01 on CUDA: a CUDA device (--features konyok-backend-cuda/cuda, scripts/cargo.sh --gpu)"]
fn x01_cuda_toyllama() {
    same_on_cuda("toyllama");
}

#[test]
#[ignore = "X01 on CUDA: a CUDA device (--features konyok-backend-cuda/cuda, scripts/cargo.sh --gpu)"]
fn x01_cuda_gemma4() {
    same_on_cuda("gemma4");
}

#[test]
#[ignore = "X01 on CUDA: a CUDA device (--features konyok-backend-cuda/cuda, scripts/cargo.sh --gpu)"]
fn x01_cuda_dory() {
    same_on_cuda("dory");
}
