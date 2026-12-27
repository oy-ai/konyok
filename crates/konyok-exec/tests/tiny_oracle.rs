// SPDX-License-Identifier: Apache-2.0

//! The qwen35 graph model against llama.cpp-hh's own CPU build (the L2 golden build,
//! `tools/llamacpp-ref` `cpu-avx2` at `hh-r1-sg1`, 4 threads, flash attention on, F16 KV, `n_ctx`
//! 512) on konyok-testkit's tiny qwen35 GGUF (`tests/data/tiny-oracle`). Moved from the deleted qwen35
//! plugin (MDF-only, 2026-12-14; the plugin is frozen at tag `plugin-ref-v0`, where
//! `plugins/konyok-model-qwen35/tools/tiny-oracle.sh` regenerates the oracle). Under the `GgmlCpu`
//! profile the emulation is bit-faithful, so the bar is 1e-4 on every logit where L2 allows 2e-2:
//! prompt logits of every position (one-chunk and tiled flash attention, a 247-token prompt),
//! greedy 32 identical and the decode steps' top-8 logits (split-KV flash attention once the KV
//! view reaches 512 = past 256 tokens) within the same bar.
//!
//! On a GPU (`KONYOK_EXEC_DEVICE`, e.g. `vulkan:0` in the job-runner job engine-vulkan-ci) the bar is
//! the definition of done's 2e-2 on every logit instead, greedy 32 still identical.
//!
//! This binary holds one test: it sets `KONYOK_GGML_THREADS` (the oracle's thread count, which the
//! split-KV path depends on) before any other thread could read the environment.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::{dev, device_name, load_graph};
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_graph::{
    CausalLm, ForwardBatch, ForwardCtx, LoadOptions, ScheduleRegistry, SeqChunk, SequenceCache,
};
use konyok_ops::NumericsProfile;
use konyok_testkit::golden;
use std::path::{Path, PathBuf};

/// flex or the CubeCL CPU runtime: where the `GgmlCpu` emulation is bit-faithful to the oracle.
fn on_host() -> bool {
    matches!(device_name().as_str(), "flex" | "cpu")
}

/// konyok-testkit's tiny qwen35 GGUF (seed 7) with every `ssm_a` made negative
/// (`a = -(|a| + 0.05)`), as in real checkpoints; the oracle ran on these bytes.
fn tiny_path() -> PathBuf {
    let _ = dev();
    let dir = konyok_testkit::tiny::scratch_dir("qwen35-oracle");
    let path = konyok_testkit::tiny::qwen35::write(&dir, 7).unwrap();
    negate_ssm_a(&path);
    path
}

fn negate_ssm_a(path: &Path) {
    let src = konyok_loader::open_weights(path).unwrap();
    let mut bytes = std::fs::read(path).unwrap();
    for name in src
        .tensor_names()
        .into_iter()
        .filter(|n| n.ends_with(".ssm_a"))
    {
        let raw = src.tensor(&name).unwrap();
        let old = raw.bytes.as_slice().to_vec();
        let at = bytes
            .windows(old.len())
            .position(|w| w == old.as_slice())
            .unwrap();
        assert!(
            bytes[at + 1..]
                .windows(old.len())
                .all(|w| w != old.as_slice()),
            "{name}: data bytes not unique in the file"
        );
        for (i, c) in old.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*c);
            let neg = -(v.abs() + 0.05);
            bytes[at + 4 * i..at + 4 * i + 4].copy_from_slice(&neg.to_le_bytes());
        }
    }
    drop(src);
    std::fs::write(path, bytes).unwrap();
}

fn new_cache(lm: &dyn CausalLm) -> ContiguousSequenceCache {
    let seq = ScheduleRegistry::require("sequential").unwrap();
    ContiguousSequenceCache::new(&lm.cache_layout(seq).unwrap(), 512)
}

/// One forward of `chunks` (tokens, all_logits) over `caches`; per-sequence logits.
fn forward(
    lm: &dyn CausalLm,
    chunks: &[(&[u32], bool)],
    caches: &mut [&mut dyn SequenceCache],
) -> Vec<Vec<f32>> {
    let seq = ScheduleRegistry::require("sequential").unwrap();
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
        schedule: seq,
        tap: None,
    };
    let out = lm.forward(&batch, caches, &mut ctx).unwrap();
    out.logits
        .into_iter()
        .map(|t| konyok_ops::tensor::to_host(t).unwrap())
        .collect()
}

fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u32
}

fn prompt(lm: &dyn CausalLm, text: &str) -> Vec<u32> {
    lm.tokenizer().encode(text, false).unwrap()
}

/// The committed oracle dump of the tiny model (llama.cpp-hh CPU, pinned build).
fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny-oracle")
}

#[test]
fn matches_llama_cpp_hh_on_the_tiny_model() {
    // SAFETY: the only test of this binary, run before the model (and any thread that reads the
    unsafe { std::env::set_var("KONYOK_GGML_THREADS", "4") };
    let dir = oracle_dir();
    let dump = golden::Dump::open(&dir).unwrap();
    let path = tiny_path();
    let opts = LoadOptions {
        n_ctx: 512,
        numerics: NumericsProfile::GgmlCpu,
        ..LoadOptions::default()
    };
    let m = load_graph("qwen35", &path, &opts);
    let lm = m.as_causal_lm().unwrap();
    assert_eq!(
        Some(dump.index.model_sha256.clone()),
        m.info().weights_sha256,
        "tiny GGUF changed: regenerate the oracle"
    );
    let bar: f32 = if on_host() { 1e-4 } else { 2e-2 };
    eprintln!("tiny oracle on {}: bar {bar:e}", device_name());
    let mut worst = 0.0f32;
    for case in &dump.index.cases {
        let rec = dump.greedy(&case.id).unwrap();
        let (hdr, want) = dump.logits(&case.id).unwrap();
        let [n_pos, vocab] = [hdr.shape[0], hdr.shape[1]];
        assert_eq!(prompt(lm, &read_prompt(&case.id)), rec.prompt_tokens);
        let mut c = new_cache(lm);
        let got = forward(lm, &[(&rec.prompt_tokens, true)], &mut [&mut c]).remove(0);
        let mut bad = Vec::new();
        for p in 0..n_pos {
            let d = got[p * vocab..(p + 1) * vocab]
                .iter()
                .zip(&want[p * vocab..(p + 1) * vocab])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            worst = worst.max(d);
            if d > bar {
                bad.push((p, d));
            }
        }
        eprintln!(
            "{}: {} positions, {} over {bar:e}: {:?}",
            case.id,
            n_pos,
            bad.len(),
            &bad[..bad.len().min(8)]
        );
        assert!(
            bad.is_empty(),
            "{}: positions over {bar:e}: {bad:?}",
            case.id
        );
        let mut row = got[(rec.prompt_tokens.len() - 1) * vocab..].to_vec();
        let mut toks = Vec::new();
        for (step, top) in rec.top.iter().enumerate() {
            for &(id, v) in top {
                let d = (row[id as usize] - v).abs();
                worst = worst.max(d);
                assert!(
                    d <= bar,
                    "{} greedy step {step} id {id}: {} vs {v}",
                    case.id,
                    row[id as usize]
                );
            }
            let next = argmax(&row);
            toks.push(next);
            if toks.len() == rec.tokens.len() {
                break;
            }
            row = forward(lm, &[(&[next], false)], &mut [&mut c]).remove(0);
        }
        assert_eq!(toks, rec.tokens, "{} greedy", case.id);
    }
    eprintln!("tiny oracle: max |dlogit| {worst:e}");
}

fn read_prompt(id: &str) -> String {
    let cases = golden::read_prompts(&oracle_dir().join("prompts.jsonl")).unwrap();
    cases.into_iter().find(|c| c.id == id).unwrap().text
}
