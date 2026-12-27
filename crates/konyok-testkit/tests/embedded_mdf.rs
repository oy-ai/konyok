// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b EB5 (requirement 1): a checkpoint of an architecture id nothing registered knows
//! (`zz_unknown`) that carries its MDF (`konyok_mdf::embed::put`) is served by `load_model` through
//! `EmbeddedArch`; greedy 8 tokens equal the built-in dory on the same weights.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_core::GgmlType;
use konyok_graph::{CausalLm, ForwardBatch, ForwardCtx, LoadOptions, SeqChunk, SequenceCache};
use konyok_loader::{MetaValue, Metadata};
use konyok_testkit::tiny::qwen35;
use std::path::{Path, PathBuf};

const DORY: &str = include_str!("../../../models/dory.mdf.yaml");

/// The tiny dory checkpoint under architecture id `arch` (the MDF embedded unless `arch` is
/// `dory`), seed 7.
fn write(dir: &Path, arch: &str) -> PathBuf {
    let (toks, types) = qwen35::vocab();
    let strs = |v: Vec<String>| MetaValue::Array(v.into_iter().map(MetaValue::Str).collect());
    let mut meta = Metadata(Default::default());
    for (k, v) in konyok_mdf::tiny::tiny_dims("dory").unwrap() {
        let k = k
            .strip_prefix("dory.")
            .map_or(k.clone(), |r| format!("{arch}.{r}"));
        meta.0.insert(k, v);
    }
    meta.0
        .insert("general.architecture".into(), MetaValue::Str(arch.into()));
    meta.0.extend([
        (
            "tokenizer.ggml.model".to_string(),
            MetaValue::Str("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".to_string(),
            MetaValue::Str("qwen35".into()),
        ),
        ("tokenizer.ggml.tokens".to_string(), strs(toks)),
        (
            "tokenizer.ggml.token_type".to_string(),
            MetaValue::Array(
                types
                    .iter()
                    .map(|&t| MetaValue::Int(i64::from(t)))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            strs(
                qwen35::MERGES
                    .iter()
                    .map(|(a, b)| format!("{a} {b}"))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_string(),
            MetaValue::UInt(0),
        ),
    ]);
    let doc = DORY.replace(
        "gguf_architecture: [dory]",
        &format!("gguf_architecture: [{arch}]"),
    );
    if arch != "dory" {
        konyok_mdf::embed::put(&mut meta, &doc, 2).unwrap();
    }
    let dims: Vec<(&str, MetaValue)> = meta
        .0
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let bytes = konyok_mdf::tiny::tiny_gguf(&doc, &dims, &|_| GgmlType::F32, 7).unwrap();
    let p = dir.join(format!("{arch}.gguf"));
    std::fs::write(&p, bytes).unwrap();
    p
}

fn greedy(path: &Path, n: usize) -> Vec<u32> {
    let (device, caps) = konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap();
    let opts = LoadOptions {
        n_ctx: 256,
        ..LoadOptions::default()
    };
    let m = konyok_graph::load_model(path, device, caps, &opts).unwrap();
    let lm: &dyn CausalLm = m.as_causal_lm().unwrap();
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let mut cache = ContiguousSequenceCache::new(&lm.cache_layout(s).unwrap(), 256);
    let mut toks: Vec<u32> = (3..12).collect();
    let mut out = Vec::new();
    for _ in 0..n {
        let batch = ForwardBatch {
            seqs: vec![SeqChunk {
                tokens: toks.clone(),
                pos0: cache.n_past(),
                all_logits: false,
                adapter: None,
                media: Vec::new(),
            }],
        };
        let mut refs: Vec<&mut dyn SequenceCache> = vec![&mut cache];
        let o = lm
            .forward(
                &batch,
                &mut refs,
                &mut ForwardCtx {
                    schedule: s,
                    tap: None,
                },
            )
            .unwrap();
        let l = konyok_ops::tensor::to_host(o.logits[0].clone()).unwrap();
        let next = (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as u32;
        out.push(next);
        toks = vec![next];
    }
    out
}

#[test]
fn unknown_arch_with_embedded_mdf_serves() {
    let _ = konyok_plugins::linked();
    std::hint::black_box(konyok_exec::__konyok_plugin_anchor());
    let dir = konyok_testkit::tiny::scratch_dir("embedded-mdf");
    std::fs::create_dir_all(&dir).unwrap();
    let unknown = write(&dir, "zz_unknown");
    let builtin = write(&dir, "dory");
    assert_eq!(greedy(&unknown, 8), greedy(&builtin, 8));
    konyok_testkit::tiny::cleanup(&dir);
}
