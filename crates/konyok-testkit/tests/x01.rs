// SPDX-License-Identifier: Apache-2.0

//! M2a X01 / M2b XB1, per model (rows `X01-<id>`): the registry
//! serves `<id>` by the graph executor (konyok-exec `arch_default::DefaultArch`, description "… (M2a
//! X01)"), and its MDF tiny checkpoint loads through `load_model` and gives finite logits. One test
//! per id; `x01_qwen35` is green with X01-qwen35, the others are `#[ignore]`d until their row (it
//! removes the attribute).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_graph::{ArchRegistry, ForwardBatch, ForwardCtx, LoadOptions, SeqChunk, SequenceCache};
use konyok_loader::MetaValue as M;
use std::path::PathBuf;

/// `dir/tiny-<id>.gguf` from the compiled-in MDF `id` with konyok-testkit's tiny vocabulary.
fn tiny(id: &str) -> PathBuf {
    let dir = konyok_testkit::tiny::scratch_dir(&format!("x01-{id}"));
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

fn switched(id: &str) {
    let _ = konyok_plugins::linked();
    let a = ArchRegistry::require(id).unwrap_or_else(|e| panic!("{id}: {e}"));
    assert!(
        konyok_core::Plugin::description(a).contains("M2a X01"),
        "{id}: the registry still serves the plugin ({})",
        konyok_core::Plugin::description(a)
    );
    let (d, caps) = konyok_backend::open_with_caps(&"flex".parse().unwrap()).unwrap();
    let opts = LoadOptions {
        n_ctx: 64,
        ..LoadOptions::default()
    };
    let m = konyok_graph::load_model(&tiny(id), d, caps, &opts).unwrap();
    let lm = m.as_causal_lm().unwrap();
    let s = konyok_graph::ScheduleRegistry::require("sequential").unwrap();
    let mut c =
        konyok_cache::contiguous::ContiguousSequenceCache::new(&lm.cache_layout(s).unwrap(), 64);
    let mut ctx = ForwardCtx {
        schedule: s,
        tap: None,
    };
    let caches: &mut [&mut dyn SequenceCache] = &mut [&mut c];
    let out = lm
        .forward(
            &ForwardBatch {
                seqs: vec![SeqChunk {
                    tokens: vec![1, 2, 3, 4],
                    pos0: 0,
                    all_logits: false,
                    adapter: None,
                    media: Vec::new(),
                }],
            },
            caches,
            &mut ctx,
        )
        .unwrap();
    let l = out.logits[0]
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert!(
        !l.is_empty() && l.iter().all(|x| x.is_finite()),
        "{id}: logits"
    );
}

#[test]
fn x01_qwen35() {
    switched("qwen35");
}

#[test]
fn x01_qwen3() {
    switched("qwen3");
}

#[test]
fn x01_qwen35moe() {
    switched("qwen35moe");
}

#[test]
fn x01_toyllama() {
    switched("toyllama");
}

#[test]
fn x01_gemma4() {
    switched("gemma4");
}

#[test]
fn x01_dory() {
    switched("dory");
}

/// The ids switched so far (each X01-<id> row adds its id and removes its test's `#[ignore]`).
const SWITCHED: &[&str] = &["qwen35", "qwen3", "toyllama", "dory", "qwen35moe", "gemma4"];

/// With every plugin linked (the plugin crates still register their ids), the registry builds
/// (`validate()`: no conflicting ids) and each switched id is served by konyok-exec's `DefaultArch`:
/// its registration carries `replaces = "<id>"`, so the result does not depend on link order
/// (macOS ld64 vs GNU ld). The other ids are their plugins' until their X01 rows.
#[test]
#[allow(clippy::single_element_loop)]
fn x01_registry_builds_with_every_plugin_linked() {
    let linked = konyok_plugins::linked();
    for c in ["konyok-exec"] {
        assert!(linked.contains(&c), "{c} not linked: {linked:?}");
    }
    ArchRegistry::validate().unwrap();
    let infos = ArchRegistry::infos();
    for id in SWITCHED {
        let i = infos
            .iter()
            .find(|i| i.id == *id)
            .unwrap_or_else(|| panic!("{id}: not served"));
        assert_eq!(i.provider, "konyok-exec", "{id}: {i:?}");
        assert!(i.description.contains("M2a X01"), "{id}: {i:?}");
    }
}
