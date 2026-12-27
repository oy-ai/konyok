// SPDX-License-Identifier: Apache-2.0

//! Y05, Y06 (konyok-m2b DB3): the weight sites of the semantic gemma4 and dory files are frozen.
//! They equal the logical names of the plugins' TOML specs (`plugins/konyok-model-{gemma4,dory}/arch/*.toml`),
//! so LoRA adapters and taps keep their names, except gemma4's global `rope_freqs`, now bound by
//! the full layers' ropes as `layers.{i}.{q_rope,k_rope}`. Resolved on the D4b tiny checkpoints;
//! gemma4 also with split experts and with a V-less full layer, so every alternative binds.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{GgmlType, SharedBytes};
use konyok_loader::MetaValue;
use konyok_loader::gguf::GgufFile;
use konyok_mdf::resolved::Sources;
use konyok_mdf::tiny::{tiny_dims, tiny_gguf};
use std::collections::BTreeSet;
use std::path::Path;

const GEMMA4: &[&str] = &[
    "output",
    "output_norm",
    "tok_embd",
    "layers.{i}.attn_norm",
    "layers.{i}.attn_post_norm",
    "layers.{i}.down_exps",
    "layers.{i}.down_exps_scale",
    "layers.{i}.ffn_down",
    "layers.{i}.ffn_gate",
    "layers.{i}.ffn_norm",
    "layers.{i}.ffn_post_norm",
    "layers.{i}.ffn_post_norm_1",
    "layers.{i}.ffn_post_norm_2",
    "layers.{i}.ffn_pre_norm_2",
    "layers.{i}.ffn_up",
    "layers.{i}.gate_exps",
    "layers.{i}.gate_up_exps",
    "layers.{i}.k_norm",
    "layers.{i}.k_rope",
    "layers.{i}.out_scale",
    "layers.{i}.q_norm",
    "layers.{i}.q_rope",
    "layers.{i}.router",
    "layers.{i}.router_scale",
    "layers.{i}.up_exps",
    "layers.{i}.wk",
    "layers.{i}.wo",
    "layers.{i}.wq",
    "layers.{i}.wv",
];

const DORY: &[&str] = &[
    "output",
    "output_scale",
    "tok_embd",
    "layers.{i}.ffn_down",
    "layers.{i}.ffn_gate",
    "layers.{i}.ffn_gate_scale",
    "layers.{i}.ffn_up",
    "layers.{i}.ffn_up_scale",
    "layers.{i}.gate_scale",
    "layers.{i}.qk_scale",
    "layers.{i}.residual_alpha",
    "layers.{i}.wgate",
    "layers.{i}.wk",
    "layers.{i}.wo",
    "layers.{i}.wq",
    "layers.{i}.wv",
];

/// The sites of `arch` resolved on its tiny checkpoint with `omit` added to `tiny.omit`, the layer
/// index replaced by `{i}`.
fn sites(arch: &str, omit: &[String]) -> BTreeSet<String> {
    let yaml = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../models/{arch}.mdf.yaml")),
    )
    .unwrap();
    let mut d = tiny_dims(arch).unwrap();
    if !omit.is_empty() {
        let mut all: Vec<MetaValue> = match d.iter().find(|(k, _)| k == "tiny.omit") {
            Some((_, MetaValue::Array(a))) => a.clone(),
            _ => vec![],
        };
        all.extend(omit.iter().map(|s| MetaValue::Str(s.clone())));
        d.retain(|(k, _)| k != "tiny.omit");
        d.push(("tiny.omit".into(), MetaValue::Array(all)));
    }
    let dims: Vec<(&str, MetaValue)> = d.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes = tiny_gguf(&yaml, &dims, &|_| GgmlType::F32, 1).unwrap();
    let g = GgufFile::from_bytes(Path::new("t.gguf"), SharedBytes::from_vec(bytes)).unwrap();
    let src = Sources::main(
        konyok_loader::WeightSource::metadata(&g).clone(),
        konyok_mdf::tensors::index(&g).unwrap(),
    );
    let doc = konyok_mdf::yaml::parse(&yaml, &LIM).unwrap();
    let r = konyok_mdf::resolve::resolve(doc, &src, &[], &LIM).unwrap();
    r.weights
        .iter()
        .map(|w| match w.site.strip_prefix("layers.") {
            Some(rest) => format!("layers.{{i}}.{}", rest.split_once('.').unwrap().1),
            None => w.site.clone(),
        })
        .collect()
}

fn frozen(l: &[&str]) -> BTreeSet<String> {
    l.iter().map(|s| s.to_string()).collect()
}

#[test]
fn gemma4_sites_are_frozen() {
    let mut s = sites("gemma4", &[]);
    assert!(s.contains("layers.{i}.gate_up_exps"), "{s:?}");
    let split = (0..2).map(|i| format!("blk.{i}.ffn_gate_up_exps.weight"));
    s.extend(sites("gemma4", &split.collect::<Vec<_>>()));
    assert_eq!(s, frozen(GEMMA4));
}

#[test]
fn dory_sites_are_frozen() {
    assert_eq!(sites("dory", &[]), frozen(DORY));
}
