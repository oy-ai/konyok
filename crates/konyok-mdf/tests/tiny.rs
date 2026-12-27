// SPDX-License-Identifier: Apache-2.0

//! D4: tiny checkpoints generated from the four M2a MDFs resolve against their own headers.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, GgmlType, SharedBytes};
use konyok_loader::MetaValue;
use konyok_loader::gguf::GgufFile;
use konyok_mdf::resolved::{BoundWeight, Resolved, Sources};
use konyok_mdf::tiny::{tiny_dims, tiny_gguf};
use std::path::Path;

fn yaml(arch: &str) -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../models/{arch}.mdf.yaml")),
    )
    .unwrap()
}

/// Matrices in Q8_0, everything else F32.
fn q8(w: &BoundWeight) -> GgmlType {
    if matches!(w.slot.as_str(), "w" | "bank" | "table") {
        GgmlType::Q8_0
    } else {
        GgmlType::F32
    }
}

fn build(arch: &str, fmt: &dyn Fn(&BoundWeight) -> GgmlType, seed: u64) -> Vec<u8> {
    let d = tiny_dims(arch).unwrap();
    let dims: Vec<(&str, MetaValue)> = d.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    tiny_gguf(&yaml(arch), &dims, fmt, seed).unwrap()
}

fn resolve(arch: &str, bytes: Vec<u8>) -> (GgufFile, Resolved) {
    let g = GgufFile::from_bytes(Path::new("t.gguf"), SharedBytes::from_vec(bytes)).unwrap();
    let ti = konyok_mdf::tensors::index(&g).unwrap();
    let doc = konyok_mdf::yaml::parse(&yaml(arch), &LIM).unwrap();
    let src = Sources::main(konyok_loader::WeightSource::metadata(&g).clone(), ti);
    let r = konyok_mdf::resolve::resolve(doc, &src, &[], &LIM).unwrap();
    (g, r)
}

fn shape(g: &GgufFile, name: &str) -> Vec<usize> {
    konyok_loader::WeightSource::tensor(g, name).unwrap().shape
}

#[test]
fn every_model_resolves_with_all_its_tensors() {
    for arch in ["toyllama", "qwen3", "qwen35", "qwen35moe"] {
        let (g, r) = resolve(arch, build(arch, &q8, 7));
        for w in &r.weights {
            let f = w.file.as_deref().unwrap();
            if w.optional {
                assert_eq!(f, w.declared, "{arch}: optional {} is written", w.declared);
            }
            assert!(g.tensor_infos().contains_key(f), "{arch}: {f}");
        }
        assert!(
            shape(&g, "output.weight").len() == 2,
            "{arch}: untied output"
        );
    }
}

#[test]
fn shapes_follow_the_bricks() {
    let (g, _) = resolve("qwen35moe", build("qwen35moe", &q8, 1));
    assert_eq!(shape(&g, "blk.3.attn_q.weight"), [2 * 4 * 32, 128]);
    assert_eq!(shape(&g, "blk.0.attn_qkv.weight"), [2 * 16 * 2 + 64, 128]);
    assert_eq!(shape(&g, "blk.0.ssm_conv1d.weight"), [128, 4]);
    assert_eq!(shape(&g, "blk.0.ssm_norm.weight"), [16]);
    assert_eq!(shape(&g, "blk.1.ffn_gate_exps.weight"), [4, 64, 128]);
    assert_eq!(shape(&g, "blk.1.ffn_down_exps.weight"), [4, 128, 64]);
    assert_eq!(shape(&g, "blk.1.ffn_gate_inp_shexp.weight"), [1, 128]);
    assert_eq!(shape(&g, "blk.1.ffn_down_shexp.weight"), [128, 64]);
    let (g, _) = resolve("toyllama", build("toyllama", &q8, 1));
    assert_eq!(shape(&g, "blk.0.attn_k.weight"), [32, 64]);
    assert_eq!(shape(&g, "token_embd.weight"), [64, 64]);
}

#[test]
fn qwen35_carries_prism_and_q2_0() {
    let q2 = |w: &BoundWeight| if w.slot == "w" { GgmlType::Q2_0 } else { q8(w) };
    let (g, _) = resolve("qwen35", build("qwen35", &q2, 3));
    assert_eq!(
        konyok_loader::WeightSource::tensor(&g, "blk.0.ffn_up.weight")
            .unwrap()
            .ggml_type,
        Some(GgmlType::Q2_0)
    );
    let m = konyok_loader::WeightSource::metadata(&g);
    assert_eq!(m.u64("prism.hadamard.block_size").unwrap(), 64);
    assert!(m.get("prism.hadamard.sign_values").is_some());
}

#[test]
fn seeded_and_deterministic() {
    let a = build("qwen3", &q8, 5);
    assert_eq!(a, build("qwen3", &q8, 5));
    assert_ne!(a, build("qwen3", &q8, 6));
}

#[test]
fn bad_inputs_are_refused() {
    let d = tiny_dims("qwen3").unwrap();
    let all: Vec<(&str, MetaValue)> = d.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let y = yaml("qwen3");
    fails_with(
        tiny_gguf(&y, &all[1..], &q8, 1),
        ErrorKind::Format,
        "general.architecture",
    );
    fails(tiny_gguf(&y, &all, &|_| GgmlType::Q2_0, 1));
    fails(tiny_gguf("mdf: 1", &all, &q8, 1));
    assert!(tiny_dims("zz_unknown").is_err());
}

const DATA_IDS: [&str; 3] = ["deepseek41", "qwen4exp", "hy_v4"];

fn dims_file(id: &str) -> konyok_mdf::Node {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../models/tiny/{id}.dims.yaml"));
    konyok_mdf::yaml::parse(&std::fs::read_to_string(p).unwrap(), &LIM).unwrap()
}

#[test]
fn dims_of_the_three_ids_are_their_data_files() {
    for id in DATA_IDS {
        let d = tiny_dims(id).unwrap();
        let konyok_mdf::Node::Map(file) = dims_file(id) else {
            panic!("{id}: dims file is not a map")
        };
        let keys: Vec<&str> = d.iter().map(|(k, _)| k.as_str()).collect();
        let want: Vec<&str> = file.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, want, "{id}");
        assert_eq!(keys[0], "general.architecture");
        assert_eq!(d[0].1, MetaValue::Str(id.into()), "{id}");
        let get = |k: &str| &d.iter().find(|(n, _)| n == k).unwrap().1;
        assert_eq!(
            get(&format!("{id}.block_count")),
            &MetaValue::UInt(if id == "deepseek41" { 8 } else { 4 })
        );
        assert!(
            matches!(get(&format!("{id}.rope.freq_base")), MetaValue::Float(_)),
            "{id}"
        );
    }
    assert!(tiny_dims("zz_unknown").is_err());
}

#[test]
fn three_models_resolve_with_all_their_tensors() {
    for id in DATA_IDS {
        let (g, r) = resolve(id, build(id, &q8, 7));
        for w in &r.weights {
            let Some(f) = w.file.as_deref() else { continue };
            if w.optional {
                assert_eq!(f, w.declared, "{id}: optional {} is written", w.declared);
            }
            assert!(g.tensor_infos().contains_key(f), "{id}: {f}");
        }
        assert_eq!(shape(&g, "output.weight").len(), 2, "{id}");
        assert_eq!(shape(&g, "token_embd.weight"), [64, 256], "{id}");
    }
}

fn has(g: &GgufFile, name: &str) -> bool {
    g.tensor_infos().contains_key(name)
}

#[test]
fn deepseek41_shapes() {
    let (g, r) = resolve("deepseek41", build("deepseek41", &q8, 1));
    assert_eq!(r.kinds.len(), 8);
    assert_eq!(shape(&g, "blk.0.hc_attn_fn.weight"), [24, 1024]);
    assert_eq!(shape(&g, "blk.0.hc_ffn_base.weight"), [24]);
    assert_eq!(shape(&g, "blk.0.hc_ffn_scale.weight"), [3]);
    assert_eq!(shape(&g, "blk.0.attn_q_a.weight"), [64, 256]);
    assert_eq!(shape(&g, "blk.0.attn_kv.weight"), [512, 256]);
    assert_eq!(shape(&g, "blk.0.attn_kv_a_norm.weight"), [512]);
    assert_eq!(shape(&g, "blk.0.attn_q_b.weight"), [2 * 512, 64]);
    assert_eq!(shape(&g, "blk.0.attn_sinks.weight"), [2]);
    assert_eq!(shape(&g, "blk.0.attn_output_a.weight"), [2 * 32, 512]);
    assert_eq!(shape(&g, "blk.0.attn_output_b.weight"), [256, 64]);
    assert_eq!(shape(&g, "blk.0.ffn_gate_exps.weight"), [8, 64, 256]);
    assert_eq!(shape(&g, "blk.0.ffn_down_exps.weight"), [8, 256, 64]);
    assert_eq!(shape(&g, "blk.0.ffn_gate_inp.weight"), [8, 256]);
    assert_eq!(shape(&g, "blk.0.exp_probs_b.bias"), [8]);
    assert_eq!(shape(&g, "blk.0.exp_probs_b_vl.bias"), [8]);
    assert_eq!(shape(&g, "per_layer_token_embd.weight"), [420, 64]);
    assert_eq!(shape(&g, "blk.1.engram_kv.weight"), [5 * 256, 4 * 64]);
    assert_eq!(shape(&g, "blk.1.engram_gate.weight"), [4, 256]);
    assert!(!has(&g, "blk.0.engram_gate.weight"));
    assert_eq!(shape(&g, "blk.2.attn_compressor_kv.weight"), [512, 256]);
    assert_eq!(shape(&g, "blk.2.attn_compressor_gate.weight"), [512, 256]);
    assert_eq!(shape(&g, "blk.2.attn_compressor_norm.weight"), [512]);
    assert_eq!(shape(&g, "blk.2.indexer.attn_k.weight"), [64, 512]);
    assert_eq!(shape(&g, "blk.2.indexer.k_norm.weight"), [64]);
    assert_eq!(shape(&g, "blk.2.indexer.attn_q_b.weight"), [2 * 64, 64]);
    assert_eq!(shape(&g, "blk.2.indexer.proj.weight"), [2, 256]);
    assert!(has(&g, "blk.5.attn_compressor_kv.weight"));
    assert!(!has(&g, "blk.5.attn_compressor_gate.weight"));
    assert!(has(&g, "blk.4.indexer.attn_q_b.weight"));
    assert!(!has(&g, "blk.4.indexer.attn_k.weight"));
    assert!(!has(&g, "blk.7.indexer.attn_q_b.weight"));
    assert!(!has(&g, "blk.0.indexer.attn_q_b.weight"));
}

#[test]
fn qwen4exp_shapes() {
    let (g, r) = resolve("qwen4exp", build("qwen4exp", &q8, 1));
    assert_eq!(r.kinds, ["gdn", "gdn", "gdn", "attention"]);
    assert_eq!(shape(&g, "blk.0.hc_attn_norm.weight"), [1024]);
    assert_eq!(shape(&g, "blk.0.hc_attn_down.weight"), [16, 1024]);
    assert_eq!(shape(&g, "blk.0.hc_ffn_up.weight"), [1024, 16]);
    assert_eq!(shape(&g, "blk.0.hc_ffn_inject.weight"), [4, 1024]);
    assert_eq!(shape(&g, "output_hc_down.weight"), [16, 1024]);
    assert!(!has(&g, "output_hc_inject.weight"));
    assert_eq!(shape(&g, "blk.0.attn_qkv.weight"), [384, 256]);
    assert_eq!(shape(&g, "blk.0.attn_gate.weight"), [128, 256]);
    assert_eq!(shape(&g, "blk.0.ssm_beta.weight"), [1, 256]);
    assert_eq!(shape(&g, "blk.0.ssm_conv1d.weight"), [384, 4]);
    assert_eq!(shape(&g, "blk.0.ssm_a"), [1]);
    assert_eq!(shape(&g, "blk.0.ssm_norm.weight"), [128]);
    assert_eq!(shape(&g, "blk.0.ssm_out.weight"), [256, 128]);
    assert_eq!(shape(&g, "blk.3.attn_q.weight"), [2 * 2 * 32, 256]);
    assert_eq!(shape(&g, "blk.3.attn_k.weight"), [32, 256]);
    assert_eq!(shape(&g, "blk.3.indexer.k_proj.weight"), [128, 256]);
    assert_eq!(shape(&g, "blk.3.indexer.q_proj.weight"), [128, 256]);
    assert_eq!(shape(&g, "blk.3.indexer.q_norm.weight"), [128]);
    assert_eq!(shape(&g, "blk.3.indexer.k_norm.weight"), [128]);
    assert!(!has(&g, "blk.0.indexer.q_proj.weight"));
    assert_eq!(shape(&g, "per_layer_token_embd.weight"), [420, 32]);
    assert_eq!(shape(&g, "blk.1.ple_key.weight"), [1024, 4 * 32]);
    assert_eq!(shape(&g, "blk.1.ple_value.weight"), [256, 4 * 32]);
    assert_eq!(shape(&g, "blk.1.ple_norm_key.weight"), [1024]);
    assert_eq!(shape(&g, "blk.1.ple_conv1d.weight"), [1024, 4]);
    assert!(!has(&g, "blk.0.ple_key.weight"));
    assert_eq!(shape(&g, "blk.0.ffn_gate_inp_shexp.weight"), [1, 256]);
    assert_eq!(shape(&g, "blk.0.ffn_up_exps.weight"), [8, 64, 256]);
}

#[test]
fn hy_v4_shapes() {
    let (g, _) = resolve("hy_v4", build("hy_v4", &q8, 1));
    assert_eq!(shape(&g, "blk.0.hc_attn_fn.weight"), [8, 1024]);
    assert_eq!(shape(&g, "blk.0.hc_ffn_scale.weight"), [2]);
    assert_eq!(shape(&g, "output_hc_fn.weight"), [4, 1024]);
    assert_eq!(shape(&g, "output_hc_base.weight"), [4]);
    assert_eq!(shape(&g, "output_hc_scale.weight"), [1]);
    assert_eq!(shape(&g, "blk.0.attn_q_a.weight"), [64, 256]);
    assert_eq!(shape(&g, "blk.0.attn_kv_a_mqa.weight"), [528, 256]);
    assert_eq!(shape(&g, "blk.0.attn_kv_a_norm.weight"), [512]);
    assert_eq!(shape(&g, "blk.0.attn_q_b.weight"), [2 * 80, 64]);
    assert_eq!(shape(&g, "blk.0.attn_k_b.weight"), [2 * 512, 64]);
    assert_eq!(shape(&g, "blk.0.attn_v_b.weight"), [2 * 32, 512]);
    assert_eq!(shape(&g, "blk.0.attn_gate.weight"), [2 * 32, 256]);
    assert_eq!(shape(&g, "blk.0.attn_output.weight"), [256, 2 * 32]);
    assert_eq!(shape(&g, "blk.0.attn_sinks.weight"), [2]);
    assert_eq!(shape(&g, "blk.0.indexer.attn_k.weight"), [32, 256]);
    assert_eq!(shape(&g, "blk.0.indexer.k_norm.weight"), [32]);
    assert_eq!(shape(&g, "blk.0.indexer.k_norm.bias"), [32]);
    assert_eq!(shape(&g, "blk.0.indexer.attn_q_b.weight"), [2 * 32, 64]);
    assert_eq!(shape(&g, "blk.0.indexer.proj.weight"), [2, 256]);
    assert!(has(&g, "blk.2.indexer.attn_k.weight"));
    assert!(!has(&g, "blk.1.indexer.attn_k.weight"));
    assert!(!has(&g, "blk.3.indexer.proj.weight"));
    assert_eq!(shape(&g, "blk.0.ffn_gate.weight"), [128, 256]);
    assert!(!has(&g, "blk.1.ffn_gate.weight"));
    assert_eq!(shape(&g, "blk.1.ffn_gate_exps.weight"), [8, 64, 256]);
    assert_eq!(shape(&g, "blk.1.exp_probs_b.bias"), [8]);
    assert_eq!(shape(&g, "blk.1.ffn_down_shexp.weight"), [256, 64]);
}
