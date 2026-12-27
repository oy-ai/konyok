// SPDX-License-Identifier: Apache-2.0

//! D4b (konyok-m2b DB3): tiny checkpoints of the semantic gemma4 and dory files: their dims, the
//! shape rules of the new attrs, `tiny.omit`, bool metadata arrays and k-quant blocks with sane
//! scales. Accept: `cargo test -p konyok-mdf --test tiny_b && cargo test -p konyok-mdf --test tiny`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{GgmlType, SharedBytes};
use konyok_loader::gguf::GgufFile;
use konyok_loader::{MetaValue, WeightSource};
use konyok_mdf::resolved::{BoundWeight, Resolved, Sources};
use konyok_mdf::tiny::{tiny_dims, tiny_gguf};
use std::path::Path;

const Q5_K: GgmlType = GgmlType(13);
const Q6_K: GgmlType = GgmlType(14);

fn yaml(arch: &str) -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../models/{arch}.mdf.yaml")),
    )
    .unwrap()
}

fn build(arch: &str, fmt: &dyn Fn(&BoundWeight) -> GgmlType, seed: u64) -> (GgufFile, Resolved) {
    build_with(arch, &[], fmt, seed)
}

/// [`build`] with some dims replaced.
fn build_with(
    arch: &str,
    set: &[(&str, MetaValue)],
    fmt: &dyn Fn(&BoundWeight) -> GgmlType,
    seed: u64,
) -> (GgufFile, Resolved) {
    let _ = konyok_format_kquant::__konyok_plugin_anchor();
    let mut d = tiny_dims(arch).unwrap();
    for (k, v) in set {
        d.iter_mut().find(|(n, _)| n == k).unwrap().1 = v.clone();
    }
    let dims: Vec<(&str, MetaValue)> = d.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes = tiny_gguf(&yaml(arch), &dims, fmt, seed).unwrap();
    let g = GgufFile::from_bytes(Path::new("t.gguf"), SharedBytes::from_vec(bytes)).unwrap();
    let src = Sources::main(
        g.metadata().clone(),
        konyok_mdf::tensors::index(&g).unwrap(),
    );
    let doc = konyok_mdf::yaml::parse(&yaml(arch), &LIM).unwrap();
    let r = konyok_mdf::resolve::resolve(doc, &src, &[], &LIM).unwrap();
    (g, r)
}

fn f32s(_: &BoundWeight) -> GgmlType {
    GgmlType::F32
}

fn shape(g: &GgufFile, name: &str) -> Vec<usize> {
    g.tensor(name).unwrap().shape
}

fn dim(g: &GgufFile, key: &str) -> MetaValue {
    g.metadata().get(key).unwrap().clone()
}

#[test]
fn gemma4_dims() {
    let (g, r) = build("gemma4", &f32s, 7);
    let (b, u) = (MetaValue::Bool, MetaValue::UInt);
    assert_eq!(
        dim(&g, "gemma4.attention.sliding_window_pattern"),
        MetaValue::Array(vec![b(true), b(false)])
    );
    assert_eq!(
        dim(&g, "gemma4.attention.head_count_kv"),
        MetaValue::Array(vec![u(2), u(1)])
    );
    assert_eq!(r.kinds, ["swa", "full"]);
    assert_eq!(shape(&g, "blk.0.attn_q.weight"), [4 * 16, 64]);
    assert_eq!(shape(&g, "blk.0.attn_k.weight"), [2 * 16, 64]);
    assert_eq!(shape(&g, "blk.0.attn_v.weight"), [2 * 16, 64]);
    assert_eq!(shape(&g, "blk.1.attn_q.weight"), [4 * 32, 64]);
    assert_eq!(shape(&g, "blk.1.attn_k.weight"), [32, 64]);
    assert_eq!(shape(&g, "blk.1.attn_k_norm.weight"), [32]);
    assert!(!g.tensor_infos().contains_key("blk.1.attn_v.weight"));
    assert!(
        !r.weights
            .iter()
            .any(|w| w.declared == "blk.1.attn_v.weight")
    );
    assert_eq!(shape(&g, "rope_freqs.weight"), [16]);
    assert_eq!(shape(&g, "blk.0.ffn_gate_up_exps.weight"), [4, 2 * 64, 64]);
    assert_eq!(shape(&g, "blk.1.ffn_down_exps.weight"), [4, 64, 64]);
    assert_eq!(shape(&g, "blk.1.ffn_gate_inp.weight"), [4, 64]);
    assert_eq!(shape(&g, "blk.0.layer_output_scale.weight"), [1]);
    assert_eq!(shape(&g, "blk.0.ffn_down_exps.scale"), [4]);
    assert_eq!(shape(&g, "blk.0.ffn_gate.weight"), [128, 64]);
    let m = g.metadata();
    assert_eq!(
        dim(&g, "gemma4.final_logit_softcapping"),
        MetaValue::Float(30.0)
    );
    assert_eq!(m.u64("gemma4.attention.sliding_window").unwrap(), 8);
    assert_eq!(m.u64("gemma4.expert_used_count").unwrap(), 2);
}

#[test]
fn dory_dims() {
    let (g, r) = build("dory", &f32s, 7);
    let m = g.metadata();
    assert_eq!(m.str("dory.layer_pattern").unwrap(), "S-*-S-*-");
    assert_eq!(
        dim(&g, "dory.rope.profile"),
        MetaValue::Array([2, 1, 1, 1, 2, 1, 1, 1].map(MetaValue::UInt).to_vec())
    );
    let n = |k: &str| m.u64(&format!("dory.{k}")).unwrap();
    assert_eq!((n("input_layer_count"), n("recurrent_layer_count")), (2, 4));
    assert_eq!((n("output_layer_count"), n("num_loops")), (2, 2));
    assert_eq!(dim(&g, "dory.init_std"), MetaValue::Float(1.0));
    assert_eq!(r.kinds.len(), 8);
    assert_eq!(r.states.len(), 6);
    assert_eq!(shape(&g, "blk.0.attn_q.weight"), [64, 64]);
    assert_eq!(shape(&g, "blk.0.attn_k.weight"), [32, 64]);
    assert_eq!(shape(&g, "blk.0.attn_gate.weight"), [64, 64]);
    assert_eq!(shape(&g, "blk.0.attn_qk_scale.weight"), [64]);
    assert_eq!(shape(&g, "blk.0.attn_gate_scale.weight"), [64]);
    assert_eq!(shape(&g, "blk.1.ffn_gate_scale.weight"), [128]);
    assert_eq!(shape(&g, "blk.1.residual_alpha.weight"), [64]);
    assert_eq!(shape(&g, "output_scale.weight"), [64]);
    assert!(!g.tensor_infos().contains_key("blk.8.attn_q.weight"));
}

#[test]
fn kquant_blocks_have_sane_scales() {
    let kq = |w: &BoundWeight| match w.site.rsplit('.').next().unwrap() {
        "ffn_down" => Q6_K,
        "ffn_gate" | "ffn_up" => Q5_K,
        _ => GgmlType::F32,
    };
    let wide = [
        ("dory.embedding_length", MetaValue::UInt(256)),
        ("dory.feed_forward_length", MetaValue::UInt(256)),
    ];
    let (g, _) = build_with("dory", &wide, &kq, 5);
    for (name, ty, bb, at) in [
        ("blk.1.ffn_gate.weight", Q5_K, 176, &[0, 2][..]),
        ("blk.1.ffn_down.weight", Q6_K, 210, &[208][..]),
    ] {
        let t = g.tensor(name).unwrap();
        assert_eq!(t.ggml_type, Some(ty), "{name}");
        for blk in t.bytes.as_ref().chunks_exact(bb) {
            for &o in at {
                let d = half::f16::from_le_bytes([blk[o], blk[o + 1]]).to_f32();
                assert!(d.is_finite() && d > 0.0 && d < 1.0, "{name}: scale {d}");
            }
        }
    }
}

#[test]
fn seeded_and_deterministic() {
    for arch in ["gemma4", "dory"] {
        let d = tiny_dims(arch).unwrap();
        let dims: Vec<(&str, MetaValue)> = d.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let a = tiny_gguf(&yaml(arch), &dims, &f32s, 5).unwrap();
        assert_eq!(a, tiny_gguf(&yaml(arch), &dims, &f32s, 5).unwrap());
        assert_ne!(a, tiny_gguf(&yaml(arch), &dims, &f32s, 6).unwrap());
    }
}
