// SPDX-License-Identifier: Apache-2.0

//! LA-TAPS (ii): the canonical tap list (`Mdf::taps`) of each MDF whose plugin oracle the tap
//! tests compare against: exactly the names that plugin emits, in its first-emission order
//! (measured from `tiny_diff` / `tiny_diff_b` `*_taps` on main 810d2b01).

#![allow(clippy::unwrap_used)]

mod common;

fn taps(id: &str) -> Option<Vec<String>> {
    common::link();
    let yaml = konyok_mdf::MdfRegistry::require(id).unwrap().def().yaml;
    let n = konyok_mdf::yaml::parse(yaml, &konyok_mdf::Limits::DEFAULT).unwrap();
    konyok_mdf::schema::from_node(&n).unwrap().taps
}

fn want(names: &[&str]) -> Option<Vec<String>> {
    Some(names.iter().map(|s| (*s).to_string()).collect())
}

const QWEN35: &[&str] = &[
    "model.input_embed",
    "attn_norm",
    "linear_attn_qkv_mixed",
    "z",
    "beta",
    "alpha",
    "conv_output_silu",
    "final_output",
    "linear_attn_out",
    "attn_residual",
    "attn_post_norm",
    "ffn_up",
    "ffn_gate",
    "ffn_swiglu",
    "ffn_out",
    "l_out",
    "attn_pregate",
    "attn_gated",
    "attn_output",
    "result_norm",
    "result_output",
];

const QWEN35MOE: &[&str] = &[
    "model.input_embed",
    "attn_norm",
    "linear_attn_qkv_mixed",
    "z",
    "beta",
    "alpha",
    "conv_output_silu",
    "final_output",
    "linear_attn_out",
    "attn_residual",
    "attn_post_norm",
    "ffn_moe_logits",
    "shared_expert_gate",
    "ffn_up",
    "ffn_gate",
    "ffn_swiglu",
    "ffn_shexp",
    "ffn_moe_weights_norm",
    "ffn_moe_down",
    "ffn_out",
    "l_out",
    "attn_pregate",
    "attn_gated",
    "attn_output",
    "result_norm",
    "result_output",
];

#[test]
fn qwen35_declares_its_taps() {
    assert_eq!(taps("qwen35"), want(QWEN35));
}

#[test]
fn qwen35moe_declares_its_taps() {
    assert_eq!(taps("qwen35moe"), want(QWEN35MOE));
}

#[test]
fn dory_declares_its_taps() {
    assert_eq!(taps("dory"), want(&["l_out"]));
}

#[test]
fn gemma4_declares_its_taps() {
    assert_eq!(
        taps("gemma4"),
        want(&["attn_out", "ffn_mlp", "ffn_moe", "l_out"])
    );
}

/// The other MDFs keep no list (no filter) until their own row.
#[test]
fn the_others_declare_none() {
    for id in ["qwen3", "toyllama"] {
        assert_eq!(taps(id), None, "{id}");
    }
}
