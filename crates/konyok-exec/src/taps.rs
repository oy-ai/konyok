// SPDX-License-Identifier: Apache-2.0

//! CONTRACT D6 (O). Taps keep today's names (llama.cpp callback names, ARCHITECTURE.md §7.6):
//! a node whose id is in [`TAPS`] taps its first output under that name, with `layer = node.layer`
//! (an `A3` value as `[T, H·D]`, a `sel` as its weights `[T, K]`). Sites need no table: an MDF
//! node id is today's site name (`layers.{i}.wq`, `output`; `WeightRef::site`).

/// Node id → tap name.
pub const TAPS: &[(&str, &str)] = &[
    ("tok_embd", "model.input_embed"),
    ("attn_norm", "attn_norm"),
    ("wqkv", "linear_attn_qkv_mixed"),
    ("wqkv_gate", "z"),
    ("beta", "beta"),
    ("alpha", "alpha"),
    ("conv1d", "conv_output_silu"),
    ("final_output", "final_output"),
    ("ssm_out", "linear_attn_out"),
    ("attn_pregate", "attn_pregate"),
    ("kqv_out", "kqv_out"),
    ("attn_gated", "attn_gated"),
    ("wo", "attn_output"),
    ("add_attn", "attn_residual"),
    ("post_attn_norm", "attn_post_norm"),
    ("ffn_up", "ffn_up"),
    ("ffn_gate", "ffn_gate"),
    ("ffn_swiglu", "ffn_swiglu"),
    ("ffn_down", "ffn_out"),
    ("ffn_gate_inp", "ffn_moe_logits"),
    ("ffn_gate_inp_shexp", "shared_expert_gate"),
    ("ffn_up_shexp", "ffn_up"),
    ("ffn_gate_shexp", "ffn_gate"),
    ("glu_shexp", "ffn_swiglu"),
    ("ffn_down_shexp", "ffn_shexp"),
    ("route", "ffn_moe_weights_norm"),
    ("ffn_down_exps", "ffn_moe_down"),
    ("add_shexp", "ffn_out"),
    ("no_shexp", "ffn_out"),
    ("add_ffn", "l_out"),
    ("l_out", "l_out"),
    ("output_norm", "result_norm"),
    ("output", "result_output"),
];

/// The tap name of node id `id`.
pub fn tap_name(id: &str) -> Option<&'static str> {
    TAPS.iter().find(|(n, _)| *n == id).map(|(_, t)| *t)
}
