// SPDX-License-Identifier: Apache-2.0

//! The tiny synthetic gemma4 checkpoint (a GGUF in memory), shaped like gemma-4-26B-A4B: one SWA
//! and one full layer (no `attn_v`, proportional `rope_freqs`), a dense GeGLU MLP next to a merged
//! `gate_up` top-k MoE in every layer, per-layer output scales, final logit soft-capping and a
//! `gemma4` SPM-style vocabulary (specials, `<0xXX>` byte tokens, letters, three merges). Random F32
//! weights; used by the conformance suites through `conformance::tiny_checkpoint` (moved from the deleted gemma4 plugin).

use super::{Rng, f32_bytes};
use konyok_core::{GgmlType, Result};
use konyok_loader::gguf::{GgufType, GgufValue, GgufWriter};
use std::path::{Path, PathBuf};

const E: usize = 64;
const FF: usize = 96;
const NH: usize = 4;
const N_EXP: usize = 4;
const FE: usize = 32;
/// Layer 0 slides (head 16, 2 KV heads), layer 1 is full (head 32, 1 KV head).
const LAYERS: [(bool, usize, usize); 2] = [(true, 16, 2), (false, 32, 1)];

/// `(tokens, token types)`: `<pad> <eos> <bos> <unk> <mask>`, 256 byte tokens, `▁`, `a`..`z`, merges.
fn vocab() -> (Vec<String>, Vec<i32>, Vec<String>) {
    let mut t: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]
        .map(String::from)
        .into();
    let mut ty = vec![3, 3, 3, 2, 3];
    t.extend((0..=255u8).map(|b| format!("<0x{b:02X}>")));
    ty.extend([6; 256]);
    t.extend(std::iter::once("▁".to_string()).chain(('a'..='z').map(String::from)));
    ty.extend([1; 27]);
    let merges = ["▁ t", "h e", "▁t he"].map(String::from).to_vec();
    t.extend(["▁t", "he", "▁the"].map(String::from));
    ty.extend([1; 3]);
    (t, ty, merges)
}

/// The GGUF image.
pub fn gguf(seed: u64) -> Result<Vec<u8>> {
    let (toks, types, merges) = vocab();
    let n_vocab = toks.len();
    let u = |x: usize| GgufValue::U32(x as u32);
    let f = GgufValue::F32;
    let mut w = GgufWriter::new();
    w.kv("general.architecture", GgufValue::Str("gemma4".into()))
        .kv("general.name", GgufValue::Str("tiny-gemma4".into()))
        .kv("gemma4.block_count", u(LAYERS.len()))
        .kv("gemma4.context_length", u(2048))
        .kv("gemma4.embedding_length", u(E))
        .kv("gemma4.feed_forward_length", u(FF))
        .kv("gemma4.attention.head_count", u(NH))
        .kv(
            "gemma4.attention.head_count_kv",
            GgufValue::Array(GgufType::U32, LAYERS.iter().map(|l| u(l.2)).collect()),
        )
        .kv("gemma4.rope.freq_base", f(1e6))
        .kv("gemma4.rope.freq_base_swa", f(1e4))
        .kv("gemma4.attention.layer_norm_rms_epsilon", f(1e-6))
        .kv("gemma4.expert_count", u(N_EXP))
        .kv("gemma4.expert_used_count", u(2))
        .kv("gemma4.expert_feed_forward_length", u(FE))
        .kv("gemma4.attention.key_length", u(32))
        .kv("gemma4.attention.value_length", u(32))
        .kv("gemma4.attention.key_length_swa", u(16))
        .kv("gemma4.attention.value_length_swa", u(16))
        .kv("gemma4.rope.dimension_count", u(32))
        .kv("gemma4.rope.dimension_count_swa", u(16))
        .kv("gemma4.attention.sliding_window", u(8))
        .kv("gemma4.final_logit_softcapping", f(30.0))
        .kv("gemma4.attention.shared_kv_layers", u(0))
        .kv("gemma4.embedding_length_per_layer_input", u(0))
        .kv(
            "gemma4.attention.sliding_window_pattern",
            GgufValue::Array(
                GgufType::Bool,
                LAYERS.iter().map(|l| GgufValue::Bool(l.0)).collect(),
            ),
        )
        .kv("tokenizer.ggml.model", GgufValue::Str("gemma4".into()))
        .kv("tokenizer.ggml.tokens", GgufValue::strs(&toks))
        .kv(
            "tokenizer.ggml.token_type",
            GgufValue::Array(
                GgufType::I32,
                types.iter().map(|&t| GgufValue::I32(t)).collect(),
            ),
        )
        .kv("tokenizer.ggml.merges", GgufValue::strs(&merges))
        .kv("tokenizer.ggml.bos_token_id", GgufValue::U32(2))
        .kv("tokenizer.ggml.eos_token_id", GgufValue::U32(1))
        .kv("tokenizer.ggml.unknown_token_id", GgufValue::U32(3))
        .kv("tokenizer.ggml.padding_token_id", GgufValue::U32(0))
        .kv("tokenizer.ggml.mask_token_id", GgufValue::U32(4))
        .kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
    let mut rng = Rng::new(seed);
    let mut mat = |w: &mut GgufWriter, name: &str, shape: &[usize], gain: f32| {
        let cols = shape[shape.len() - 1];
        let n = shape.iter().product();
        let data = f32_bytes(&rng.vec(n, gain / (cols as f32).sqrt()));
        w.tensor(name, shape, GgmlType::F32, data);
    };
    let fill = |w: &mut GgufWriter, name: &str, n: usize, v: f32| {
        w.tensor(name, &[n], GgmlType::F32, f32_bytes(&vec![v; n]));
    };
    let ones = |w: &mut GgufWriter, name: &str, n: usize| fill(w, name, n, 1.0);
    mat(&mut w, "token_embd.weight", &[n_vocab, E], 1.0);
    fill(&mut w, "output_norm.weight", E, 0.05);
    ones(&mut w, "rope_freqs.weight", 16);
    for (i, &(swa, hd, nkv)) in LAYERS.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        mat(&mut w, &p("attn_q.weight"), &[NH * hd, E], 1.0);
        mat(&mut w, &p("attn_k.weight"), &[nkv * hd, E], 1.0);
        if swa {
            mat(&mut w, &p("attn_v.weight"), &[nkv * hd, E], 1.0);
        }
        mat(&mut w, &p("attn_output.weight"), &[E, NH * hd], 1.0);
        mat(&mut w, &p("ffn_gate.weight"), &[FF, E], 1.0);
        mat(&mut w, &p("ffn_up.weight"), &[FF, E], 1.0);
        mat(&mut w, &p("ffn_down.weight"), &[E, FF], 1.0);
        mat(&mut w, &p("ffn_gate_inp.weight"), &[N_EXP, E], 1.0);
        mat(
            &mut w,
            &p("ffn_gate_up_exps.weight"),
            &[N_EXP, 2 * FE, E],
            1.0,
        );
        mat(&mut w, &p("ffn_down_exps.weight"), &[N_EXP, E, FE], 1.0);
        ones(&mut w, &p("ffn_gate_inp.scale"), E);
        ones(&mut w, &p("ffn_down_exps.scale"), N_EXP);
        ones(&mut w, &p("layer_output_scale.weight"), 1);
        for (n, len) in [
            ("attn_norm", E),
            ("attn_q_norm", hd),
            ("attn_k_norm", hd),
            ("post_attention_norm", E),
            ("ffn_norm", E),
            ("post_ffw_norm", E),
            ("post_ffw_norm_1", E),
            ("post_ffw_norm_2", E),
            ("pre_ffw_norm_2", E),
        ] {
            ones(&mut w, &p(&format!("{n}.weight")), len);
        }
    }
    w.to_bytes()
}

/// Write `dir/tiny-gemma4.gguf` and return its path.
pub fn write(dir: &Path, seed: u64) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)
        .map_err(|e| konyok_core::Error::io(dir.display().to_string(), e))?;
    let p = dir.join("tiny-gemma4.gguf");
    std::fs::write(&p, gguf(seed)?)
        .map_err(|e| konyok_core::Error::io(p.display().to_string(), e))?;
    Ok(p)
}
