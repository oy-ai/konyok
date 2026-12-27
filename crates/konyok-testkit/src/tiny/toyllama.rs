// SPDX-License-Identifier: Apache-2.0

//! The tiny synthetic toyllama checkpoint (a GGUF in memory): random F32 weights, the konyok-testkit
//! tiny BPE vocab (qwen35 pre-tokenizer) and chat template, so the model tokenizes, renders chats
//! and is served like any other. Used by the conformance suites through
//! `conformance::tiny_checkpoint` (moved from the deleted toyllama plugin).

use super::{Rng, f32_bytes, qwen35};
use konyok_core::{GgmlType, Result};
use konyok_loader::gguf::{GgufType, GgufValue, GgufWriter};
use std::path::{Path, PathBuf};

/// Shape of the tiny model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
}

impl Default for Dims {
    fn default() -> Self {
        Dims {
            n_layer: 2,
            n_embd: 64,
            n_ff: 96,
            n_head: 4,
            n_head_kv: 2,
        }
    }
}

/// The GGUF image. `tied` = no `output.weight` (the output falls back to `token_embd.weight`).
pub fn gguf(d: &Dims, seed: u64, tied: bool) -> Result<Vec<u8>> {
    let (toks, types) = qwen35::vocab();
    let n_vocab = toks.len();
    let id = |s: &str| qwen35::token_id(s).unwrap_or(0);
    let u32v = |x: usize| GgufValue::U32(x as u32);
    let mut w = GgufWriter::new();
    w.kv("general.architecture", GgufValue::Str("toyllama".into()))
        .kv("general.name", GgufValue::Str("tiny-toyllama".into()))
        .kv("toyllama.block_count", u32v(d.n_layer))
        .kv("toyllama.context_length", u32v(2048))
        .kv("toyllama.embedding_length", u32v(d.n_embd))
        .kv("toyllama.feed_forward_length", u32v(d.n_ff))
        .kv("toyllama.attention.head_count", u32v(d.n_head))
        .kv("toyllama.attention.head_count_kv", u32v(d.n_head_kv))
        .kv(
            "toyllama.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-5),
        )
        .kv("toyllama.rope.freq_base", GgufValue::F32(10000.0));
    let merges: Vec<String> = qwen35::MERGES
        .iter()
        .map(|(a, b)| format!("{a} {b}"))
        .collect();
    w.kv("tokenizer.ggml.model", GgufValue::Str("gpt2".into()))
        .kv("tokenizer.ggml.pre", GgufValue::Str("qwen35".into()))
        .kv("tokenizer.ggml.tokens", GgufValue::strs(&toks))
        .kv(
            "tokenizer.ggml.token_type",
            GgufValue::Array(
                GgufType::I32,
                types.iter().map(|&t| GgufValue::I32(t)).collect(),
            ),
        )
        .kv("tokenizer.ggml.merges", GgufValue::strs(&merges))
        .kv(
            "tokenizer.ggml.eos_token_id",
            GgufValue::U32(id("<|im_end|>")),
        )
        .kv(
            "tokenizer.ggml.padding_token_id",
            GgufValue::U32(id("<|endoftext|>")),
        )
        .kv(
            "tokenizer.ggml.bos_token_id",
            GgufValue::U32(id("<|endoftext|>")),
        )
        .kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(false))
        .kv(
            "tokenizer.chat_template",
            GgufValue::Str(qwen35::CHAT_TEMPLATE.into()),
        );
    let mut rng = Rng::new(seed);
    let e = d.n_embd;
    let hd = e / d.n_head;
    let kv = d.n_head_kv * hd;
    let mut mat = |w: &mut GgufWriter, name: &str, rows: usize, cols: usize| {
        let scale = 1.0 / (cols as f32).sqrt();
        w.tensor(
            name,
            &[rows, cols],
            GgmlType::F32,
            f32_bytes(&rng.vec(rows * cols, scale)),
        );
    };
    mat(&mut w, "token_embd.weight", n_vocab, e);
    if !tied {
        mat(&mut w, "output.weight", n_vocab, e);
    }
    for i in 0..d.n_layer {
        let p = |s: &str| format!("blk.{i}.{s}");
        mat(&mut w, &p("attn_q.weight"), e, e);
        mat(&mut w, &p("attn_k.weight"), kv, e);
        mat(&mut w, &p("attn_v.weight"), kv, e);
        mat(&mut w, &p("attn_output.weight"), e, e);
        mat(&mut w, &p("ffn_gate.weight"), d.n_ff, e);
        mat(&mut w, &p("ffn_up.weight"), d.n_ff, e);
        mat(&mut w, &p("ffn_down.weight"), e, d.n_ff);
    }
    let ones = f32_bytes(&vec![1.0; e]);
    w.tensor("output_norm.weight", &[e], GgmlType::F32, ones.clone());
    for i in 0..d.n_layer {
        w.tensor(
            &format!("blk.{i}.attn_norm.weight"),
            &[e],
            GgmlType::F32,
            ones.clone(),
        );
        w.tensor(
            &format!("blk.{i}.ffn_norm.weight"),
            &[e],
            GgmlType::F32,
            ones.clone(),
        );
    }
    w.to_bytes()
}

/// Write `dir/tiny-toyllama.gguf` and return its path.
pub fn write(dir: &Path, d: &Dims, seed: u64) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)
        .map_err(|e| konyok_core::Error::io(dir.display().to_string(), e))?;
    let p = dir.join("tiny-toyllama.gguf");
    std::fs::write(&p, gguf(d, seed, false)?)
        .map_err(|e| konyok_core::Error::io(p.display().to_string(), e))?;
    Ok(p)
}
