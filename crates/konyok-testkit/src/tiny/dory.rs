// SPDX-License-Identifier: Apache-2.0

//! The tiny synthetic Dory checkpoint (a GGUF in memory) with the konyok-testkit tiny BPE vocab
//! (qwen35 pre-tokenizer) and chat template: random weights in the shapes and metadata keys of the
//! released model, scales drawn around the values the trained model's effective scales have
//! (`alpha ≈ alpha_init`, `s_qk² ≈ head_dim`, `s_uv ≈ 1`), so every nGPT normalisation and the loop
//! re-injection are exercised. Used by the conformance suites (`conformance::tiny_checkpoint`);
//! moved here from the deleted dory plugin.
//!
//! [`Weights::F32`] writes every tensor as F32 (runs under every numerics profile);
//! [`Weights::KQuant`] writes the attention and MLP matrices as Q5_K / Q6_K blocks and the scale
//! vectors, embedding and output as BF16 — the released file's type mix — which needs
//! `n_embd` and `n_ff` multiples of 256 and runs under `F32` / `TorchF32` only.

use super::{Rng, f32_bytes, qwen35};
use konyok_core::{GgmlType, Result};
use konyok_loader::gguf::{GgufType, GgufValue, GgufWriter};
use std::path::{Path, PathBuf};

/// Shape of the tiny model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dims {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_input: usize,
    pub n_recurrent: usize,
    pub n_output: usize,
    pub n_loops: usize,
    pub sliding_window: usize,
    /// One char per physical layer: `S` sliding window, `*` full attention, `-` MLP (attention on
    /// even layers, MLP on odd).
    pub pattern: String,
}

impl Default for Dims {
    fn default() -> Self {
        Dims {
            n_embd: 64,
            n_ff: 96,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 16,
            n_input: 2,
            n_recurrent: 4,
            n_output: 2,
            n_loops: 2,
            sliding_window: 4,
            pattern: "S-*-S-*-".into(),
        }
    }
}

impl Dims {
    /// Dimensions where every matrix row is a whole number of k-quant super-blocks.
    pub fn kquant() -> Dims {
        Dims {
            n_embd: 256,
            n_ff: 512,
            n_head: 2,
            n_head_kv: 1,
            head_dim: 128,
            ..Dims::default()
        }
    }

    pub fn n_layer(&self) -> usize {
        self.n_input + self.n_recurrent + self.n_output
    }
}

/// Stored tensor types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weights {
    F32,
    KQuant,
}

const INIT_STD: f32 = 0.0177;
const ALPHA_INIT: f32 = 0.05;
const GATE_INIT: f32 = 2.0;

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
        .collect()
}

/// ggml Q5_K / Q6_K (konyok-format-kquant's `Q5_K_GGML_TYPE` / `Q6_K_GGML_TYPE`; not a dependency here).
const Q5_K: GgmlType = GgmlType(13);
const Q6_K: GgmlType = GgmlType(14);

/// Random k-quant blocks with sane f16 scales (any code bytes are valid).
fn kquant_bytes(rng: &mut Rng, ty: GgmlType, n: usize, scale: f32) -> Vec<u8> {
    let (bb, d_at, dmin_at) = if ty == Q6_K {
        (210usize, 208usize, None)
    } else {
        (176, 0, Some(2usize))
    };
    let mut out: Vec<u8> = (0..n / 256 * bb).map(|_| rng.next_u64() as u8).collect();
    for blk in out.chunks_exact_mut(bb) {
        let d = if dmin_at.is_some() {
            scale / (63.0 * 31.0) * 2.0
        } else {
            scale / (128.0 * 32.0)
        };
        blk[d_at..d_at + 2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        if let Some(at) = dmin_at {
            blk[at..at + 2].copy_from_slice(&half::f16::from_f32(scale / 63.0).to_le_bytes());
        }
    }
    out
}

/// The GGUF image.
pub fn gguf(d: &Dims, seed: u64, weights: Weights) -> Result<Vec<u8>> {
    let (toks, types) = qwen35::vocab();
    let n_vocab = toks.len();
    let id = |s: &str| qwen35::token_id(s).unwrap_or(0);
    let u32v = |x: usize| GgufValue::U32(x as u32);
    let n_layer = d.n_layer();
    let profile: Vec<GgufValue> = d
        .pattern
        .chars()
        .map(|c| GgufValue::I32(if c == 'S' { 2 } else { 1 }))
        .collect();
    let mut w = GgufWriter::new();
    w.kv("general.architecture", GgufValue::Str("dory".into()))
        .kv("general.name", GgufValue::Str("tiny-dory".into()))
        .kv("dory.block_count", u32v(n_layer))
        .kv("dory.context_length", u32v(4096))
        .kv("dory.embedding_length", u32v(d.n_embd))
        .kv("dory.feed_forward_length", u32v(d.n_ff))
        .kv("dory.attention.head_count", u32v(d.n_head))
        .kv("dory.attention.head_count_kv", u32v(d.n_head_kv))
        .kv("dory.rope.freq_base", GgufValue::F32(1.0e7))
        .kv("dory.attention.key_length", u32v(d.head_dim))
        .kv("dory.attention.value_length", u32v(d.head_dim))
        .kv("dory.rope.dimension_count", u32v(d.head_dim))
        .kv("dory.attention.sliding_window", u32v(d.sliding_window))
        .kv("dory.input_layer_count", u32v(d.n_input))
        .kv("dory.recurrent_layer_count", u32v(d.n_recurrent))
        .kv("dory.output_layer_count", u32v(d.n_output))
        .kv("dory.num_loops", u32v(d.n_loops))
        .kv("dory.layer_pattern", GgufValue::Str(d.pattern.clone()))
        .kv(
            "dory.recurrent_kv_cache_mode",
            GgufValue::Str("per_loop".into()),
        )
        .kv(
            "dory.rope.profile",
            GgufValue::Array(GgufType::I32, profile),
        )
        .kv("dory.rope.freq_base_2", GgufValue::F32(10000.0))
        .kv("dory.init_std", GgufValue::F32(INIT_STD))
        .kv("dory.alpha_init", GgufValue::F32(ALPHA_INIT))
        .kv("dory.gate_init", GgufValue::F32(GATE_INIT));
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
    let nq = d.n_head * d.head_dim;
    let nkv = d.n_head_kv * d.head_dim;
    let kq = weights == Weights::KQuant;
    let mat =
        |w: &mut GgufWriter, rng: &mut Rng, name: &str, rows: usize, cols: usize, q6: bool| {
            let scale = 1.0 / (cols as f32).sqrt();
            if kq {
                let ty = if q6 { Q6_K } else { Q5_K };
                w.tensor(
                    name,
                    &[rows, cols],
                    ty,
                    kquant_bytes(rng, ty, rows * cols, scale),
                );
            } else {
                w.tensor(
                    name,
                    &[rows, cols],
                    GgmlType::F32,
                    f32_bytes(&rng.vec(rows * cols, scale)),
                );
            }
        };
    let vector = |w: &mut GgufWriter, rng: &mut Rng, name: &str, n: usize, center: f32| {
        let v: Vec<f32> = (0..n).map(|_| center * (1.0 + rng.f32(0.25))).collect();
        if kq {
            w.tensor(name, &[n], GgmlType::BF16, bf16_bytes(&v));
        } else {
            w.tensor(name, &[n], GgmlType::F32, f32_bytes(&v));
        }
    };
    let table = |w: &mut GgufWriter, rng: &mut Rng, name: &str| {
        let v = rng.vec(n_vocab * e, 1.0);
        if kq {
            w.tensor(name, &[n_vocab, e], GgmlType::BF16, bf16_bytes(&v));
        } else {
            w.tensor(name, &[n_vocab, e], GgmlType::F32, f32_bytes(&v));
        }
    };
    table(&mut w, &mut rng, "token_embd.weight");
    table(&mut w, &mut rng, "output.weight");
    vector(&mut w, &mut rng, "output_scale.weight", n_vocab, INIT_STD);
    for (i, kind) in d.pattern.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        vector(
            &mut w,
            &mut rng,
            &p("residual_alpha.weight"),
            e,
            2.0 * INIT_STD,
        );
        if kind == '-' {
            mat(&mut w, &mut rng, &p("ffn_gate.weight"), d.n_ff, e, false);
            mat(&mut w, &mut rng, &p("ffn_up.weight"), d.n_ff, e, false);
            mat(&mut w, &mut rng, &p("ffn_down.weight"), e, d.n_ff, true);
            let c = 1.0 / (e as f32).sqrt();
            vector(&mut w, &mut rng, &p("ffn_gate_scale.weight"), d.n_ff, c);
            vector(&mut w, &mut rng, &p("ffn_up_scale.weight"), d.n_ff, c);
        } else {
            mat(&mut w, &mut rng, &p("attn_q.weight"), nq, e, false);
            mat(&mut w, &mut rng, &p("attn_k.weight"), nkv, e, false);
            mat(&mut w, &mut rng, &p("attn_v.weight"), nkv, e, true);
            mat(&mut w, &mut rng, &p("attn_output.weight"), e, nq, false);
            mat(&mut w, &mut rng, &p("attn_gate.weight"), nq, e, false);
            vector(&mut w, &mut rng, &p("attn_qk_scale.weight"), nq, INIT_STD);
            let c = INIT_STD / GATE_INIT.sqrt();
            vector(&mut w, &mut rng, &p("attn_gate_scale.weight"), nq, c);
        }
    }
    w.to_bytes()
}

/// Write `dir/tiny-dory[-kquant].gguf` and return its path.
pub fn write(dir: &Path, d: &Dims, seed: u64, weights: Weights) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)
        .map_err(|e| konyok_core::Error::io(dir.display().to_string(), e))?;
    let p = dir.join(match weights {
        Weights::F32 => "tiny-dory.gguf",
        Weights::KQuant => "tiny-dory-kquant.gguf",
    });
    std::fs::write(&p, gguf(d, seed, weights)?)
        .map_err(|e| konyok_core::Error::io(p.display().to_string(), e))?;
    Ok(p)
}
