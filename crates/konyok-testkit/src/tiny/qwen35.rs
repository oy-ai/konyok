// SPDX-License-Identifier: Apache-2.0

//! A tiny qwen35-shaped GGUF (bonsai's layout, toy sizes).
//!
//! Tensor names, dtypes and shape relations follow bonsai's GGUF (ARCHITECTURE.md §14): every
//! matmul weight is Q2_0 (bonsai: Prism PQ2_0, same codec), norms / `ssm_a` / `ssm_dt` /
//! `ssm_conv1d` F32, `ssm_alpha` / `ssm_beta` BF16, `output.weight` untied. Layer `i` is full
//! attention when `(i + 1) % full_attention_interval == 0`.

use super::{Rng, bf16_bytes, byte_level, byte_level_alphabet, f32_bytes};
use konyok_core::{GgmlType, Result};
use konyok_loader::gguf::{GgufType, GgufValue, GgufWriter};
use std::path::{Path, PathBuf};

/// Toy hyper-parameters (all multiples of the Q2_0 block where a matmul reads them).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Dims {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    /// GDN: k heads (`ssm.group_count`), v heads (`ssm.time_step_rank`), state (= head k dim),
    /// v head dim; `inner_size = n_v * head_v`.
    pub n_k: usize,
    pub n_v: usize,
    pub d_state: usize,
    pub head_v: usize,
    pub conv_kernel: usize,
    pub interval: usize,
    pub hadamard_block: usize,
}

impl Default for Qwen35Dims {
    fn default() -> Self {
        Qwen35Dims {
            n_layer: 4,
            n_embd: 128,
            n_ff: 256,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 32,
            rope_dims: 16,
            n_k: 2,
            n_v: 4,
            d_state: 16,
            head_v: 16,
            conv_kernel: 4,
            interval: 4,
            hadamard_block: 64,
        }
    }
}

impl Qwen35Dims {
    pub fn d_inner(&self) -> usize {
        self.n_v * self.head_v
    }

    /// GDN `attn_qkv` output width: `2 * n_k * d_state + d_inner`.
    pub fn qkv_dim(&self) -> usize {
        2 * self.n_k * self.d_state + self.d_inner()
    }

    pub fn is_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.interval)
    }
}

/// Special tokens appended after the byte alphabet and the merges.
pub const SPECIALS: [(&str, i32); 9] = [
    ("<|endoftext|>", 3),
    ("<|im_start|>", 3),
    ("<|im_end|>", 3),
    ("<think>", 4),
    ("</think>", 4),
    ("<tool_call>", 4),
    ("</tool_call>", 4),
    ("<|unused_0|>", 5),
    ("<|fim_pad|>", 3),
];

/// Merges of the tiny vocab (rank order).
pub const MERGES: [(&str, &str); 12] = [
    ("Ġ", "t"),
    ("h", "e"),
    ("Ġt", "he"),
    ("i", "n"),
    ("Ġ", "a"),
    ("e", "r"),
    ("o", "n"),
    ("Ð", "¿"),
    ("Ġ", "Ġ"),
    ("ĠĠ", "ĠĠ"),
    ("l", "l"),
    ("he", "ll"),
];

/// A Qwen-style chat template (subset of bonsai's: system, user/assistant, tool calls, thinking).
pub const CHAT_TEMPLATE: &str = r#"{%- for message in messages -%}
{%- if message.role == 'tool' -%}
{{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + message.role + '\n' + (message.content | trim) -}}
{%- if message.tool_calls -%}
{%- for tc in message.tool_calls -%}
{{- '<tool_call>\n<function=' + tc.function.name + '>\n' -}}
{%- for k, v in tc.function.arguments | items -%}
{{- '<parameter=' + k + '>\n' + (v if v is string else v | tojson) + '\n</parameter>\n' -}}
{%- endfor -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}
{{- '<think>\n\n</think>\n\n' -}}
{%- else -%}
{{- '<think>\n' -}}
{%- endif -%}
{%- endif -%}"#;

/// The tiny vocab: (tokens, token types). Ids: 256 byte-level chars, merge results, specials.
pub fn vocab() -> (Vec<String>, Vec<i32>) {
    let mut toks = byte_level_alphabet();
    let mut types = vec![1i32; toks.len()];
    for (a, b) in MERGES {
        toks.push(format!("{a}{b}"));
        types.push(1);
    }
    for (s, t) in SPECIALS {
        toks.push(s.to_string());
        types.push(t);
    }
    (toks, types)
}

/// The id of a token text in [`vocab`].
pub fn token_id(text: &str) -> Option<u32> {
    vocab().0.iter().position(|t| t == text).map(|i| i as u32)
}

/// Q2_0 blocks for `rows x cols` random codes (scale per 64 values).
fn q2_0(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let blocks = rows * cols / 64;
    let mut out = Vec::with_capacity(blocks * 18);
    for _ in 0..blocks {
        let d = 0.02 + rng.f32(0.01).abs();
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for _ in 0..16 {
            out.push((rng.next_u64() & 0xff) as u8);
        }
    }
    out
}

/// Every tensor of the tiny model: (name, row-major shape, type, bytes).
pub fn tensors(d: &Qwen35Dims, seed: u64) -> Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> {
    let mut rng = Rng::new(seed);
    let n_vocab = vocab().0.len();
    let e = d.n_embd;
    let mut t: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    let q = |name: &str, rows: usize, cols: usize, rng: &mut Rng| {
        (
            name.to_string(),
            vec![rows, cols],
            GgmlType::Q2_0,
            q2_0(rng, rows, cols),
        )
    };
    t.push(q("output.weight", n_vocab, e, &mut rng));
    t.push((
        "output_norm.weight".into(),
        vec![e],
        GgmlType::F32,
        f32_bytes(&rng.vec(e, 1.0)),
    ));
    t.push(q("token_embd.weight", n_vocab, e, &mut rng));
    for i in 0..d.n_layer {
        let p = |s: &str| format!("blk.{i}.{s}");
        let norm = |name: String, n: usize, rng: &mut Rng| {
            (name, vec![n], GgmlType::F32, f32_bytes(&rng.vec(n, 1.0)))
        };
        let attn_norm = norm(p("attn_norm.weight"), e, &mut rng);
        let post = norm(p("post_attention_norm.weight"), e, &mut rng);
        t.push(attn_norm);
        t.push(post);
        t.push(q(&p("ffn_gate.weight"), d.n_ff, e, &mut rng));
        t.push(q(&p("ffn_up.weight"), d.n_ff, e, &mut rng));
        t.push(q(&p("ffn_down.weight"), e, d.n_ff, &mut rng));
        if d.is_attention(i) {
            t.push(q(
                &p("attn_q.weight"),
                2 * d.n_head * d.head_dim,
                e,
                &mut rng,
            ));
            t.push(q(
                &p("attn_k.weight"),
                d.n_head_kv * d.head_dim,
                e,
                &mut rng,
            ));
            t.push(q(
                &p("attn_v.weight"),
                d.n_head_kv * d.head_dim,
                e,
                &mut rng,
            ));
            t.push(q(
                &p("attn_output.weight"),
                e,
                d.n_head * d.head_dim,
                &mut rng,
            ));
            t.push(norm(p("attn_q_norm.weight"), d.head_dim, &mut rng));
            t.push(norm(p("attn_k_norm.weight"), d.head_dim, &mut rng));
        } else {
            t.push(q(&p("attn_qkv.weight"), d.qkv_dim(), e, &mut rng));
            t.push(q(&p("attn_gate.weight"), d.d_inner(), e, &mut rng));
            t.push((
                p("ssm_conv1d.weight"),
                vec![d.qkv_dim(), d.conv_kernel],
                GgmlType::F32,
                f32_bytes(&rng.vec(d.qkv_dim() * d.conv_kernel, 0.5)),
            ));
            t.push((
                p("ssm_dt.bias"),
                vec![d.n_v],
                GgmlType::F32,
                f32_bytes(&rng.vec(d.n_v, 1.0)),
            ));
            t.push((
                p("ssm_a"),
                vec![d.n_v],
                GgmlType::F32,
                f32_bytes(&rng.vec(d.n_v, 1.0)),
            ));
            t.push((
                p("ssm_beta.weight"),
                vec![d.n_v, e],
                GgmlType::BF16,
                bf16_bytes(&rng.vec(d.n_v * e, 0.1)),
            ));
            t.push((
                p("ssm_alpha.weight"),
                vec![d.n_v, e],
                GgmlType::BF16,
                bf16_bytes(&rng.vec(d.n_v * e, 0.1)),
            ));
            t.push(norm(p("ssm_norm.weight"), d.head_v, &mut rng));
            t.push(q(&p("ssm_out.weight"), e, d.d_inner(), &mut rng));
        }
    }
    t
}

/// Names of the Hadamard-folded weights (every matmul weight + `output.weight`).
pub fn folded_weights(d: &Qwen35Dims) -> Vec<String> {
    let mut v = vec!["output.weight".to_string()];
    for i in 0..d.n_layer {
        let kinds: &[&str] = if d.is_attention(i) {
            &["attn_q", "attn_k", "attn_v", "attn_output"]
        } else {
            &["attn_qkv", "attn_gate", "ssm_out"]
        };
        for k in kinds.iter().chain(&["ffn_down", "ffn_gate", "ffn_up"]) {
            v.push(format!("blk.{i}.{k}.weight"));
        }
    }
    v
}

/// The GGUF image of a tiny qwen35 model.
pub fn gguf(d: &Qwen35Dims, seed: u64) -> Result<Vec<u8>> {
    let (toks, types) = vocab();
    let mut rng = Rng::new(seed ^ 0x5157);
    let mut w = GgufWriter::new();
    let u32v = |x: usize| GgufValue::U32(x as u32);
    w.kv("general.architecture", GgufValue::Str("qwen35".into()))
        .kv("general.name", GgufValue::Str("tiny-qwen35".into()))
        .kv("qwen35.block_count", u32v(d.n_layer))
        .kv("qwen35.context_length", u32v(4096))
        .kv("qwen35.embedding_length", u32v(d.n_embd))
        .kv("qwen35.feed_forward_length", u32v(d.n_ff))
        .kv("qwen35.attention.head_count", u32v(d.n_head))
        .kv("qwen35.attention.head_count_kv", u32v(d.n_head_kv))
        .kv(
            "qwen35.rope.dimension_sections",
            GgufValue::i32s(&[3, 3, 2, 0]),
        )
        .kv("qwen35.rope.freq_base", GgufValue::F32(1e7))
        .kv(
            "qwen35.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        )
        .kv("qwen35.attention.key_length", u32v(d.head_dim))
        .kv("qwen35.attention.value_length", u32v(d.head_dim))
        .kv("qwen35.ssm.conv_kernel", u32v(d.conv_kernel))
        .kv("qwen35.ssm.state_size", u32v(d.d_state))
        .kv("qwen35.ssm.group_count", u32v(d.n_k))
        .kv("qwen35.ssm.time_step_rank", u32v(d.n_v))
        .kv("qwen35.ssm.inner_size", u32v(d.d_inner()))
        .kv("qwen35.full_attention_interval", u32v(d.interval))
        .kv("qwen35.rope.dimension_count", u32v(d.rope_dims));
    let widths = [d.n_embd, d.d_inner(), d.n_ff];
    let mut signs = Vec::new();
    for &wd in &widths {
        signs.extend((0..wd).map(|_| if rng.next_u64() & 1 == 0 { 1 } else { -1 }));
    }
    w.kv("prism.hadamard.version", GgufValue::U32(1))
        .kv("prism.hadamard.block_size", u32v(d.hadamard_block))
        .kv(
            "prism.hadamard.transform",
            GgufValue::Str("normalized-sylvester-walsh-hadamard".into()),
        )
        .kv(
            "prism.hadamard.axis",
            GgufValue::Str("input-last-dimension".into()),
        )
        .kv(
            "prism.hadamard.sign_mode",
            GgufValue::Str("explicit".into()),
        )
        .kv(
            "prism.hadamard.weight_names",
            GgufValue::strs(&folded_weights(d)),
        )
        .kv(
            "prism.hadamard.sign_widths",
            GgufValue::i32s(&widths.map(|x| x as i32)),
        )
        .kv("prism.hadamard.sign_values", GgufValue::i32s(&signs))
        .kv(
            "prism.hadamard.inverse_weight_names",
            GgufValue::strs(&["token_embd.weight"]),
        )
        .kv("prism.hadamard.gdn_v_grouped", GgufValue::Bool(true));
    let id = |s: &str| token_id(s).unwrap_or(0);
    let merges: Vec<String> = MERGES.iter().map(|(a, b)| format!("{a} {b}")).collect();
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
            GgufValue::Str(CHAT_TEMPLATE.into()),
        )
        .kv("general.file_type", GgufValue::U32(1));
    for (name, shape, ty, data) in tensors(d, seed) {
        w.tensor(&name, &shape, ty, data);
    }
    w.to_bytes()
}

/// Write the tiny model to `dir/tiny-qwen35.gguf` and return its path.
pub fn write(dir: &Path, seed: u64) -> Result<PathBuf> {
    let p = dir.join("tiny-qwen35.gguf");
    let img = gguf(&Qwen35Dims::default(), seed)?;
    std::fs::write(&p, img).map_err(|e| konyok_core::Error::io(p.display().to_string(), e))?;
    Ok(p)
}

/// Strings the tiny vocab tokenizes into merges, byte fallbacks and specials.
pub fn sample_texts() -> Vec<&'static str> {
    vec![
        "the hell in",
        " the  the   the",
        "Привет мир",
        "<|im_start|>user\nhello<|im_end|>",
        "<think>x</think> <tool_call>",
        "emoji 🙂 and ж",
        "",
        "  \n\n\t ",
    ]
}

/// `byte_level` re-exported for tests that build expected pieces.
pub fn bl(s: &str) -> String {
    byte_level(s)
}
