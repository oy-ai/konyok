// SPDX-License-Identifier: Apache-2.0

//! A tiny Laya-shaped HF snapshot directory (ModernBERT encoder + decision head).
//!
//! Layout and tensor names follow `convaiinnovations/laya` (ARCHITECTURE.md §14): root = the
//! "english" checkpoint, `multilingual/` a second checkpoint with its own files. Encoder tensors are
//! F16 (`encoder.layers.0` has no `attn_norm`), `temperature` is F32[3], the head is two torch
//! `TransformerEncoderLayer`s + `scorer` + `act_head` (d + 4 -> 256 -> 2), all with biases.

use super::{Rng, byte_level, byte_level_alphabet, f16_bytes, f32_bytes};
use konyok_core::{Error, Result};
use konyok_loader::safetensors::{StTensor, write_image};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Toy encoder sizes.
#[derive(Debug, Clone, PartialEq)]
pub struct LayaDims {
    pub n_layer: usize,
    pub d_model: usize,
    pub n_head: usize,
    pub d_ff: usize,
    pub global_every: usize,
    pub local_window: usize,
    /// width of the act head's hidden layer (256 in the real checkpoints)
    pub act_hidden: usize,
}

impl Default for LayaDims {
    fn default() -> Self {
        LayaDims {
            n_layer: 3,
            d_model: 32,
            n_head: 2,
            d_ff: 48,
            global_every: 3,
            local_window: 8,
            act_hidden: 256,
        }
    }
}

/// Special tokens of the tiny ModernBERT tokenizer (ids 0..).
pub const SPECIALS: [&str; 5] = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"];

/// Merges of the tiny tokenizer.
pub const MERGES: [(&str, &str); 8] = [
    ("Ġ", "t"),
    ("h", "e"),
    ("Ġt", "he"),
    ("o", "n"),
    ("Ġ", "c"),
    ("Ġc", "h"),
    ("i", "c"),
    ("Ġch", "o"),
];

/// The tiny byte-level vocab: specials, the 256-char alphabet, merge results.
pub fn vocab() -> Vec<String> {
    let mut v: Vec<String> = SPECIALS.iter().map(|s| s.to_string()).collect();
    v.extend(byte_level_alphabet());
    for (a, b) in MERGES {
        v.push(format!("{a}{b}"));
    }
    v
}

/// `tokenizer.json` of the tiny tokenizer (HF `tokenizers` format: BPE, byte-level, `[CLS] x [SEP]`).
pub fn tokenizer_json() -> serde_json::Value {
    let v = vocab();
    let vocab_map: serde_json::Map<String, serde_json::Value> = v
        .iter()
        .enumerate()
        .skip(SPECIALS.len())
        .map(|(i, t)| (t.clone(), serde_json::json!(i)))
        .collect();
    let added: Vec<serde_json::Value> = SPECIALS
        .iter()
        .enumerate()
        .map(|(i, s)| {
            serde_json::json!({"id": i, "content": s, "single_word": false, "lstrip": s == &"[MASK]",
                "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    let mut model_vocab = serde_json::Map::new();
    for (i, s) in SPECIALS.iter().enumerate() {
        model_vocab.insert((*s).to_string(), serde_json::json!(i));
    }
    model_vocab.extend(vocab_map);
    let merges: Vec<serde_json::Value> = MERGES
        .iter()
        .map(|(a, b)| serde_json::json!([a, b]))
        .collect();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                       {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "[SEP]", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}},
                     {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
            "special_tokens": {
                "[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]},
                "[SEP]": {"id": "[SEP]", "ids": [2], "tokens": ["[SEP]"]}
            }
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                  "vocab": model_vocab, "merges": merges}
    })
}

/// Every tensor: name -> (row-major shape, F16 unless stated, values).
pub fn tensors(d: &LayaDims, seed: u64) -> BTreeMap<String, StTensor> {
    let mut rng = Rng::new(seed);
    let n_vocab = vocab().len();
    let dm = d.d_model;
    let mut t = BTreeMap::new();
    let mut put = |name: String, shape: Vec<usize>, rng: &mut Rng, f32: bool| {
        let n: usize = shape.iter().product();
        let vals = rng.vec(n, 0.1);
        let (dtype, data) = if f32 {
            ("F32", f32_bytes(&vals))
        } else {
            ("F16", f16_bytes(&vals))
        };
        t.insert(
            name,
            StTensor {
                dtype: dtype.into(),
                shape,
                data,
            },
        );
    };
    put(
        "encoder.embeddings.tok_embeddings.weight".into(),
        vec![n_vocab, dm],
        &mut rng,
        false,
    );
    put(
        "encoder.embeddings.norm.weight".into(),
        vec![dm],
        &mut rng,
        false,
    );
    put(
        "encoder.final_norm.weight".into(),
        vec![dm],
        &mut rng,
        false,
    );
    for i in 0..d.n_layer {
        let p = |s: &str| format!("encoder.layers.{i}.{s}");
        if i > 0 {
            put(p("attn_norm.weight"), vec![dm], &mut rng, false);
        }
        put(p("attn.Wqkv.weight"), vec![3 * dm, dm], &mut rng, false);
        put(p("attn.Wo.weight"), vec![dm, dm], &mut rng, false);
        put(p("mlp_norm.weight"), vec![dm], &mut rng, false);
        put(p("mlp.Wi.weight"), vec![2 * d.d_ff, dm], &mut rng, false);
        put(p("mlp.Wo.weight"), vec![dm, d.d_ff], &mut rng, false);
    }
    put("type_emb.weight".into(), vec![3, dm], &mut rng, false);
    put("temperature".into(), vec![3], &mut rng, true);
    for h in 0..2 {
        let p = |s: &str| format!("head.layers.{h}.{s}");
        put(
            p("self_attn.in_proj_weight"),
            vec![3 * dm, dm],
            &mut rng,
            false,
        );
        put(p("self_attn.in_proj_bias"), vec![3 * dm], &mut rng, false);
        put(
            p("self_attn.out_proj.weight"),
            vec![dm, dm],
            &mut rng,
            false,
        );
        put(p("self_attn.out_proj.bias"), vec![dm], &mut rng, false);
        put(p("linear1.weight"), vec![4 * dm, dm], &mut rng, false);
        put(p("linear1.bias"), vec![4 * dm], &mut rng, false);
        put(p("linear2.weight"), vec![dm, 4 * dm], &mut rng, false);
        put(p("linear2.bias"), vec![dm], &mut rng, false);
        for n in ["norm1", "norm2"] {
            put(p(&format!("{n}.weight")), vec![dm], &mut rng, false);
            put(p(&format!("{n}.bias")), vec![dm], &mut rng, false);
        }
    }
    put("scorer.0.weight".into(), vec![dm], &mut rng, false);
    put("scorer.0.bias".into(), vec![dm], &mut rng, false);
    put("scorer.1.weight".into(), vec![dm, dm], &mut rng, false);
    put("scorer.1.bias".into(), vec![dm], &mut rng, false);
    put("scorer.3.weight".into(), vec![1, dm], &mut rng, false);
    put("scorer.3.bias".into(), vec![1], &mut rng, false);
    put(
        "act_head.0.weight".into(),
        vec![d.act_hidden, dm + 4],
        &mut rng,
        false,
    );
    put(
        "act_head.0.bias".into(),
        vec![d.act_hidden],
        &mut rng,
        false,
    );
    put(
        "act_head.2.weight".into(),
        vec![2, d.act_hidden],
        &mut rng,
        false,
    );
    put("act_head.2.bias".into(), vec![2], &mut rng, false);
    t
}

/// `encoder/config.json` (ModernBERT keys the laya spec reads).
pub fn encoder_config(d: &LayaDims, theta_local: f64) -> serde_json::Value {
    let types: Vec<&str> = (0..d.n_layer)
        .map(|i| {
            if i % d.global_every == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    serde_json::json!({
        "architectures": ["ModernBertForMaskedLM"],
        "model_type": "modernbert",
        "hidden_size": d.d_model,
        "num_hidden_layers": d.n_layer,
        "num_attention_heads": d.n_head,
        "intermediate_size": d.d_ff,
        "vocab_size": vocab().len(),
        "norm_eps": 1e-5,
        "layer_norm_eps": 1e-5,
        "global_attn_every_n_layers": d.global_every,
        "local_attention": d.local_window,
        "layer_types": types,
        "rope_parameters": {
            "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": theta_local, "rope_type": "default"}
        },
        "pad_token_id": 0, "cls_token_id": 1, "sep_token_id": 2, "bos_token_id": 1, "eos_token_id": 2,
        "hidden_activation": "gelu", "norm_bias": false, "attention_bias": false, "mlp_bias": false,
        "tie_word_embeddings": true
    })
}

/// `rl_agent_config.json`.
pub fn rl_agent_config(multilingual: bool) -> serde_json::Value {
    serde_json::json!({
        "encoder": if multilingual { "tiny/mmbert" } else { "tiny/modernbert" },
        "head_layers": 2,
        "max_len": if multilingual { 1024 } else { 512 },
        "head_max_len": if multilingual { 256 } else { 192 },
        "max_prefixes": 6,
        "temperature": [1.5, 1.25, 2.0],
        "temperature_by_options": if multilingual { serde_json::json!({}) } else {
            serde_json::json!({"choice:2": 1.9, "choice:3-5": 1.75, "score:3-5": 1.25})
        }
    })
}

fn write_json(p: &Path, v: &serde_json::Value) -> Result<()> {
    let s = serde_json::to_string_pretty(v).map_err(|e| Error::Internal(e.to_string()))?;
    std::fs::write(p, s).map_err(|e| Error::io(p.display().to_string(), e))
}

/// Write one checkpoint (weights + side files) into `dir`.
pub fn write_checkpoint(dir: &Path, d: &LayaDims, seed: u64, multilingual: bool) -> Result<()> {
    let io = |p: &Path, e| Error::io(p.display().to_string(), e);
    std::fs::create_dir_all(dir.join("encoder")).map_err(|e| io(dir, e))?;
    std::fs::create_dir_all(dir.join("tokenizer")).map_err(|e| io(dir, e))?;
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    let img = write_image(&tensors(d, seed), &meta)?;
    let p = dir.join("model.safetensors");
    std::fs::write(&p, img).map_err(|e| io(&p, e))?;
    write_json(
        &dir.join("encoder/config.json"),
        &encoder_config(d, if multilingual { 160000.0 } else { 10000.0 }),
    )?;
    write_json(
        &dir.join("rl_agent_config.json"),
        &rl_agent_config(multilingual),
    )?;
    write_json(&dir.join("tokenizer/tokenizer.json"), &tokenizer_json())?;
    write_json(
        &dir.join("tokenizer/tokenizer_config.json"),
        &serde_json::json!({"cls_token": "[CLS]", "sep_token": "[SEP]", "pad_token": "[PAD]",
            "mask_token": "[MASK]", "unk_token": "[UNK]", "model_max_length": 8192,
            "tokenizer_class": "PreTrainedTokenizerFast"}),
    )?;
    Ok(())
}

/// Write a tiny Laya snapshot (root = english, `multilingual/` = a second, smaller checkpoint) into
/// `dir/laya` and return its path.
pub fn write(dir: &Path, seed: u64) -> Result<PathBuf> {
    let root = dir.join("laya");
    write_checkpoint(&root, &LayaDims::default(), seed, false)?;
    let ml = LayaDims {
        n_layer: 2,
        d_model: 16,
        n_head: 2,
        d_ff: 24,
        ..LayaDims::default()
    };
    write_checkpoint(&root.join("multilingual"), &ml, seed ^ 0xA5A5, true)?;
    Ok(root)
}

/// Texts for tiny-tokenizer round trips.
pub fn sample_texts() -> Vec<&'static str> {
    vec![
        "the choice",
        "choice question: which one?",
        "[CLS] tokens [MASK] inside",
        "Привет 🙂",
        "",
        " leading and trailing ",
    ]
}

/// Byte-level form of `s` (pieces of the tiny vocab).
pub fn bl(s: &str) -> String {
    byte_level(s)
}
