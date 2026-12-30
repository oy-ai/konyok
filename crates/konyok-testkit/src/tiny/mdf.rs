// SPDX-License-Identifier: Apache-2.0

//! Tiny F32 checkpoints of the MDF-described qwen3, dory2 and qwen35moe (D4's `konyok_mdf::tiny` generator on
//! `models/<arch>.mdf.yaml`, with konyok-testkit's tiny BPE vocabulary and chat template), used by
//! the conformance suites.

use super::qwen35;
use konyok_core::{Error, GgmlType, Result};
use konyok_loader::MetaValue;
use std::path::{Path, PathBuf};

/// Write `dir/tiny-<arch>.gguf` (`arch` = `qwen3`, `dory2` or `qwen35moe`) and return its path.
pub fn write(arch: &str, dir: &Path, seed: u64) -> Result<PathBuf> {
    let doc = match arch {
        "qwen3" => include_str!("../../../../models/qwen3.mdf.yaml"),
        "dory2" => include_str!("../../../../models/dory2.mdf.yaml"),
        _ => include_str!("../../../../models/qwen35moe.mdf.yaml"),
    };
    write_doc(arch, doc, dir, seed)
}

/// [`write`] of any model definition `doc` (YAML) whose id `arch` has tiny dimensions
/// ([`konyok_mdf::tiny::tiny_dims`]).
pub fn write_doc(arch: &str, doc: &str, dir: &Path, seed: u64) -> Result<PathBuf> {
    let (toks, types) = qwen35::vocab();
    let strs = |v: Vec<String>| MetaValue::Array(v.into_iter().map(MetaValue::Str).collect());
    let id = |s: &str| MetaValue::UInt(u64::from(qwen35::token_id(s).unwrap_or(0)));
    let mut dims = konyok_mdf::tiny::tiny_dims(arch)?;
    dims.extend([
        (
            "tokenizer.ggml.model".to_string(),
            MetaValue::Str("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".to_string(),
            MetaValue::Str("qwen35".into()),
        ),
        ("tokenizer.ggml.tokens".to_string(), strs(toks)),
        (
            "tokenizer.ggml.token_type".to_string(),
            MetaValue::Array(
                types
                    .iter()
                    .map(|&t| MetaValue::Int(i64::from(t)))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".to_string(),
            strs(
                qwen35::MERGES
                    .iter()
                    .map(|(a, b)| format!("{a} {b}"))
                    .collect(),
            ),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), id("<|im_end|>")),
        (
            "tokenizer.ggml.padding_token_id".to_string(),
            id("<|endoftext|>"),
        ),
        (
            "tokenizer.ggml.bos_token_id".to_string(),
            id("<|endoftext|>"),
        ),
        (
            "tokenizer.ggml.add_bos_token".to_string(),
            MetaValue::Bool(false),
        ),
        (
            "tokenizer.chat_template".to_string(),
            MetaValue::Str(qwen35::CHAT_TEMPLATE.into()),
        ),
    ]);
    let dims: Vec<(&str, MetaValue)> = dims.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes = konyok_mdf::tiny::tiny_gguf(doc, &dims, &|_| GgmlType::F32, seed)?;
    std::fs::create_dir_all(dir).map_err(|e| Error::io(dir.display().to_string(), e))?;
    let p = dir.join(format!("tiny-{arch}.gguf"));
    std::fs::write(&p, bytes).map_err(|e| Error::io(p.display().to_string(), e))?;
    Ok(p)
}
