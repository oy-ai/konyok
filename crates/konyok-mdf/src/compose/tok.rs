// SPDX-License-Identifier: Apache-2.0

//! 5M04 (H). The tokenizer owner (C2).

use crate::resolved::Sources;
use crate::schema::{Mdf, Part};
use konyok_core::{Error, Result};
use konyok_loader::{MetaValue, Metadata};

/// The vocabulary hash: sha256 of `serde_json::to_string(tokenizer.ggml.tokens)` (the digest
/// `konyok_loader::header` keeps); `None` without a vocabulary.
pub fn vocab_hash(m: &Metadata) -> Option<String> {
    match m.get("tokenizer.ggml.tokens") {
        Some(MetaValue::Array(a)) => serde_json::to_string(a)
            .ok()
            .map(|s| konyok_loader::source::sha256_hex(s.as_bytes())),
        _ => None,
    }
}

/// 5M04. `tokenizer` names a source with a vocabulary; every `pre` and `post` source has the
/// owner's hash, else an error with both hashes. Returns the owner's source id.
pub fn check(m: &Mdf, srcs: &Sources) -> Result<String> {
    let hash = |id: &str| {
        let s = srcs
            .0
            .get(id)
            .ok_or_else(|| Error::InvalidInput(format!("source `{id}` not found")))?;
        vocab_hash(&s.meta)
            .ok_or_else(|| Error::InvalidInput(format!("source `{id}` has no vocabulary")))
    };
    let own = m
        .tokenizer
        .as_deref()
        .ok_or_else(|| Error::InvalidInput("compose needs a tokenizer".into()))?;
    let want = hash(own)?;
    for p in &m.compose {
        let Part::Take { take, .. } = p else { continue };
        let Some((src, seg)) = take.rsplit_once('.') else {
            continue;
        };
        if seg != "pre" && seg != "post" {
            continue;
        }
        let got = hash(src)?;
        if got != want {
            return Err(Error::InvalidInput(format!(
                "`{take}` has vocabulary {got}, the tokenizer `{own}` has {want}"
            )));
        }
    }
    Ok(own.to_string())
}
