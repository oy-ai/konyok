// SPDX-License-Identifier: Apache-2.0

//! Task E03 (H): the rows of a batch ← `plugins/konyok-model-qwen35/src/model.rs:570–612` at
//! `4c1df10` (the checks and the row ranges of `Qwen35Model::run`).

use konyok_core::{Error, Result};
use konyok_graph::{ForwardBatch, MediaSpan, SequenceCache};
use konyok_ir::ty::SeqRows;
use konyok_tokenizer::TokenId;

/// V12-11. Rows minus rope positions consumed before row `row0` of a sequence: with M-RoPE an
/// image of `n` rows on a `gh × gw` grid takes `max(gh, gw)` positions, so every image that ends
/// at or before `row0` (`at + n ≤ row0`) shifts the positions after it by `n − max(gh, gw)`; 0
/// without M-RoPE.
pub fn shift(spans: &[MediaSpan], row0: usize, mrope: bool) -> usize {
    if !mrope {
        return 0;
    }
    spans
        .iter()
        .filter(|s| s.at + s.media.n_tokens <= row0)
        .map(|s| {
            let [gh, gw] = s.media.grid;
            s.media.n_tokens.saturating_sub(gh.max(gw) as usize)
        })
        .sum()
}

/// E03. Per sequence its rows of the concatenated tokens, its first position and its cache index
/// (`slot` = `i`, or `0` for every position of a verify chain), plus the tokens.
///
/// Errors (`InvalidInput`), as today: an empty batch; `caches.len() != batch.seqs.len()` (not
/// chained); `chained` with more than one cache; a sequence with no tokens, or a chain position
/// with more than one; `pos0` other than the cache's `n_past()` (+ `i` when chained).
/// V12-11: `SeqRows.shift` = [`shift`] of the sequence's media spans at its first row (`mrope`:
/// the graph's `inject` uses M-RoPE positions).
pub fn rows(
    batch: &ForwardBatch,
    caches: &[&mut dyn SequenceCache],
    chained: bool,
    mrope: bool,
) -> Result<(Vec<SeqRows>, Vec<TokenId>)> {
    if chained && caches.len() != 1 {
        return Err(Error::InvalidInput("qwen35 verify: one cache".into()));
    }
    if batch.seqs.is_empty() {
        return Err(Error::InvalidInput("qwen35: empty batch".into()));
    }
    if !chained && caches.len() != batch.seqs.len() {
        return Err(Error::InvalidInput(format!(
            "qwen35: {} caches for {} sequences",
            caches.len(),
            batch.seqs.len()
        )));
    }
    let mut seqs = Vec::with_capacity(batch.seqs.len());
    let mut tokens = Vec::new();
    for (i, s) in batch.seqs.iter().enumerate() {
        let c = &*caches[if chained { 0 } else { i }];
        let (slot, past) = if chained {
            (0, c.n_past() + i)
        } else {
            (i, c.n_past())
        };
        if s.tokens.is_empty() || (chained && s.tokens.len() != 1) {
            return Err(Error::InvalidInput(format!(
                "qwen35: sequence {i} has no tokens (or a verify position has several)"
            )));
        }
        if s.pos0 != past {
            return Err(Error::InvalidInput(format!(
                "qwen35: sequence {i} starts at {} but its cache holds {} tokens",
                s.pos0,
                c.n_past()
            )));
        }
        let r0 = tokens.len();
        tokens.extend_from_slice(&s.tokens);
        seqs.push(SeqRows {
            rows: r0..tokens.len(),
            pos0: s.pos0,
            slot,
            shift: shift(&s.media, s.pos0, mrope),
        });
    }
    Ok((seqs, tokens))
}
