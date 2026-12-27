// SPDX-License-Identifier: Apache-2.0

//! Embeddings: last-token pooling of the output-normed final hidden state, what llama.cpp's
//! `--embedding --pooling last` returns (the `result_norm` row of each sequence's last token;
//! Qwen3-Embedding's `pooling_type` 3), then the normalisation llama-server applies
//! (`embd_normalize`, default 2 = L2).
//!
//! Each input is its own sequence on a fresh [`ContiguousSequenceCache`] (nothing is cached
//! between requests: an embedding is one prefill). Inputs are packed into multi-sequence
//! [`ForwardBatch`]es of at most `max_batch_tokens` tokens; an input longer than that is
//! prefilled in chunks, its embedding taken from the last one. The forward runs with an
//! [`EmbeddingTap`], so a model that honours [`ActivationTap::hidden_only`] skips the output head.

use crate::contiguous::ContiguousSequenceCache;
use konyok_core::{Error, Result};
use konyok_graph::{
    ActivationTap, CausalLm, EmbeddingTap, ForwardBatch, ForwardCtx, LayerSchedule, SeqChunk,
    SequenceCache,
};
use konyok_tokenizer::TokenId;

/// Pooled (un-normalised) embedding of each input: `out[i]` belongs to `inputs[i]`.
pub fn embed_last(
    lm: &dyn CausalLm,
    schedule: &dyn LayerSchedule,
    inputs: &[Vec<TokenId>],
    max_batch_tokens: usize,
) -> Result<Vec<Vec<f32>>> {
    let max_batch_tokens = max_batch_tokens.max(1);
    if let Some(i) = inputs.iter().position(Vec::is_empty) {
        return Err(Error::InvalidInput(format!("input {i} has no tokens")));
    }
    let layout = lm.cache_layout(schedule)?;
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
    let mut i = 0;
    while i < inputs.len() {
        let mut j = i + 1;
        let mut total = inputs[i].len();
        while j < inputs.len() && total + inputs[j].len() <= max_batch_tokens {
            total += inputs[j].len();
            j += 1;
        }
        let group = &inputs[i..j];
        let mut caches: Vec<ContiguousSequenceCache> = group
            .iter()
            .map(|t| ContiguousSequenceCache::new(&layout, t.len()))
            .collect();
        if let [one] = group {
            let mut pos = 0;
            let mut last = None;
            while pos < one.len() {
                let end = one.len().min(pos + max_batch_tokens);
                let rows = forward(lm, schedule, &mut caches, &[(&one[pos..end], pos)])?;
                last = rows.into_iter().next();
                pos = end;
            }
            out.push(last.ok_or_else(|| Error::Internal("embedding: no output row".into()))?);
        } else {
            let chunks: Vec<(&[TokenId], usize)> = group.iter().map(|t| (&t[..], 0)).collect();
            out.extend(forward(lm, schedule, &mut caches, &chunks)?);
        }
        i = j;
    }
    Ok(out)
}

/// One forward of `chunks` (tokens, pos0) on `caches`; the `result_norm` row of each chunk's last
/// token, on the host.
fn forward(
    lm: &dyn CausalLm,
    schedule: &dyn LayerSchedule,
    caches: &mut [ContiguousSequenceCache],
    chunks: &[(&[TokenId], usize)],
) -> Result<Vec<Vec<f32>>> {
    let batch = ForwardBatch {
        seqs: chunks
            .iter()
            .map(|(t, pos0)| SeqChunk {
                tokens: t.to_vec(),
                pos0: *pos0,
                all_logits: false,
                adapter: None,
                media: Vec::new(),
            })
            .collect(),
    };
    let mut tap = EmbeddingTap::default();
    let mut refs: Vec<&mut dyn SequenceCache> = caches
        .iter_mut()
        .map(|c| c as &mut dyn SequenceCache)
        .collect();
    {
        let mut ctx = ForwardCtx {
            schedule,
            tap: Some(&mut tap as &mut dyn ActivationTap),
        };
        lm.forward(&batch, &mut refs, &mut ctx)?;
    }
    let hidden = tap.hidden.ok_or_else(|| {
        Error::Unsupported("embeddings: the model does not tap result_norm".into())
    })?;
    let [n, w] = hidden.dims();
    if n != chunks.len() {
        return Err(Error::Internal(format!(
            "embeddings: {n} result_norm rows for {} sequences",
            chunks.len()
        )));
    }
    let v = konyok_ops::tensor::to_host(hidden)?;
    Ok(v.chunks(w).map(<[f32]>::to_vec).collect())
}

/// llama-server's `common_embd_normalize`: `-1` none, `0` max-abs scaled to int16 range, `2`
/// Euclidean (default), any other `p` the p-norm (`1` = taxicab).
pub fn normalize(v: &mut [f32], mode: i32) {
    let norm: f64 = match mode {
        -1 => return,
        0 => {
            let m = v.iter().fold(0f64, |m, x| m.max(f64::from(x.abs())));
            m / 32760.0
        }
        2 => v
            .iter()
            .map(|x| f64::from(*x) * f64::from(*x))
            .sum::<f64>()
            .sqrt(),
        p => {
            let p = f64::from(p);
            v.iter()
                .map(|x| f64::from(x.abs()).powf(p))
                .sum::<f64>()
                .powf(1.0 / p)
        }
    };
    let scale = if norm > 0.0 { 1.0 / norm } else { 0.0 };
    for x in v {
        *x = (f64::from(*x) * scale) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::normalize;

    #[test]
    fn l2_and_none() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v, 2);
        assert!((v[0] - 0.6).abs() < 1e-7 && (v[1] - 0.8).abs() < 1e-7);
        let mut w = vec![3.0, 4.0];
        normalize(&mut w, -1);
        assert_eq!(w, vec![3.0, 4.0]);
        let mut z = vec![0.0, 0.0];
        normalize(&mut z, 2);
        assert_eq!(z, vec![0.0, 0.0]);
    }
}
