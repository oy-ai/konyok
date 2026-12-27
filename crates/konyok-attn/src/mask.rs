// SPDX-License-Identifier: Apache-2.0

//! Declarative attention masks, one semantics for every kernel.
//!
//! Query `i` of a batch sits at absolute position `p = q_offset + i`; key `j` at position `j`.
//! Key `j` is visible to query `p` of sequence `b` iff all of:
//!
//! * **causal**: `j ≤ p`;
//! * **sliding window** `w`:
//!   - causal (llama.cpp / HF `sliding_window_overlay`): `j > p − w` (the last `w` keys incl. `p`);
//!   - bidirectional (HF ModernBERT, `create_bidirectional_sliding_window_mask` with
//!     `config.sliding_window = local_attention // 2`): `|p − j| ≤ w / 2` — window 128 is ±64;
//! * **key padding** (`key_lengths[b]`): `j < key_lengths[b]` (HF `padding_mask_function`, the
//!   2-D attention mask of a right-padded batch).
//! * **non-causal spans** (`until`, V14-05): a causal query at `p` inside a span `[s, e)` sees
//!   keys up to `e` (exclusive) instead of `p + 1`; the window still counts back from `p`. This is
//!   llama.cpp's image chunk decoded with causal attention off (gemma3 / gemma4v: hh fork 1f6ad5da
//!   `tools/mtmd/mtmd.cpp:2107–2119` `mtmd_decode_use_non_causal`, `mtmd-helper.cpp:166–167`
//!   `scope_non_causal`; `src/llama-kv-cache.cpp:1846–1850` masks future keys only when causal,
//!   `:1862–1866` SWA still applies).
//!
//! A query with no visible key outputs zeros (ggml's `S == 0` case; HF's padded query rows are never
//! read). The burn path materialises the mask as a bool tensor ([`dense_mask`]), the host and
//! CubeCL kernels evaluate [`MaskSpec::allows`] / its key range on the fly.

use burn::tensor::{Bool, Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};

/// Which keys a query may see.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MaskSpec {
    /// Query at position p sees key j only if j <= p (p = q_offset + i: cached tokens precede the batch).
    pub causal: bool,
    /// Local window (see the module docs: causal `j > p − w`, bidirectional `|p − j| ≤ w/2`).
    pub sliding_window: Option<usize>,
    /// Per-sequence count of valid (non-padding) key positions; keys beyond are masked.
    pub key_lengths: Option<Vec<usize>>,
    /// Non-causal spans `[s, e)` of query positions (see the module docs; empty = none). Spans
    /// are disjoint; one mask holds the spans of one sequence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub until: Vec<(usize, usize)>,
}

impl MaskSpec {
    /// Causal LM attention (bonsai).
    pub fn causal() -> MaskSpec {
        MaskSpec {
            causal: true,
            ..MaskSpec::default()
        }
    }

    /// Full bidirectional attention (encoders' global layers).
    pub fn bidirectional() -> MaskSpec {
        MaskSpec::default()
    }

    /// HF ModernBERT local layers: bidirectional window `local_attention` (128 → ±64).
    pub fn modernbert_local(local_attention: usize) -> MaskSpec {
        MaskSpec {
            sliding_window: Some(local_attention),
            ..MaskSpec::default()
        }
    }

    /// The same mask with right-padding lengths per sequence.
    pub fn with_key_lengths(mut self, lengths: Vec<usize>) -> MaskSpec {
        self.key_lengths = Some(lengths);
        self
    }

    /// Whether query position `p` of sequence `b` sees key position `j`.
    pub fn allows(&self, b: usize, p: usize, j: usize) -> bool {
        let (lo, hi) = self.key_range(b, p, usize::MAX);
        j >= lo && j < hi
    }

    /// The visible keys of query position `p` in sequence `b` form one contiguous range
    /// `[lo, hi)` (every mask here is an interval), clipped to `[0, n_keys)`. Empty when `lo ≥ hi`.
    pub fn key_range(&self, b: usize, p: usize, n_keys: usize) -> (usize, usize) {
        let mut lo = 0usize;
        let mut hi = n_keys;
        if self.causal {
            let end = self
                .until
                .iter()
                .find(|&&(s, e)| s <= p && p < e)
                .map(|&(_, e)| e);
            hi = hi.min(end.unwrap_or(p.saturating_add(1)).max(p.saturating_add(1)));
        }
        if let Some(w) = self.sliding_window {
            if self.causal {
                lo = lo.max((p + 1).saturating_sub(w));
            } else {
                let half = w / 2;
                lo = lo.max(p.saturating_sub(half));
                hi = hi.min(p.saturating_add(half).saturating_add(1));
            }
        }
        if let Some(l) = &self.key_lengths {
            hi = hi.min(l.get(b).copied().unwrap_or(0));
        }
        (lo, hi.max(lo))
    }
}

/// The mask as a bool tensor `[batch, 1, seq_q, seq_k]`, `true` = masked (burn's convention), and a
/// `[batch, 1, seq_q, 1]` bool tensor marking queries with no visible key.
pub fn dense_mask(
    mask: &MaskSpec,
    batch: usize,
    seq_q: usize,
    seq_k: usize,
    q_offset: usize,
    device: &Device,
) -> (Tensor<4, Bool>, Tensor<4, Bool>) {
    let mut m = Vec::with_capacity(batch * seq_q * seq_k);
    let mut empty = Vec::with_capacity(batch * seq_q);
    for b in 0..batch {
        for i in 0..seq_q {
            let (lo, hi) = mask.key_range(b, q_offset + i, seq_k);
            empty.push(lo >= hi);
            m.extend((0..seq_k).map(|j| j < lo || j >= hi));
        }
    }
    (
        Tensor::from_data(TensorData::new(m, [batch, 1, seq_q, seq_k]), device),
        Tensor::from_data(TensorData::new(empty, [batch, 1, seq_q, 1]), device),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_with_offset() {
        let m = MaskSpec::causal();
        assert_eq!(m.key_range(0, 4, 10), (0, 5));
        assert!(m.allows(0, 4, 4) && !m.allows(0, 4, 5));
        assert_eq!(m.key_range(0, 20, 10), (0, 10));
    }

    #[test]
    fn modernbert_window_is_plus_minus_half() {
        let m = MaskSpec::modernbert_local(128);
        assert_eq!(m.key_range(0, 100, 512), (36, 165));
        assert!(m.allows(0, 100, 36) && !m.allows(0, 100, 35));
        assert!(m.allows(0, 100, 164) && !m.allows(0, 100, 165));
        assert_eq!(m.key_range(0, 10, 512), (0, 75));
    }

    #[test]
    fn causal_window_and_padding() {
        let m = MaskSpec {
            causal: true,
            sliding_window: Some(3),
            key_lengths: None,
            until: Vec::new(),
        };
        assert_eq!(m.key_range(0, 5, 10), (3, 6));
        let p = MaskSpec::bidirectional().with_key_lengths(vec![4, 0]);
        assert_eq!(p.key_range(0, 7, 10), (0, 4));
        let (lo, hi) = p.key_range(1, 0, 10);
        assert!(lo >= hi, "fully padded sequence sees nothing");
    }
}
