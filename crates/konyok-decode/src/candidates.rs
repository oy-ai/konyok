// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! The candidate array the sampler stages work on: a port of llama.cpp's `llama_token_data_array`
//! (`id`, `logit`, `p` per entry plus the `sorted` flag), so every stage can reproduce llama.cpp's
//! arithmetic in llama.cpp's order (`src/llama-sampler.cpp` at the pinned tag).
//!
//! One deliberate difference: llama.cpp sorts with `std::partial_sort`/`std::sort`, whose order among
//! *equal* logits is unspecified; here ties are broken by the lower token id (a stable order), so a
//! run is reproducible across platforms. With distinct logits the order is the same.

use konyok_tokenizer::TokenId;
use std::cmp::Ordering;

/// One candidate (`llama_token_data`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenData {
    pub id: TokenId,
    pub logit: f32,
    /// Probability as the last softmax left it (0 until a stage computes it).
    pub p: f32,
}

/// The candidates of one sampling step (`llama_token_data_array`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Candidates {
    pub data: Vec<TokenData>,
    /// The entries are sorted by descending logit.
    pub sorted: bool,
    /// Index (into `data`) of the drawn token, set by the final draw.
    pub selected: Option<usize>,
}

fn by_logit_desc(a: &TokenData, b: &TokenData) -> Ordering {
    b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id))
}

impl Candidates {
    /// Every token of `logits`, in vocabulary order (unsorted). NaN logits count as `-inf`.
    pub fn from_logits(logits: &[f32]) -> Candidates {
        Candidates {
            data: logits
                .iter()
                .enumerate()
                .map(|(i, &l)| TokenData {
                    id: i as TokenId,
                    logit: if l.is_nan() { f32::NEG_INFINITY } else { l },
                    p: 0.0,
                })
                .collect(),
            sorted: false,
            selected: None,
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// `llama_token_data_array_partial_sort_inplace(cur_p, n)`: keep the `n` best, sorted. Only the
    /// kept head is sorted; the comparator is a total order, so it equals a full sort's prefix.
    pub fn sort_truncate(&mut self, n: usize) {
        if n == 0 {
            self.data.clear();
        } else if n < self.data.len() {
            self.data.select_nth_unstable_by(n - 1, by_logit_desc);
            self.data.truncate(n);
            self.data.sort_by(by_logit_desc);
        } else {
            self.data.sort_by(by_logit_desc);
        }
        self.sorted = true;
    }

    /// The `n` best entries, sorted, without touching `self` (llama.cpp's `partial_sort` into a
    /// buffer).
    pub fn sorted_copy(&self, n: usize) -> Vec<TokenData> {
        let mut c = Candidates {
            data: self.data.clone(),
            sorted: false,
            selected: None,
        };
        c.sort_truncate(n.min(self.data.len()));
        c.data
    }

    /// `llama_sampler_softmax_impl(cur_p, do_sort)`: `p = expf(logit - max) / Σ` in the current
    /// order, `f32` accumulation.
    pub fn softmax(&mut self, do_sort: bool) {
        if self.data.is_empty() {
            return;
        }
        if do_sort && !self.sorted {
            let n = self.data.len();
            self.sort_truncate(n);
        }
        let mut max_l = self.data[0].logit;
        if !self.sorted {
            for d in &self.data[1..] {
                max_l = max_l.max(d.logit);
            }
        }
        let mut cum_sum = 0.0f32;
        for d in &mut self.data {
            let p = (d.logit - max_l).exp();
            d.p = p;
            cum_sum += p;
        }
        for d in &mut self.data {
            d.p /= cum_sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorting_is_descending_with_low_id_ties() {
        let mut c = Candidates::from_logits(&[1.0, 3.0, 3.0, f32::NAN, 2.0]);
        c.sort_truncate(4);
        let ids: Vec<_> = c.data.iter().map(|d| d.id).collect();
        assert_eq!(ids, [1, 2, 4, 0]);
        assert!(c.sorted);
        let logits: Vec<f32> = (0..1000).map(|i| ((i * 7919) % 101) as f32).collect();
        let mut full = Candidates::from_logits(&logits);
        full.sort_truncate(1000);
        for n in [1, 5, 40, 999] {
            let mut p = Candidates::from_logits(&logits);
            p.sort_truncate(n);
            assert_eq!(p.data[..], full.data[..n]);
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut c = Candidates::from_logits(&[0.0, 1.0, 2.0]);
        c.softmax(false);
        let s: f32 = c.data.iter().map(|d| d.p).sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(!c.sorted);
        assert!(c.data[2].p > c.data[0].p);
    }
}
