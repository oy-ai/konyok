// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Lazy rescale for block-wise online softmax attention (the FlashAttention-4 scheme): the running
//! row max is kept stale while its growth stays within `threshold_log_units` (log2 units), score
//! blocks fold into the row sum as `exp2(score - kept_max)` and the accumulator rescale is skipped;
//! once the growth passes the threshold the running max jumps to the block max and the state is
//! rescaled by `exp2(kept_max - new_max)`. Dividing by the row sum at the end keeps the result
//! exact up to f32 headroom. A threshold of 0 rescales on every block and reproduces the classic
//! online softmax bit for bit.

use konyok_backend::cubecl;
use cubecl::prelude::*;

/// Whether the running max grew past the lazy rescale threshold: rescale when `new_max - kept_max`
/// exceeds `threshold_log_units`; a threshold of 0 or less always rescales, the exact mode that
/// reproduces the classic online softmax bit for bit.
#[cfg(test)]
pub(crate) fn needs_rescale(kept_max: f32, new_max: f32, threshold_log_units: f32) -> bool {
    threshold_log_units <= 0.0 || new_max - kept_max > threshold_log_units
}

/// Running softmax state of one row over score blocks (log2 units): the kept max, the row sum of
/// `exp2(score - kept_max)` accumulated with lazy rescale, and the number of blocks that skipped
/// the rescale and accumulated against the stale max.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowTotals {
    pub max: f32,
    pub sum: f32,
    pub skips: usize,
}

/// Host reference of the lazy online softmax over `score_blocks` (each block one row's scores, log2
/// units): folds every block into the running state, rescaling only where [`needs_rescale`] says
/// so. The first block sets the running max (its correction factor is `0.0`), so the state starts
/// clean; `skips` counts the later blocks that accumulated against the stale max.
#[cfg(test)]
pub(crate) fn lazy_row_totals(score_blocks: &[&[f32]], threshold_log_units: f32) -> RowTotals {
    let mut kept_max = f32::NEG_INFINITY;
    let mut row_sum = 0.0f32;
    let mut skips = 0usize;
    for block in score_blocks {
        let mut block_max = f32::NEG_INFINITY;
        for &score in *block {
            if score > block_max {
                block_max = score;
            }
        }
        let new_max = if block_max > kept_max { block_max } else { kept_max };
        if needs_rescale(kept_max, new_max, threshold_log_units) {
            let correction = (kept_max - new_max).exp2();
            let mut block_sum = 0.0f32;
            for &score in *block {
                block_sum += (score - new_max).exp2();
            }
            row_sum = row_sum * correction + block_sum;
            kept_max = new_max;
        } else {
            for &score in *block {
                row_sum += (score - kept_max).exp2();
            }
            skips += 1;
        }
    }
    RowTotals {
        max: kept_max,
        sum: row_sum,
        skips,
    }
}

/// Per-row lazy rescale step for one score (log2 units), the CubeCL twin of the host reference's
/// inner loop: folds `score` into the running state, rescaling only when the running max grew past
/// `threshold_log_units` (the same condition as `needs_rescale`, inlined because `#[cube]` code
/// cannot call host functions), and returns the updated state plus whether this score rescaled —
/// a kernel applies the same decision to the attention output accumulator. The base-2 exponentials
/// are written as `exp(x * ln 2)`: the CubeCL frontend expands `exp` but has no `exp2` expansion.
#[cube]
#[allow(dead_code)]
pub(crate) fn lazy_rescale_step(
    kept_max: f32,
    row_sum: f32,
    score: f32,
    threshold_log_units: f32,
) -> (f32, f32, bool) {
    let natural_log_two = f32::new(std::f32::consts::LN_2);
    let new_max = if score > kept_max { score } else { kept_max };
    if threshold_log_units <= 0.0 || new_max - kept_max > threshold_log_units {
        let correction = ((kept_max - new_max) * natural_log_two).exp();
        let weight = ((score - new_max) * natural_log_two).exp();
        (new_max, row_sum * correction + weight, true)
    } else {
        let weight = ((score - kept_max) * natural_log_two).exp();
        (kept_max, row_sum + weight, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::data;

    /// Classic online softmax over the same blocks: rescales on every block, the reference the
    /// threshold-0 lazy path must match bit for bit.
    fn classic_row(score_blocks: &[&[f32]]) -> (f32, f32) {
        let mut kept_max = f32::NEG_INFINITY;
        let mut row_sum = 0.0f32;
        for block in score_blocks {
            let mut block_max = kept_max;
            for &score in *block {
                if score > block_max {
                    block_max = score;
                }
            }
            let correction = (kept_max - block_max).exp2();
            let mut block_sum = 0.0f32;
            for &score in *block {
                block_sum += (score - block_max).exp2();
            }
            row_sum = row_sum * correction + block_sum;
            kept_max = block_max;
        }
        (kept_max, row_sum)
    }

    #[test]
    fn lazy_rescale_threshold_zero_is_classic() {
        for seed in 1u32..=4 {
            let row: Vec<f32> = data(128, seed).into_iter().map(|value| value * 6.0).collect();
            let blocks: Vec<&[f32]> = row.chunks(16).collect();
            let lazy = lazy_row_totals(&blocks, 0.0);
            let (classic_max, classic_sum) = classic_row(&blocks);
            assert_eq!(lazy.max.to_bits(), classic_max.to_bits());
            assert_eq!(lazy.sum.to_bits(), classic_sum.to_bits());
            assert_eq!(lazy.skips, 0);
        }
    }

    #[test]
    fn lazy_rescale_threshold_eight_close() {
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for seed in 1u32..=3 {
            rows.push(data(128, seed).into_iter().map(|value| value * 4.0).collect());
        }
        rows.push((0..128).map(|token| -6.0 + 0.09 * (token as f32)).collect());
        for row in &rows {
            let blocks: Vec<&[f32]> = row.chunks(16).collect();
            let totals = lazy_row_totals(&blocks, 8.0);
            let kept_max = f64::from(totals.max);
            let exact_max = row
                .iter()
                .map(|score| f64::from(*score))
                .fold(f64::NEG_INFINITY, f64::max);
            let exact_sum: f64 = row
                .iter()
                .map(|score| (f64::from(*score) - kept_max).exp2())
                .sum();
            let stale_by = exact_max - kept_max;
            assert!(
                (0.0..=8.001).contains(&stale_by),
                "kept max stale by {stale_by} beyond the threshold"
            );
            let relative_error = (f64::from(totals.sum) - exact_sum).abs() / exact_sum;
            assert!(
                relative_error <= 1e-6,
                "row sum relative error {relative_error} above 1e-6"
            );
        }
    }

    #[test]
    fn lazy_rescale_no_overflow_at_bound() {
        let mut base = 0.0f32;
        let mut blocks: Vec<Vec<f32>> = Vec::with_capacity(4096);
        for _ in 0..4096 {
            blocks.push((0..8).map(|token| base + 0.01 * (token as f32)).collect());
            base += 7.999;
        }
        let rows: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        let totals = lazy_row_totals(&rows, 8.0);
        assert!(totals.max.is_finite());
        assert!(totals.sum.is_finite());
        assert!(totals.skips > 0);
    }

    #[test]
    fn lazy_rescale_counts_skips() {
        let blocks: Vec<Vec<f32>> = (0..10).map(|index| [index as f32].to_vec()).collect();
        let rows: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        let totals = lazy_row_totals(&rows, 8.0);
        assert_eq!(totals.skips, 8);
        assert_eq!(totals.max.to_bits(), 9.0f32.to_bits());
        assert_eq!(totals.sum.to_bits(), 1.998_046_9_f32.to_bits());
        let exact = lazy_row_totals(&rows, 0.0);
        assert_eq!(exact.skips, 0);
        assert_eq!(exact.sum.to_bits(), 1.998_046_9_f32.to_bits());
    }
}
