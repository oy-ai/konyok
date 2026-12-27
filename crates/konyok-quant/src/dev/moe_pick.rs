// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The MoE kernel choice as a pure table: [`pick`] answers which kernel a call takes from its
//! shape (total `tokens`, `active` experts, `mean` rows per active expert) and the [`MoeSwitch`]
//! points. [`MoeSwitch::default`] is the token cut-off the executors apply (the expert-indexed
//! GEMV up to `GEMV_MAX_TOKENS` tokens, the expert-sorted GEMM above it);
//! [`MoeSwitch::from_tuned`] builds a switch from a tuning winner in quarter rows;
//! [`rows_per_expert`] counts the rows of a routing.

use konyok_core::Result;
use konyok_kernel::{Config, Knob};

/// The three kernels a MoE call can take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum MoeKernel {
    /// The expert-indexed GEMV: one row per routed expert (the decode kernel).
    GemvId,
    /// The few-rows kernel: many streams, a row or two per expert.
    FewRow,
    /// The expert-sorted GEMM: the rows gathered expert by expert, one launch per weight.
    SortedGemm,
}

/// The switch points of the [`pick`] table: the largest token count the GEMV takes and the mean
/// rows per active expert the few-row and the sorted kernels take the call from.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct MoeSwitch {
    /// Tokens up to and including this count stay on the GEMV (`usize::MAX` rules it out).
    pub gemv_tokens_max: usize,
    /// Mean rows per active expert from which the few-row kernel takes the call.
    pub few_row_from: f32,
    /// Mean rows per active expert from which the sorted GEMM takes the call.
    pub sorted_from: f32,
}

impl Default for MoeSwitch {
    /// The token cut-off the executors apply: the GEMV up to `GEMV_MAX_TOKENS` tokens, the
    /// sorted GEMM above it, the few-row kernel never.
    fn default() -> Self {
        MoeSwitch {
            gemv_tokens_max: crate::cube::kq::GEMV_MAX_TOKENS,
            few_row_from: f32::INFINITY,
            sorted_from: f32::INFINITY,
        }
    }
}

impl MoeSwitch {
    /// The switch points a tuning winner asks for: the `few_row_quarters` and `sorted_quarters`
    /// knobs read in quarter rows (a knob value of 4 is one row per expert), the GEMV ruled out.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn from_tuned(winner: &Config, knobs: &[Knob]) -> Option<MoeSwitch> {
        let few_row_quarters = winner.get(knobs, "few_row_quarters")?;
        let sorted_quarters = winner.get(knobs, "sorted_quarters")?;
        Some(MoeSwitch {
            gemv_tokens_max: usize::MAX,
            few_row_from: few_row_quarters as f32 / 4.0,
            sorted_from: sorted_quarters as f32 / 4.0,
        })
    }
}

/// The routing shape of `ids` over `expert_count` experts: the active experts, the mean rows per
/// active expert and the largest row count of one expert. Routing ids are `i32` everywhere; an
/// id out of range is an error.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn rows_per_expert(ids: &[i32], expert_count: usize) -> Result<(usize, f32, usize)> {
    let buckets = crate::cube::moe::Buckets::of(ids, expert_count)?;
    let active = buckets.table.len();
    let mean = if active == 0 {
        0.0
    } else {
        ids.len() as f32 / active as f32
    };
    Ok((active, mean, buckets.max_count))
}

/// The kernel a call takes: no active expert stays on the GEMV; more tokens than
/// `sw.gemv_tokens_max` or a mean at `sw.sorted_from` goes to the sorted GEMM; a mean at
/// `sw.few_row_from` goes to the few-row kernel; else the GEMV.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pick(tokens: usize, active: usize, mean: f32, sw: &MoeSwitch) -> MoeKernel {
    if active == 0 {
        return MoeKernel::GemvId;
    }
    if tokens > sw.gemv_tokens_max || mean >= sw.sorted_from {
        return MoeKernel::SortedGemm;
    }
    if mean >= sw.few_row_from {
        return MoeKernel::FewRow;
    }
    MoeKernel::GemvId
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::kq::GEMV_MAX_TOKENS;

    /// The routing ids of `tokens` tokens over `experts` experts, top-8: token `token` picks the
    /// experts `token * stride` to `token * stride + 7` (mod `experts`).
    fn routed_ids(tokens: usize, experts: usize, stride: usize) -> Vec<i32> {
        let mut ids = Vec::new();
        for token in 0..tokens {
            for slot in 0..8 {
                ids.push(((token * stride + slot) % experts) as i32);
            }
        }
        ids
    }

    /// Decode: a few tokens over many experts, a row each: the default keeps the GEMV.
    #[test]
    fn moe_pick_decode_is_gemv() {
        let ids = routed_ids(4, 128, 8);
        let (active, mean, max_rows) = rows_per_expert(&ids, 128).unwrap();
        assert_eq!(active, 32);
        assert!((mean - 1.0).abs() < f32::EPSILON);
        assert_eq!(max_rows, 1);
        assert_eq!(pick(4, active, mean, &MoeSwitch::default()), MoeKernel::GemvId);
    }

    /// Many streams: 16 tokens over 96 experts touch every expert, 4/3 rows each on average;
    /// with the GEMV ruled out and the sorted cut above the mean, the few-row kernel takes them.
    #[test]
    fn moe_pick_many_streams_few_row() {
        let ids = routed_ids(16, 96, 6);
        let (active, mean, max_rows) = rows_per_expert(&ids, 96).unwrap();
        assert_eq!(active, 96);
        assert!((mean - 4.0_f32 / 3.0_f32).abs() < 1e-6);
        assert_eq!(max_rows, 2);
        let sw = MoeSwitch { gemv_tokens_max: usize::MAX, few_row_from: 1.25, sorted_from: 4.0 };
        assert_eq!(pick(16, active, mean, &sw), MoeKernel::FewRow);
    }

    /// Prefill: more tokens than the GEMV takes, however small the mean: the sorted GEMM.
    #[test]
    fn moe_pick_prefill_sorted() {
        let ids = routed_ids(32, 128, 8);
        let (active, mean, max_rows) = rows_per_expert(&ids, 128).unwrap();
        assert_eq!(active, 128);
        assert!((mean - 2.0).abs() < f32::EPSILON);
        assert_eq!(max_rows, 2);
        assert_eq!(pick(32, active, mean, &MoeSwitch::default()), MoeKernel::SortedGemm);
    }

    /// The counts of a routing: active experts, mean and max rows; ids out of range are rejected
    /// and an empty routing has no active expert.
    #[test]
    fn moe_pick_counts_rows() {
        let ids = vec![0, 1, 0, 2, 0];
        let (active, mean, max_rows) = rows_per_expert(&ids, 4).unwrap();
        assert_eq!(active, 3);
        assert!((mean - 5.0_f32 / 3.0_f32).abs() < 1e-6);
        assert_eq!(max_rows, 3);
        let out_of_range = vec![0, 4];
        assert!(rows_per_expert(&out_of_range, 4).is_err());
        let (active, mean, max_rows) = rows_per_expert(&[], 4).unwrap();
        assert_eq!(active, 0);
        assert!(mean.abs() < f32::EPSILON);
        assert_eq!(max_rows, 0);
        assert_eq!(pick(64, active, mean, &MoeSwitch::default()), MoeKernel::GemvId);
    }

    /// The default switch reproduces the token cut-off for 1 to 64 tokens of uniform routing:
    /// the GEMV up to `GEMV_MAX_TOKENS`, the sorted GEMM above; at 8 and 9 tokens the mean is
    /// 1.0 both ways, only the token count tells them apart.
    #[test]
    fn moe_pick_default_matches_today() {
        let sw = MoeSwitch::default();
        assert_eq!(sw.gemv_tokens_max, GEMV_MAX_TOKENS);
        assert!(sw.few_row_from.is_infinite());
        assert!(sw.sorted_from.is_infinite());
        for tokens in 1..=64 {
            let ids = routed_ids(tokens, 128, 8);
            let (active, mean, _) = rows_per_expert(&ids, 128).unwrap();
            if tokens <= GEMV_MAX_TOKENS + 1 {
                assert!((mean - 1.0).abs() < f32::EPSILON);
            }
            let expected = if tokens <= GEMV_MAX_TOKENS {
                MoeKernel::GemvId
            } else {
                MoeKernel::SortedGemm
            };
            assert_eq!(pick(tokens, active, mean, &sw), expected);
        }
    }

    /// The tuned switch: the quarter-row knobs of the winner, the GEMV ruled out; the few-row
    /// kernel takes a call whose mean is above `few_row_from`.
    #[test]
    fn moe_pick_from_tuned_quarters() {
        let knobs = [
            Knob { name: "few_row_quarters", values: &[1, 2, 4, 5, 8] },
            Knob { name: "sorted_quarters", values: &[8, 16, 32] },
        ];
        let winner = Config {
            label: "few_row_quarters4_sorted_quarters16".into(),
            values: vec![4, 16],
        };
        let tuned = MoeSwitch::from_tuned(&winner, &knobs).unwrap();
        assert_eq!(tuned.gemv_tokens_max, usize::MAX);
        assert!((tuned.few_row_from - 1.0).abs() < f32::EPSILON);
        assert!((tuned.sorted_from - 4.0).abs() < f32::EPSILON);
        assert_eq!(pick(2, 16, 1.5, &tuned), MoeKernel::FewRow);
        let plain = Config { label: "sorted_quarters16".into(), values: vec![16] };
        assert!(MoeSwitch::from_tuned(&plain, &knobs).is_none());
    }
}