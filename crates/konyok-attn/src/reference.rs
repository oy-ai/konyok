// SPDX-License-Identifier: Apache-2.0

//! Reference attention: host, f64 accumulation, any [`MaskSpec`], GQA — the oracle of the family.
//!
//! `o[b,h,i] = Σ_j softmax_j(scale · q[b,h,i]·k[b,h/g,j]) · v[b,h/g,j]` over the keys the mask allows;
//! dot products, the softmax and the weighted sum run in f64 and are rounded once, so the reference
//! is the exactly-rounded result every kernel approximates (conformance tolerance 1e-5).

use crate::host_slices::{SliceAttention, SliceCall};
use crate::{AttnShape, MaskSpec};
use konyok_core::{Plugin, Result};
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_REFERENCE};
use konyok_ops::numerics::NumericsProfile;
use rayon::prelude::*;

/// Host attention on row-major slices with checked `shape` (see [`crate::validate`]).
pub fn attention_host(
    shape: &AttnShape,
    scale: f32,
    mask: &MaskSpec,
    q: &[f32],
    k: &[f32],
    v: &[f32],
) -> Result<Vec<f32>> {
    crate::check_host_lens(shape, q, k, v)?;
    let AttnShape {
        batch,
        n_head,
        n_head_kv,
        seq_q,
        seq_k,
        head_dim: d,
        q_offset,
    } = *shape;
    let group = n_head / n_head_kv;
    let mut out = vec![0.0f32; batch * n_head * seq_q * d];
    out.par_chunks_mut(d).enumerate().for_each(|(row, o)| {
        let i = row % seq_q;
        let h = (row / seq_q) % n_head;
        let b = row / (seq_q * n_head);
        let hk = h / group;
        let qr = &q[row * d..(row + 1) * d];
        let kv_base = (b * n_head_kv + hk) * seq_k;
        let (lo, hi) = mask.key_range(b, q_offset + i, seq_k);
        if lo >= hi {
            return;
        }
        let scores: Vec<f64> = (lo..hi)
            .map(|j| {
                let kr = &k[(kv_base + j) * d..(kv_base + j + 1) * d];
                let dot: f64 = qr
                    .iter()
                    .zip(kr)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                dot * f64::from(scale)
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f64 = w.iter().sum();
        let mut acc = vec![0.0f64; d];
        for (j, wj) in (lo..hi).zip(&w) {
            let vr = &v[(kv_base + j) * d..(kv_base + j + 1) * d];
            for (a, &x) in acc.iter_mut().zip(vr) {
                *a += wj * f64::from(x);
            }
        }
        for (oo, a) in o.iter_mut().zip(acc) {
            *oo = (a / sum) as f32;
        }
    });
    Ok(out)
}

/// The reference kernel plugin (`attn_reference`): downloads the inputs, runs [`attention_host`],
/// uploads the result to the query's device.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceAttention;

impl Plugin for ReferenceAttention {
    fn id(&self) -> &'static str {
        "attn_reference"
    }
    fn description(&self) -> &'static str {
        "host attention, f64 accumulation, any mask / GQA (oracle of the family)"
    }
}

impl KernelPlugin for ReferenceAttention {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE)
    }
    /// Exactly-rounded attention is not ggml CPU's rounding (`attn_ggml_cpu` is).
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile != NumericsProfile::GgmlCpu
    }
}

impl SliceAttention for ReferenceAttention {
    fn attend(&self, call: &SliceCall<'_>) -> Result<Vec<f32>> {
        attention_host(
            call.shape, call.scale, call.mask, call.query, call.key, call.value,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use crate::{AttentionKernel, AttnInputs, AttnParams};

    /// Causal: query 0 sees key 0 only, query 1 sees both with weights `e^0` and `e^1`.
    #[test]
    fn single_key_returns_its_value_and_masked_rows_are_zero() {
        let shape = AttnShape {
            batch: 1,
            n_head: 1,
            n_head_kv: 1,
            seq_q: 2,
            seq_k: 2,
            head_dim: 2,
            q_offset: 0,
        };
        let q = [1.0f32, 0.0, 0.0, 1.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [5.0f32, 6.0, 7.0, 8.0];
        let o = attention_host(&shape, 1.0, &MaskSpec::causal(), &q, &k, &v).unwrap();
        assert_eq!(&o[..2], &[5.0, 6.0]);
        let w1 = 1.0f64.exp() / (1.0 + 1.0f64.exp());
        assert!((f64::from(o[2]) - (5.0 * (1.0 - w1) + 7.0 * w1)).abs() < 1e-6);
        let pad = MaskSpec::bidirectional().with_key_lengths(vec![0]);
        assert_eq!(
            attention_host(&shape, 1.0, &pad, &q, &k, &v).unwrap(),
            vec![0.0; 4]
        );
        assert!(attention_host(&shape, 1.0, &pad, &q[..3], &k, &v).is_err());
    }

    #[test]
    fn kernel_validates_and_runs() {
        let p = AttnParams {
            n_head: 2,
            n_head_kv: 1,
            head_dim: 4,
            scale: 0.5,
        };
        let ctx = KernelCtx {
            caps: Default::default(),
            numerics: NumericsProfile::F32,
        };
        let inp = AttnInputs {
            q: t4(data(2 * 3 * 4, 1), [1, 2, 3, 4]),
            k: t4(data(5 * 4, 2), [1, 1, 5, 4]),
            v: t4(data(5 * 4, 3), [1, 1, 5, 4]),
            q_offset: 2,
        };
        let o = ReferenceAttention
            .forward(&p, &MaskSpec::causal(), inp.clone(), &ctx)
            .unwrap();
        assert_eq!(o.dims(), [1, 2, 3, 4]);
        let bad = AttnInputs { q_offset: 3, ..inp };
        assert!(
            ReferenceAttention
                .forward(&p, &MaskSpec::causal(), bad, &ctx)
                .is_err()
        );
    }
}
