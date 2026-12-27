// SPDX-License-Identifier: Apache-2.0

//! `attn_burn`: attention through burn's `module::attention` op on any backend.
//!
//! GQA is expanded (`repeat_kv`), the [`MaskSpec`] is materialised as a bool tensor
//! ([`crate::mask::dense_mask`]) unless it hides no key from any query (the result is the same and
//! burn's attention is faster without a mask), and burn's NaN-safe softmax already returns zeros for queries with
//! no visible key. Composed of differentiable burn ops on Flex, so this is also the training path
//! (LoRA on Laya). O(seq_q·seq_k) memory for the mask and scores — the CubeCL flash kernel replaces it
//! on GPU devices.

use crate::mask::dense_mask;
use crate::{AttentionKernel, AttnInputs, AttnParams, MaskSpec, validate_inputs};
use burn::tensor::Tensor;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use konyok_core::{Plugin, Result};
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_REFERENCE};
use konyok_ops::numerics::NumericsProfile;

/// Expand `[b, n_kv, s, d]` to `[b, n_kv·group, s, d]` (kv head `h / group` for query head `h`).
pub fn repeat_kv(x: Tensor<4>, group: usize) -> Tensor<4> {
    if group == 1 {
        return x;
    }
    let [b, hk, s, d] = x.dims();
    x.unsqueeze_dim::<5>(2)
        .expand([b, hk, group, s, d])
        .reshape([b, hk * group, s, d])
}

/// burn-op attention (see the module docs).
#[derive(Debug, Clone, Copy)]
pub struct BurnAttention;

impl Plugin for BurnAttention {
    fn id(&self) -> &'static str {
        "attn_burn"
    }
    fn description(&self) -> &'static str {
        "burn module::attention with a materialised mask (any backend, differentiable)"
    }
}

impl KernelPlugin for BurnAttention {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE + 10)
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile != NumericsProfile::GgmlCpu
    }
}

impl AttentionKernel for BurnAttention {
    fn supports(&self, _params: &AttnParams, _mask: &MaskSpec) -> bool {
        true
    }

    fn forward(
        &self,
        params: &AttnParams,
        mask: &MaskSpec,
        inputs: AttnInputs,
        _ctx: &KernelCtx,
    ) -> Result<Tensor<4>> {
        let s = validate_inputs(params, mask, &inputs)?;
        let group = params.group();
        let k = repeat_kv(inputs.k, group);
        let v = repeat_kv(inputs.v, group);
        let device = inputs.q.device();
        let hides_nothing = (0..s.batch).all(|b| {
            (0..s.seq_q).all(|i| mask.key_range(b, s.q_offset + i, s.seq_k) == (0, s.seq_k))
        });
        let m = (!hides_nothing).then(|| {
            let (m, _) = dense_mask(mask, s.batch, s.seq_q, s.seq_k, s.q_offset, &device);
            m.expand([s.batch, s.n_head, s.seq_q, s.seq_k])
        });
        let options = AttentionModuleOptions {
            scale: Some(f64::from(params.scale)),
            softcap: None,
            is_causal: false,
        };
        Ok(attention(inputs.q, k, v, m, None, options))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::ReferenceAttention;
    use crate::testutil::*;

    #[test]
    fn matches_reference_with_gqa_and_masks() {
        let p = AttnParams {
            n_head: 6,
            n_head_kv: 2,
            head_dim: 16,
            scale: 0.25,
        };
        let ctx = KernelCtx {
            caps: Default::default(),
            numerics: NumericsProfile::F32,
        };
        for (mask, sq, sk, off) in [
            (MaskSpec::causal(), 5, 9, 4),
            (
                MaskSpec::modernbert_local(4).with_key_lengths(vec![7, 3]),
                9,
                9,
                0,
            ),
            (
                MaskSpec::bidirectional().with_key_lengths(vec![0, 9]),
                9,
                9,
                0,
            ),
        ] {
            let inp = AttnInputs {
                q: t4(data(2 * 6 * sq * 16, 1), [2, 6, sq, 16]),
                k: t4(data(2 * 2 * sk * 16, 2), [2, 2, sk, 16]),
                v: t4(data(2 * 2 * sk * 16, 3), [2, 2, sk, 16]),
                q_offset: off,
            };
            let want = konyok_ops::tensor::to_host(
                ReferenceAttention
                    .forward(&p, &mask, inp.clone(), &ctx)
                    .unwrap(),
            )
            .unwrap();
            let got =
                konyok_ops::tensor::to_host(BurnAttention.forward(&p, &mask, inp, &ctx).unwrap())
                    .unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "{mask:?}: {g} vs {w}");
            }
        }
    }
}
