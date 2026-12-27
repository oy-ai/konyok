// SPDX-License-Identifier: Apache-2.0

//! Task F09 (H, line numbers at `4c1df10`): `layers.rs:1009–1122` (`GdnBlock::decode_fused`).
//!
//! Replace the stub body with the moved lines (unchanged but for the seam types). Accept: `cargo
//! test -p konyok-exec --test tiny_diff -- qwen35`.

use crate::eager::cx::{Pass, Recurrent};
use crate::eager::lightops::OpsMode;
use crate::f::kv_q8::cat_rows;
use crate::f::shared::prologue;
use crate::seams::{GateSrc, GdnParts};
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_gdn::{DecodeGates, GdnDecodeInputs};
use konyok_graph::MemoKey;
use konyok_ops::profile::Op;

impl GdnParts {
    /// The conv window and recurrent state `held` by cache slot `slot`, checked against the
    /// block's shape; `None` for a fresh sequence.
    pub(crate) fn checked_state(
        &self,
        held: Option<Recurrent>,
        slot: usize,
    ) -> Result<Option<Recurrent>> {
        let window_dims = [self.shape.d_conv - 1, self.shape.conv_channels()];
        let state_dims = [self.shape.n_v_heads, self.shape.d_state, self.shape.d_state];
        let Some((window, state)) = held else {
            return Ok(None);
        };
        if window.dims() != window_dims || state.dims() != state_dims {
            return Err(Error::Internal(format!(
                "gdn slot {slot}: cached state {:?} / {:?}",
                window.dims(),
                state.dims()
            )));
        }
        Ok(Some((window, state)))
    }

    /// `layers.rs::GdnBlock::decode_fused`: `None` = declined (compose instead).
    pub fn decode_fused(
        &self,
        qkv: &Tensor<2>,
        z: &Tensor<2>,
        gates: GateSrc<'_>,
        pass: &mut Pass<'_, '_>,
        slot: usize,
    ) -> Result<Option<Tensor<2>>> {
        const CUBE_CONV: &str = "short_conv_cube";
        if pass.ops.mode != OpsMode::Tensor
            || pass.tapping
            || self.conv.0.id() != CUBE_CONV
            || pass.seqs.is_empty()
            || pass.seqs.iter().any(|s| s.rows.len() != 1)
        {
            return Ok(None);
        }
        let sh = self.shape;
        let (d, nv) = (sh.d_state, sh.n_v_heads);
        let channels = sh.conv_channels();
        let device = qkv.device();
        let mut ys = Vec::with_capacity(pass.seqs.len());
        let mut xts = Vec::with_capacity(pass.seqs.len());
        let out_hadamard = match self.ssm_out.device_hadamard().filter(|_| prologue(pass)) {
            Some(h) if pass.seqs.len() == 1 => Some(konyok_gdn::GdnOutHadamard {
                signs: h.signs,
                block: h.block,
                perm: h.perm,
                slot,
            }),
            _ => None,
        };
        let fresh = || {
            (
                Tensor::zeros([sh.d_conv - 1, channels], &device),
                Tensor::zeros([nv, d, d], &device),
            )
        };
        for (i, s) in pass.seqs.iter().enumerate() {
            let r = s.rows.start;
            let held = self.checked_state(pass.recurrent(i, slot)?, slot)?;
            let (window, state) = held.unwrap_or_else(fresh);
            let inputs = GdnDecodeInputs {
                qkv: qkv.clone().slice([r..r + 1, 0..channels]),
                window,
                conv_w: self.conv_w.clone(),
                z: z.clone().slice([r..r + 1, 0..nv * d]),
                gates: match gates {
                    GateSrc::Raw(alpha, beta) => DecodeGates::Raw {
                        alpha: alpha.clone().slice([r..r + 1, 0..nv]),
                        beta: beta.clone().slice([r..r + 1, 0..nv]),
                    },
                    GateSrc::Gemv(g) => {
                        let mut g = g.clone();
                        if pass.seqs.len() > 1 {
                            g.x = g.x.slice([r..r + 1, 0..g.k]);
                        }
                        DecodeGates::Gemv(g)
                    }
                },
                dt_bias: self.dt_bias.clone(),
                a: self.a.clone(),
                state,
                norm_w: self.ssm_norm.tensor.clone(),
                l2_eps: self.eps,
                norm_eps: self.eps,
                out_hadamard: out_hadamard.clone(),
            };
            let out = konyok_ops::profile::time(Op::Gdn, &device, || {
                self.gdn.0.decode_fused(&sh, &inputs, &pass.kctx)
            })?;
            let Some((y, new_window, new_state, xt)) = out else {
                if i == 0 {
                    return Ok(None);
                }
                return Err(Error::Internal(format!(
                    "gdn slot {slot}: the fused decode declined sequence {i} after sequence 0"
                )));
            };
            pass.set_recurrent(i, slot, (new_window, new_state))?;
            ys.push(y);
            if let Some(xt) = xt {
                xts.push(xt);
            }
        }
        if out_hadamard.is_some() && xts.len() == 1 && ys.len() == 1 {
            let key = MemoKey::new(slot, "ssm_out_in");
            if let Some(xt) = xts.pop() {
                self.ssm_out.memoize_input(pass.memo, key, xt)?;
            }
        }
        Ok(Some(cat_rows(ys)?))
    }
}
