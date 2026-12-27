// SPDX-License-Identifier: Apache-2.0

//! Task F07 (H, line numbers at `4c1df10`): `layers.rs:836–960` (per sequence: the state, the short
//! conv, the delta rule, the state written back and recorded; the outputs concatenated).
//!
//! Replace the stub body with the moved lines (unchanged but for the seam types). Accept: `cargo
//! test -p konyok-exec --test tiny_diff -- qwen35`.

use crate::eager::cx::Pass;
use crate::eager::lightops::OpsMode;
use crate::f::kv_q8::{cat_rows, zeros_shared};
use crate::f::shared::RowTap;
use crate::seams::GdnParts;
use burn::tensor::Tensor;
use konyok_core::{Error, Result};
use konyok_gdn::{GdnGates, GdnInputs};
use konyok_ops::profile::Op;

impl GdnParts {
    /// The mixer between the projections and the gated norm: `o` as `[T·Gv, d]`.
    pub fn mix(
        &self,
        qkv: &Tensor<2>,
        alpha: &Tensor<2>,
        beta: &Tensor<2>,
        pass: &mut Pass<'_, '_>,
        slot: usize,
        tap: RowTap<'_>,
    ) -> Result<Tensor<2>> {
        let sh = self.shape;
        let (d, nk, nv) = (sh.d_state, sh.n_k_heads, sh.n_v_heads);
        let channels = sh.conv_channels();
        let d_inner = nv * d;
        let device = qkv.device();
        let mut convs = Vec::new();

        let mut outs = Vec::with_capacity(pass.seqs.len());
        let fresh = || {
            (
                zeros_shared([sh.d_conv - 1, channels], &device),
                zeros_shared([nv, d, d], &device),
            )
        };
        for (i, s) in pass.seqs.iter().enumerate() {
            let n = s.rows.len();
            let rows = s.rows.clone();
            let held = self.checked_state(pass.recurrent(i, slot)?, slot)?;
            let (window, state) = held.unwrap_or_else(fresh);
            let xs2 = qkv.clone().slice([rows.clone(), 0..channels]);
            let conv_qkv = match pass.ops.mode {
                OpsMode::Tensor if !pass.tapping => {
                    konyok_ops::profile::time(Op::Conv, &device, || {
                        self.conv.0.forward_qkv(
                            xs2.clone(),
                            window.clone(),
                            self.conv_w.clone(),
                            [nk, nv, d],
                            self.eps,
                            &pass.kctx,
                        )
                    })?
                }
                _ => None,
            };
            let (prepped, new_window, conv_out) = if let Some((q, k, v, nw)) = conv_qkv {
                (
                    Some((q, k, v)),
                    nw.reshape([1, sh.d_conv - 1, channels]),
                    None,
                )
            } else {
                let xs = xs2.reshape([1, n, channels]);
                let (conv_out, new_window) = konyok_ops::profile::time(Op::Conv, &device, || {
                    self.conv.0.forward(
                        xs,
                        window.reshape([1, sh.d_conv - 1, channels]),
                        self.conv_w.clone(),
                        &pass.kctx,
                    )
                })?;
                let conv_out = conv_out.reshape([n, channels]);
                let prepped = match pass.ops.mode {
                    OpsMode::Tensor if !pass.tapping => {
                        konyok_ops::profile::time(Op::Norm, &device, || {
                            konyok_ops::tensor::gdn_qkv(&conv_out, nk, nv, d, f64::from(self.eps))
                        })?
                    }
                    _ => None,
                };
                (prepped, new_window, Some(conv_out))
            };
            let (q, k, v) = match prepped {
                Some((q, k, v)) => (
                    q.reshape([1, n, nk, d]),
                    k.reshape([1, n, nk, d]),
                    v.reshape([1, n, nv, d]),
                ),
                None => {
                    let conv_out = conv_out
                        .ok_or_else(|| Error::Internal("gdn: fused conv without q/k/v".into()))?;
                    let conv_out = pass.ops.silu(conv_out)?;
                    if pass.tapping {
                        convs.push(conv_out.clone());
                    }
                    let qk = conv_out
                        .clone()
                        .narrow(1, 0, 2 * nk * d)
                        .reshape([n * 2 * nk, d]);
                    let qk = pass.ops.l2_norm(qk, d, self.eps)?.reshape([n, 2 * nk, d]);
                    let q = qk.clone().narrow(1, 0, nk).reshape([1, n, nk, d]);
                    let k = qk.narrow(1, nk, nk).reshape([1, n, nk, d]);
                    let v = conv_out
                        .narrow(1, 2 * nk * d, d_inner)
                        .reshape([1, n, nv, d]);
                    (q, k, v)
                }
            };
            let gates = GdnGates::Raw {
                alpha: alpha
                    .clone()
                    .slice([rows.clone(), 0..nv])
                    .reshape([1, n, nv]),
                beta: beta.clone().slice([rows, 0..nv]).reshape([1, n, nv]),
                dt_bias: self.dt_bias.clone(),
                a: self.a.clone(),
            };
            let (o, new_state) = konyok_ops::profile::time(Op::Gdn, &device, || {
                self.gdn.0.forward(
                    &sh,
                    GdnInputs {
                        q,
                        k,
                        v,
                        gates,
                        state: state.reshape([1, nv, d, d]),
                    },
                    &pass.kctx,
                )
            })?;
            let (new_window, new_state) = (
                new_window.reshape([sh.d_conv - 1, channels]),
                new_state.reshape([nv, d, d]),
            );
            pass.set_recurrent(i, slot, (new_window, new_state))?;
            outs.push(o.reshape([n * nv, d]));
        }
        if pass.tapping {
            tap("conv_output_silu", &Tensor::cat(convs, 0))?;
        }
        cat_rows(outs)
    }
}
