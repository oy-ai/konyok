// SPDX-License-Identifier: Apache-2.0

//! Task F08 (H, line numbers at `4c1df10`): `layers.rs:961–1006` (`silu(z) · rms_norm(o)`, the
//! Hadamard epilogue, `ssm_out`).
//!
//! Replace the stub body with the moved lines (unchanged but for the seam types). Accept: `cargo
//! test -p konyok-exec --test tiny_diff -- qwen35`.

use crate::eager::cx::Pass;
use crate::eager::lightops::OpsMode;
use crate::f::shared::{RowTap, prologue};
use crate::seams::GdnParts;
use burn::tensor::Tensor;
use konyok_core::Result;
use konyok_graph::MemoKey;
use konyok_ops::profile::Op;

impl GdnParts {
    /// The gated norm and `ssm_out` of `o` (`[T·Gv, d]`) with gate `z` (`[T, Gv·d]`).
    pub fn out(
        &self,
        o: Tensor<2>,
        z: Tensor<2>,
        pass: &mut Pass<'_, '_>,
        slot: usize,
        tap: RowTap<'_>,
    ) -> Result<Tensor<2>> {
        let [t, _] = z.dims();
        let d = self.shape.d_state;
        let nv = self.shape.n_v_heads;
        let d_inner = nv * d;
        let device = o.device();
        let out_key = MemoKey::new(slot, "ssm_out_in");
        let z = z.reshape([t * nv, d]);
        let fused = match self
            .ssm_out
            .device_hadamard_for(t, pass.adapters)
            .filter(|_| prologue(pass))
        {
            Some(h) => konyok_ops::profile::time(Op::Norm, &device, || {
                konyok_ops::tensor::norm_gated_hadamard(
                    &o.clone().reshape([t, d_inner]),
                    &self.ssm_norm.tensor,
                    &z.clone().reshape([t, d_inner]),
                    f64::from(self.eps),
                    &h,
                )
            })?,
            None => None,
        };
        let y = match (fused, pass.ops.mode) {
            (Some((y, xt)), _) => {
                self.ssm_out.memoize_input(pass.memo, out_key, xt)?;
                y.reshape([t * nv, d])
            }
            (None, OpsMode::Tensor) => konyok_ops::profile::time(Op::Norm, &device, || {
                konyok_ops::tensor::rms_norm_gated(
                    o,
                    self.ssm_norm.tensor.clone(),
                    z,
                    f64::from(self.eps),
                )
            })?,
            (None, OpsMode::Ggml) => {
                let normed = pass.ops.rms_norm(o, &self.ssm_norm, self.eps)?;
                pass.ops.swiglu(z, normed)?
            }
        }
        .reshape([t, d_inner]);
        tap("final_output", &y)?;
        self.ssm_out.forward(y, pass.adapters, pass.memo, out_key)
    }
}
