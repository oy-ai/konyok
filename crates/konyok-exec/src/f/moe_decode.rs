// SPDX-License-Identifier: Apache-2.0

//! Task F11 (H, line numbers at `4c1df10`): `moe.rs:222–272` (`MoeFfn::forward_decode`, both cfg
//! arms).
//!
//! Replace the stub body with the moved lines (unchanged but for the seam types). Accept: `cargo
//! test -p konyok-exec --test tiny_diff -- qwen35moe`.

use crate::eager::cx::Pass;
use crate::seams::MoeParts;
use burn::tensor::Tensor;
use konyok_core::Result;

impl MoeParts {
    konyok_backend::with_cube! {
        /// `moe.rs::MoeFfn::forward_decode`: `None` = not this call.
        ///
        /// Decode on Metal (≤ `GEMV_MAX_TOKENS` tokens, no tap): route, the fused up + gate +
        /// SwiGLU GEMV-id, the shared expert's up + gate + SwiGLU, and ONE launch for every down
        /// GEMV with the weighting, the sum and the gated shared expert.
        pub fn forward_decode(
            &self,
            x: &Tensor<2>,
            logits: &Tensor<2>,
            g_logit: Option<&Tensor<2>>,
            pass: &mut Pass<'_, '_>,
            _tap: &mut dyn FnMut(&str, &Tensor<2>) -> Result<()>,
        ) -> Result<Option<Tensor<2>>> {
            use konyok_core::Error;
            use konyok_graph::{Linear, MemoKey};
            use konyok_quant::cube::moe;
            let [t, _] = x.dims();
            if pass.tapping || t > konyok_quant::cube::kq::GEMV_MAX_TOKENS || pass.adapters.iter().any(|s| !s.rows.is_empty()) {
                return Ok(None);
            }
            let (Some(up), Some(gate), Some(down)) = (&self.up.dev, &self.gate.dev, &self.down.dev) else {
                return Ok(None);
            };
            let dev = x.device();
            let Some(route) = konyok_ops::profile::time(konyok_ops::profile::Op::Other, &dev, || {
                moe::route(logits, self.n_used, self.norm_w, self.w_scale)
            })?
            else {
                return Ok(None);
            };
            let shared_mid = match &self.shared {
                Some((ffn, _)) => {
                    let mid = match Linear::forward_swiglu(&ffn.up, &ffn.gate, x.clone(), pass.adapters)? {
                        Some(m) => m,
                        None => {
                            let ups = ffn.up.forward(x.clone(), pass.adapters, pass.memo, MemoKey::new(usize::MAX - 1, "moe_sh"))?;
                            let gts = ffn.gate.forward(x.clone(), pass.adapters, pass.memo, MemoKey::new(usize::MAX - 1, "moe_sh"))?;
                            pass.ops.swiglu(gts, ups)?
                        }
                    };
                    Some(mid)
                }
                None => None,
            };
            let mid = konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemv_id(up, Some(gate), x, &route.ids, self.n_used))?;
            let sh = match (&self.shared, &shared_mid, g_logit) {
                (Some((ffn, _)), Some(m), Some(g)) => Some(moe::SharedDown { weight: ffn.down.weight(), mid: m, gate: g }),
                (None, _, _) => None,
                _ => return Err(Error::Internal("moe: shared expert pieces".into())),
            };
            konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::down_combine(down, &mid, &route, sh))
        }
    }
    konyok_backend::without_cube! {
        /// `moe.rs::MoeFfn::forward_decode`: `None` = not this call.
        pub fn forward_decode(
            &self,
            _x: &Tensor<2>,
            _logits: &Tensor<2>,
            _g_logit: Option<&Tensor<2>>,
            _pass: &mut Pass<'_, '_>,
            _tap: &mut dyn FnMut(&str, &Tensor<2>) -> Result<()>,
        ) -> Result<Option<Tensor<2>>> {
            Ok(None)
        }
    }
}
