// SPDX-License-Identifier: Apache-2.0

//! Task F12 (H, line numbers at `4c1df10`): `moe.rs:273–372` (`MoeFfn::forward_device`, both cfg
//! arms), on `seams::MoeParts`: the cited lines unchanged but for the seam types (`self` is the
//! seam, the expert banks are `Arc<ExpertBank>`, `pass` the eager pass, `tap` the root's tap
//! closure). `None`: not on this device. Accept: `cargo test -p konyok-exec --test tiny_diff --
//! qwen35moe`.

use crate::eager::cx::Pass;
use crate::seams::MoeParts;
use burn::tensor::Tensor;
use konyok_core::Result;

impl MoeParts {
    konyok_backend::with_cube! {
        /// `moe.rs::MoeFfn::forward_device`: `None` = not on this device.
        pub fn forward_device(
            &self,
            x: &Tensor<2>,
            logits: &Tensor<2>,
            shared: Option<&(Tensor<2>, Tensor<2>)>,
            pass: &mut Pass<'_, '_>,
            tap: &mut dyn FnMut(&str, &Tensor<2>) -> Result<()>,
        ) -> Result<Option<Tensor<2>>> {
            use burn::tensor::{Int, TensorData};
            use konyok_core::Error;
            use konyok_quant::cube::moe;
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
            tap("ffn_moe_weights_norm", &route.weights)?;
            let [t, _] = x.dims();
            let k = self.n_used;
            let y = if t <= konyok_quant::cube::kq::GEMV_MAX_TOKENS {
                let mid = konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemv_id(up, Some(gate), x, &route.ids, k))?;
                tap("ffn_moe_swiglu", &mid)?;
                konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemv_id(down, None, &mid, &route.ids, 1))?
            } else if konyok_ops::knobs::run::get().moe_hostmap {
                let ids: Vec<i32> = route
                    .ids
                    .clone()
                    .into_data()
                    .try_into_vec::<i32>()
                    .map_err(|e| Error::Internal(format!("moe ids: {e:?}")))?;
                let b = moe::Buckets::of(&ids, self.up.n_expert)?;
                let n = b.perm.len();
                let rows_of_x: Vec<i32> = b.perm.iter().map(|&z| z / k as i32).collect();
                let sel = Tensor::<1, Int>::from_data(TensorData::new(rows_of_x, [n]), &dev);
                let xg = x.clone().select(0, sel);
                let inp = moe::gemm_id_prepare(&xg, &b, up.rows)?;
                let gu = konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemm_id(up, &inp))?;
                let gg = konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemm_id(gate, &inp))?;
                let mid = konyok_ops::tensor::swiglu(gg, gu);
                let inp2 = moe::gemm_id_prepare(&mid, &b, down.rows)?;
                let yg = konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemm_id(down, &inp2))?;
                let mut inv = vec![0i32; n];
                for (i, &z) in b.perm.iter().enumerate() {
                    inv[z as usize] = i as i32;
                }
                let inv = Tensor::<1, Int>::from_data(TensorData::new(inv, [n]), &dev);
                yg.select(0, inv)
            } else {
                let b = konyok_ops::profile::time(konyok_ops::profile::Op::Other, &dev, || moe::device_buckets(&route, self.up.n_expert))?;
                let inp = match moe::gemm_id_gather_dev(x, &b, up.rows)? {
                    Some(i) => i,
                    None => moe::gemm_id_prepare_dev(&x.clone().select(0, b.xrows.clone()), &b, up.rows)?,
                };
                let fused = if pass.tapping { None } else { konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemm_id_swiglu_pair(up, gate, &inp, &b))? };
                let inp2 = match fused {
                    Some(i) => i,
                    None => {
                        let (gu, gg) = konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemm_id_pair(up, gate, &inp))?;
                        match moe::gemm_id_swiglu_dev(&gg, &gu, &b, down.rows)? {
                            Some(i) => i,
                            None => moe::gemm_id_prepare_dev(&konyok_ops::tensor::swiglu(gg, gu), &b, down.rows)?,
                        }
                    }
                };
                let yg = konyok_ops::profile::time(konyok_ops::profile::Op::Matmul, &dev, || moe::gemm_id(down, &inp2))?;
                if !pass.tapping {
                    let out = konyok_ops::profile::time(konyok_ops::profile::Op::Other, &dev, || {
                        moe::combine_gathered(&yg, &b.inv, &route.weights, shared.map(|(s, g)| (s, g)))
                    })?;
                    return Ok(Some(out));
                }
                yg.select(0, b.inv.clone())
            };
            tap("ffn_moe_down", &y)?;
            let out = konyok_ops::profile::time(konyok_ops::profile::Op::Other, &dev, || {
                moe::combine(&y, &route.weights, shared.map(|(s, g)| (s, g)))
            })?;
            Ok(Some(out))
        }
    }
    konyok_backend::without_cube! {
        /// `moe.rs::MoeFfn::forward_device`: `None` = not on this device.
        pub fn forward_device(
            &self,
            _x: &Tensor<2>,
            _logits: &Tensor<2>,
            _shared: Option<&(Tensor<2>, Tensor<2>)>,
            _pass: &mut Pass<'_, '_>,
            _tap: &mut dyn FnMut(&str, &Tensor<2>) -> Result<()>,
        ) -> Result<Option<Tensor<2>>> {
            Ok(None)
        }
    }
}
