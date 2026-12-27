// SPDX-License-Identifier: Apache-2.0

//! Task GM8 (H), konyok-m2b §5: the device side of gemma4's MoE (Metal MSL kernels of
//! `konyok_quant::cube::moe`), ← `g4:lib.rs:388–459` (`DevMoeParts`, `DevGateUp`,
//! `moe_reference_forced`, `dev_moe`) and `1044–1118` (`moe_device`, on `seams::GegluMoeParts`)
//! at `4c1df10`. Not a kernel file; on a CPU `dev_moe` answers `None`. Accept: `cargo build -p
//! konyok-exec --features konyok-backend/metal && cargo test -p konyok-exec --features konyok-backend/cube-cpu
//! --test f_g4 -- geglu_moe_dev`.

#[allow(unused_imports, reason = "the cube path only")]
use crate::f::expert_rows::{ExpertMatrix, Experts, GateUp};
use crate::seams::GegluMoeParts;
#[allow(unused_imports, reason = "the cube path only")]
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::Result;

konyok_backend::with_cube! {
    /// The router as a device matrix, the expert banks uploaded once, the per-expert output scales.
    pub struct DevMoeParts {
        /// `[n_embd, n_expert]` (the router transposed).
        pub router_t: Tensor<2>,
        /// `[1, n_embd]`: `router_scale / √n_embd`.
        pub router_scale: Tensor<2>,
        pub gate_up: DevGateUp,
        pub down: konyok_quant::cube::moe::DeviceBank,
        /// `[n_expert]`.
        pub down_scale: Tensor<1>,
    }
    #[allow(missing_debug_implementations, clippy::large_enum_variant, reason = "built once per layer")]
    pub enum DevGateUp {
        Merged(konyok_quant::cube::moe::DeviceBank),
        Split { gate: konyok_quant::cube::moe::DeviceBank, up: konyok_quant::cube::moe::DeviceBank },
    }
    impl std::fmt::Debug for DevMoeParts {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("DevMoeParts")
        }
    }
    pub type DevMoe = Option<DevMoeParts>;
}
konyok_backend::without_cube! {
    pub type DevMoe = ();
}

/// `KONYOK_MOE=ref`: the host experts even where the device kernels run.
pub fn moe_reference_forced() -> bool {
    konyok_ops::knobs::run::get().moe_ref
}

konyok_backend::with_cube! {
    /// Uploads a MoE block's router and experts when the MoE kernels run on `device`.
    pub fn dev_moe(
        router: &[f32],
        router_scale: &[f32],
        experts: &Experts,
        device: &Device,
    ) -> Result<DevMoe> {
        use konyok_quant::cube::moe::{DeviceBank, runs_here};
        if moe_reference_forced() || !runs_here(&Tensor::<2>::zeros([1, 1], device)) {
            return Ok(None);
        }
        let e = experts.n_embd;
        let n_exp = experts.n_expert();
        let up = |m: &ExpertMatrix| -> Result<Option<DeviceBank>> {
            DeviceBank::upload(m.format, m.bytes(), m.n_expert, m.rows, m.cols, device)
        };
        let gate_up = match &experts.gate_up {
            GateUp::Merged(m) => match up(m)? {
                Some(b) => DevGateUp::Merged(b),
                None => return Ok(None),
            },
            GateUp::Split { gate, up: u } => match (up(gate)?, up(u)?) {
                (Some(g), Some(u)) => DevGateUp::Split { gate: g, up: u },
                _ => return Ok(None),
            },
        };
        let Some(down) = up(&experts.down)? else { return Ok(None) };
        let router_t = Tensor::<2>::from_data(TensorData::new(router.to_vec(), [n_exp, e]), device).transpose();
        Ok(Some(DevMoeParts {
            router_t,
            router_scale: Tensor::from_data(TensorData::new(router_scale.to_vec(), [1, e]), device),
            gate_up,
            down,
            down_scale: Tensor::from_data(TensorData::new(experts.down_scale.clone(), [n_exp]), device),
        }))
    }
}
konyok_backend::without_cube! {
    pub fn dev_moe(_router: &[f32], _router_scale: &[f32], _experts: &Experts, _device: &Device) -> Result<DevMoe> {
        Ok(())
    }
}

konyok_backend::with_cube! {
    /// The MoE branch on Metal (`konyok_quant::cube::moe`): router matmul and softmax top-k on the
    /// device; decode (≤ `GEMV_MAX_TOKENS` tokens) as GEMV-ids over the banks, prefill as
    /// grouped GEMM-ids over the rows bucketed by expert on the device; GeGLU, the per-expert
    /// down scale and the weighted sum (slot order) on the device. `None`: not on this device.
    pub fn moe_device(a: &Tensor<2>, m: &GegluMoeParts) -> Result<Option<Tensor<2>>> {
        use konyok_quant::cube::moe as cm;
        let Some(d) = &m.dev else { return Ok(None) };
        let [t, e] = a.dims();
        let k = m.experts.n_used;
        let ff = m.experts.n_ff;
        let n_exp = m.experts.n_expert();
        let ms = a.clone().powf_scalar(2.0).mean_dim(1);
        let xr = a.clone() * (ms + m.eps).sqrt().recip() * d.router_scale.clone();
        let logits = xr.matmul(d.router_t.clone());
        let Some(route) = cm::route(&logits, k, true, 0.0)? else { return Ok(None) };
        let xin = m.pre_norm_2.forward(a.clone())?;
        let geglu = |gu: Tensor<2>| -> Tensor<2> {
            let [z, _] = gu.dims();
            let g = gu.clone().slice([0..z, 0..ff]);
            let u = gu.slice([0..z, ff..2 * ff]);
            konyok_ops::tensor::gelu_tanh(g) * u
        };
        let ids = route.ids.clone().reshape([t * k]);
        let w = route.weights.clone() * d.down_scale.clone().select(0, ids.clone()).reshape([t, k]);
        let rw = cm::Route { ids: route.ids.clone(), weights: w.clone(), k };
        let out = if t <= konyok_quant::cube::kq::GEMV_MAX_TOKENS {
            let mid = match &d.gate_up {
                DevGateUp::Merged(gu) => cm::gemv_id_glu_merged(gu, &xin, &route.ids, k, cm::GluAct::GeluTanh)?,
                DevGateUp::Split { gate, up } => {
                    let g = cm::gemv_id(gate, None, &xin, &route.ids, k)?;
                    let u = cm::gemv_id(up, None, &xin, &route.ids, k)?;
                    konyok_ops::tensor::gelu_tanh(g) * u
                }
            };
            match cm::down_combine(&d.down, &mid, &rw, None)? {
                Some(o) => o,
                None => cm::combine(&cm::gemv_id(&d.down, None, &mid, &route.ids, 1)?, &w, None)?,
            }
        } else {
            let b = cm::device_buckets(&route, n_exp)?;
            let rows = match &d.gate_up {
                DevGateUp::Merged(_) => 2 * ff,
                DevGateUp::Split { .. } => ff,
            };
            let inp = match cm::gemm_id_gather_dev(&xin, &b, rows)? {
                Some(i) => i,
                None => cm::gemm_id_prepare_dev(&xin.clone().select(0, b.xrows.clone()), &b, rows)?,
            };
            let inp2 = match &d.gate_up {
                DevGateUp::Merged(gu) => {
                    let gu = cm::gemm_id(gu, &inp)?;
                    match cm::glu_merged_half_dev(&gu, &b, e, cm::GluAct::GeluTanh)? {
                        Some(i) => i,
                        None => cm::gemm_id_prepare_dev(&geglu(gu), &b, e)?,
                    }
                }
                DevGateUp::Split { gate, up } => {
                    let (g, u) = cm::gemm_id_pair(gate, up, &inp)?;
                    cm::gemm_id_prepare_dev(&(konyok_ops::tensor::gelu_tanh(g) * u), &b, e)?
                }
            };
            let yg = cm::gemm_id(&d.down, &inp2)?;
            cm::combine_gathered(&yg, &b.inv, &w, None)?
        };
        Ok(Some(m.post_norm_2.forward(out)?))
    }
}
konyok_backend::without_cube! {
    /// The MoE branch on the device (`None`: not on this device).
    pub fn moe_device(_a: &Tensor<2>, _m: &GegluMoeParts) -> Result<Option<Tensor<2>>> {
        Ok(None)
    }
}
