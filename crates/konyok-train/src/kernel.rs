// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_autodiff`: the training-time matmul through a *frozen* (possibly quantised) weight.
//!
//! The weight is decoded to a dense f32 `[rows, cols]` constant on the activation's device and
//! multiplied with burn ops, so the output carries the autodiff graph back to the input: adapters
//! *before* this site get exact gradients (`dx = dy · W`) and `W` itself never requires grad. This
//! is the "dequantise under autodiff" path of ARCHITECTURE.md §9.2 — correct on every backend; the
//! fused quantised backward (`matmul_input_grad` on a CubeCL kernel with a handwritten `Autodiff`
//! impl) is the M3 speed path for bonsai.
//!
//! Selection: it reports no priority and reproduces no numerics profile, so `konyok_ops::select` never
//! picks it on its own; a model built for training forces it (`LinearFactory::with_force(Some(
//! QMatmulAutodiff::ID))`). Its numerics are burn's f32 matmul (no ggml rounding emulation).
//!
//! Cost: the dense weight is decoded from the host bytes on every call and, under autodiff, kept
//! alive by the graph until backward (the input gradient needs it). Fine for the tiny test models
//! and Laya-sized heads; bonsai needs the fused path or gradient checkpointing (see the crate's
//! gaps in ARCHITECTURE.md §9.2).

use burn::tensor::{Tensor, TensorData};
use konyok_core::{Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin};
use konyok_quant::dense::{check_input, check_output_grad, decode_dense};
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat};

/// The training matmul kernel (see the module docs).
#[derive(Debug)]
pub struct QMatmulAutodiff;

impl QMatmulAutodiff {
    /// The plugin id, for `LinearFactory::with_force`.
    pub const ID: &'static str = "qmatmul_autodiff";
}

impl Plugin for QMatmulAutodiff {
    fn id(&self) -> &'static str {
        Self::ID
    }
    fn description(&self) -> &'static str {
        "training: dequantise to a dense f32 constant + device matmul, so gradients flow to the input (forced only)"
    }
}

impl KernelPlugin for QMatmulAutodiff {
    /// Never auto-selected: serving keeps the profile-reproducing kernels.
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        None
    }
    fn reproduces(&self, _profile: NumericsProfile) -> bool {
        false
    }
}

/// Decode `w` into a dense row-major `[rows, cols]` f32 vector (validated sizes).
pub fn dense_weight(w: &QWeight) -> Result<Vec<f32>> {
    decode_dense(w)
}

/// The dense weight as a graph constant on `device` (autodiff-enabled when `device` is, never
/// requiring grad).
fn dense_tensor(w: &QWeight, device: &burn::tensor::Device) -> Result<Tensor<2>> {
    let v = dense_weight(w)?;
    Ok(Tensor::<2>::from_data(
        TensorData::new(v, [w.rows, w.cols]),
        device,
    ))
}

impl QMatmulKernel for QMatmulAutodiff {
    /// Every format with a reference decoder.
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        let mut out = vec![0.0f32; format.block_elems()];
        let blk = vec![0u8; format.block_bytes()];
        format.block_elems() > 0 && format.decode_block(&blk, &mut out).is_ok()
    }

    fn input_differentiable(&self) -> bool {
        true
    }

    fn matmul(&self, w: &QWeight, x: Tensor<2>, _ctx: &KernelCtx) -> Result<Tensor<2>> {
        check_input(w, &x)?;
        let wt = dense_tensor(w, &x.device())?;
        Ok(x.matmul(wt.transpose()))
    }

    fn matmul_input_grad(&self, w: &QWeight, dy: Tensor<2>, _ctx: &KernelCtx) -> Result<Tensor<2>> {
        check_output_grad(w, &dy)?;
        let wt = dense_tensor(w, &dy.device())?;
        Ok(dy.matmul(wt))
    }
}

register!(QMatmulRegistry, QMatmulAutodiff);
