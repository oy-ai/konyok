// SPDX-License-Identifier: Apache-2.0

//! Task GM10 (H), konyok-m2b §5: ← `g4:lib.rs:52–114` (`DecodedDense`) at `4c1df10`: any block
//! format decoded once to dense f32 + `qmatmul_dense`'s GEMM, decode rows from the stored blocks
//! (`expert_rows::ExpertMatrix`). Registered in `QMatmulRegistry` as `qmatmul_decoded_dense` with
//! `priority` `None`: chosen only by `kernel_force.qmatmul`. Accept: `cargo test -p konyok-exec --test
//! dense_decoded`.

use crate::f::expert_rows::ExpertMatrix;
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Error, Plugin, Result, register};
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::{QMatmulRegistry, QWeight, QuantFormat};

/// Most tokens [`DecodedDense`] multiplies from the stored blocks.
pub const GEMV_MAX_TOKENS: usize = 8;

#[derive(Debug)]
pub struct DecodedDense;

impl Plugin for DecodedDense {
    fn id(&self) -> &'static str {
        "qmatmul_decoded_dense"
    }
    fn description(&self) -> &'static str {
        "any block format decoded once to dense f32 + qmatmul_dense's GEMM (gemma4, CPU)"
    }
}

impl konyok_ops::kernel::KernelPlugin for DecodedDense {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        None
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        matches!(profile, NumericsProfile::F32 | NumericsProfile::TorchF32)
    }
}

impl konyok_quant::QMatmulKernel for DecodedDense {
    fn supports(&self, _format: &dyn QuantFormat) -> bool {
        true
    }
    fn prepare_device(&self, w: &QWeight, device: &Device) -> Result<Option<Tensor<2>>> {
        konyok_quant::dense::DenseQMatmul.prepare_device(w, device)
    }
    fn matmul(&self, w: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        konyok_quant::dense::DenseQMatmul.matmul(w, x, ctx)
    }
    /// Up to [`GEMV_MAX_TOKENS`] tokens: rows decoded from the stored blocks; more: the f32 GEMM.
    fn matmul_prepared(
        &self,
        w: &QWeight,
        prepared: Option<&Tensor<2>>,
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Tensor<2>> {
        let [tokens, cols] = x.dims();
        if tokens <= GEMV_MAX_TOKENS && cols == w.cols && w.format.block_elems() > 1 {
            let m = ExpertMatrix::new(
                w.name.clone(),
                w.format,
                [1, w.rows, w.cols],
                w.host.clone(),
            )?;
            let xs = x
                .try_to_vec_as::<f32>()
                .map_err(|e| Error::Internal(format!("{}: reading the input: {e:?}", w.name)))?;
            let y = m.matmul(0, &xs, tokens)?;
            return Ok(Tensor::from_data(
                TensorData::new(y, [tokens, w.rows]),
                &x.device(),
            ));
        }
        konyok_quant::dense::DenseQMatmul.matmul_prepared(w, prepared, x, ctx)
    }
}

register!(QMatmulRegistry, DecodedDense);
