// SPDX-License-Identifier: Apache-2.0

//! The tensor side of the attention kernels that compute on host slices: the call check, the
//! download of `q`, `k`, `v` and the upload of the result. The arithmetic stays in each kernel.

use crate::{AttentionKernel, AttnInputs, AttnParams, AttnShape, MaskSpec, validate_inputs};
use burn::tensor::{Tensor, TensorData};
use konyok_core::Result;
use konyok_ops::kernel::{KernelCtx, KernelPlugin};
use konyok_ops::tensor::to_host;

/// One checked attention call on row-major host slices.
#[derive(Debug, Clone, Copy)]
pub struct SliceCall<'a> {
    pub shape: &'a AttnShape,
    pub scale: f32,
    pub mask: &'a MaskSpec,
    pub query: &'a [f32],
    pub key: &'a [f32],
    pub value: &'a [f32],
}

/// A kernel for every shape and mask that computes on row-major host slices. Its
/// [`AttentionKernel::forward`] downloads the inputs and uploads the result to the query's device.
pub trait SliceAttention: KernelPlugin {
    /// The output `[batch, n_head, seq_q, head_dim]` of `call`.
    fn attend(&self, call: &SliceCall<'_>) -> Result<Vec<f32>>;
}

impl<Kernel: SliceAttention> AttentionKernel for Kernel {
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
        let shape = validate_inputs(params, mask, &inputs)?;
        let device = inputs.q.device();
        let dims = inputs.q.dims();
        let query = to_host(inputs.q)?;
        let key = to_host(inputs.k)?;
        let value = to_host(inputs.v)?;
        let out = self.attend(&SliceCall {
            shape: &shape,
            scale: params.scale,
            mask,
            query: &query,
            key: &key,
            value: &value,
        })?;
        Ok(Tensor::from_data(TensorData::new(out, dims), &device))
    }
}
