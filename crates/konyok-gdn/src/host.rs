// SPDX-License-Identifier: Apache-2.0

//! The host reference kernels as plugins: copy the tensors to the host, run [`crate::reference`],
//! upload the results to the input device. Correct on every device (the oracle), slow on GPUs.

use crate::reference::{self, HostGates, HostGdn};
use crate::{
    CHUNK, GdnGates, GdnInputs, GdnKernel, GdnShape, ShortConvKernel, validate_conv, validate_gdn,
};
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Error, Plugin, Result};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_REFERENCE};

/// Read an f32 tensor back to the host.
pub fn to_vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    t.into_data()
        .try_into_vec::<f32>()
        .map_err(|e| Error::Backend(format!("gdn: reading a tensor back: {e:?}")))
}

/// Upload `data` with `dims` to `device`.
pub fn from_vec<const D: usize>(data: Vec<f32>, dims: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(data, dims), device)
}

/// Host copies of gates: `(g or alpha, beta, raw-only (dt_bias, a))`.
pub type HostGateVecs = (Vec<f32>, Vec<f32>, Option<(Vec<f32>, Vec<f32>)>);

/// Read gates back (`raw`: the raw gates' `(dt_bias, a)`); shared by the GDN and GDP host kernels.
pub fn gates_to_host<const B: usize>(
    g: Tensor<3>,
    beta: Tensor<B>,
    raw: Option<(Tensor<1>, Tensor<1>)>,
) -> Result<HostGateVecs> {
    let raw = match raw {
        None => None,
        Some((dt, a)) => Some((to_vec(dt)?, to_vec(a)?)),
    };
    Ok((to_vec(g)?, to_vec(beta)?, raw))
}

/// Host copies of one call's inputs.
#[derive(Debug, Clone)]
pub struct HostInputs {
    pub batch: usize,
    pub seq: usize,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// `g` or `alpha`
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
    /// raw gates only
    pub dt_bias: Option<(Vec<f32>, Vec<f32>)>,
    pub state: Vec<f32>,
}

impl HostInputs {
    /// Validate and read back.
    pub fn read(shape: &GdnShape, inputs: GdnInputs) -> Result<(Self, Device)> {
        let dims = validate_gdn(shape, &inputs)?;
        let device = inputs.q.device();
        let (g, beta, dt_bias) = match inputs.gates {
            GdnGates::Activated { g, beta } => gates_to_host(g, beta, None)?,
            GdnGates::Raw {
                alpha,
                beta,
                dt_bias,
                a,
            } => gates_to_host(alpha, beta, Some((dt_bias, a)))?,
        };
        Ok((
            HostInputs {
                batch: dims.batch,
                seq: dims.seq,
                q: to_vec(inputs.q)?,
                k: to_vec(inputs.k)?,
                v: to_vec(inputs.v)?,
                g,
                beta,
                dt_bias,
                state: to_vec(inputs.state)?,
            },
            device,
        ))
    }

    /// The slice view.
    pub fn view<'a>(&'a self, shape: &GdnShape) -> HostGdn<'a> {
        HostGdn {
            batch: self.batch,
            seq: self.seq,
            n_k_heads: shape.n_k_heads,
            n_v_heads: shape.n_v_heads,
            d: shape.d_state,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            gates: match &self.dt_bias {
                None => HostGates::Activated {
                    g: &self.g,
                    beta: &self.beta,
                },
                Some((dt, a)) => HostGates::Raw {
                    alpha: &self.g,
                    beta: &self.beta,
                    dt_bias: dt,
                    a,
                },
            },
            state: &self.state,
        }
    }
}

fn upload(
    shape: &GdnShape,
    batch: usize,
    seq: usize,
    out: reference::GdnOut,
    device: &Device,
) -> (Tensor<4>, Tensor<4>) {
    let (hv, d) = (shape.n_v_heads, shape.d_state);
    (
        from_vec(out.out, [batch, seq, hv, d], device),
        from_vec(out.state, [batch, hv, d, d], device),
    )
}

/// `gdn_reference`: the fork's CPU op, token by token, exact op order (the `GgmlCpu` oracle).
#[derive(Debug, Clone, Copy)]
pub struct GdnReference;

impl Plugin for GdnReference {
    fn id(&self) -> &'static str {
        "gdn_reference"
    }
    fn description(&self) -> &'static str {
        "host GDN, token by token in llama.cpp-hh's CPU op order (AVX2 FMA dot, raw gates)"
    }
}

impl KernelPlugin for GdnReference {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE)
    }
}

impl GdnKernel for GdnReference {
    fn forward(
        &self,
        shape: &GdnShape,
        inputs: GdnInputs,
        _ctx: &KernelCtx,
    ) -> Result<(Tensor<4>, Tensor<4>)> {
        let (h, device) = HostInputs::read(shape, inputs)?;
        let out = reference::step_ggml(&h.view(shape))?;
        Ok(upload(shape, h.batch, h.seq, out, &device))
    }
}

/// `gdn_reference_chunked`: the chunk-64 WY/UT form on the host (F32 / GgmlCuda numerics).
#[derive(Debug, Clone, Copy)]
pub struct GdnReferenceChunked;

impl Plugin for GdnReferenceChunked {
    fn id(&self) -> &'static str {
        "gdn_reference_chunked"
    }
    fn description(&self) -> &'static str {
        "host GDN, chunk 64 WY/UT form (reference of the chunked CubeCL kernel)"
    }
}

impl KernelPlugin for GdnReferenceChunked {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE)
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        matches!(profile, NumericsProfile::F32 | NumericsProfile::GgmlCuda)
    }
}

impl GdnKernel for GdnReferenceChunked {
    fn forward(
        &self,
        shape: &GdnShape,
        inputs: GdnInputs,
        _ctx: &KernelCtx,
    ) -> Result<(Tensor<4>, Tensor<4>)> {
        let (h, device) = HostInputs::read(shape, inputs)?;
        let out = reference::chunked(&h.view(shape), CHUNK)?;
        Ok(upload(shape, h.batch, h.seq, out, &device))
    }
}

/// `short_conv_reference`: ggml `ssm_conv` on the host.
#[derive(Debug, Clone, Copy)]
pub struct ShortConvReference;

impl Plugin for ShortConvReference {
    fn id(&self) -> &'static str {
        "short_conv_reference"
    }
    fn description(&self) -> &'static str {
        "host short causal conv1d in llama.cpp-hh's ssm_conv order, carried window"
    }
}

impl KernelPlugin for ShortConvReference {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE)
    }
}

impl ShortConvKernel for ShortConvReference {
    fn forward(
        &self,
        x: Tensor<3>,
        window: Tensor<3>,
        weight: Tensor<2>,
        _ctx: &KernelCtx,
    ) -> Result<(Tensor<3>, Tensor<3>)> {
        let (batch, seq, channels, k) = validate_conv(&x, &window, &weight)?;
        let device = x.device();
        let (out, win) = reference::short_conv(
            batch,
            seq,
            channels,
            k,
            &to_vec(x)?,
            &to_vec(window)?,
            &to_vec(weight)?,
        )?;
        Ok((
            from_vec(out, [batch, seq, channels], &device),
            from_vec(win, [batch, k - 1, channels], &device),
        ))
    }
}
