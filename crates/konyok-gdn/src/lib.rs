// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! `konyok-gdn` — layer L1: Gated DeltaNet (qwen35 / Qwen3-Next linear-attention layers) and Gated
//! `DeltaProduct` ([`gdp`], Mistral 5: `R` delta-rule steps per token, non-square state).
//!
//! # The recurrence (the oracle: llama.cpp-hh `ggml_compute_forward_gated_delta_net`, CPU)
//!
//! Per sequence `b` and value head `h` the state is a `d × d` matrix stored like ggml stores it:
//! `M[j][i]` (row `j` = value dim, column `i` = key dim; ggml calls this "transposed": `M[j][i] =
//! S[i][j]`). Value head `h` reads q/k head `h % n_k_heads` (ggml `iv1 % neq1`: *tiled*, not
//! grouped). Per token `t`:
//! ```text
//! beta  = sigmoid(beta_raw)                         (raw gates; ggml_gated_delta_net_set_raw_gates)
//! g     = a[h] * softplus(alpha + dt_bias[h])       (a = ssm_a = -exp(A_log); softplus(x) = x if x > 20)
//! M     = M * exp(g)                                 (decay)
//! d[j]  = (v[j] - dot(M[j], k)) * beta               (delta rule)
//! M[j] += d[j] * k                                   (rank-1 update)
//! o[j]  = dot(M[j], q) / sqrt(d)                     (the scale is applied to the output, not to q)
//! ```
//! `q, k` arrive L2-normalised (the model does that after the short conv + SiLU). Gates may also be
//! passed already activated ([`GdnGates::Activated`]); the qwen35 graph passes them raw like the fork.
//!
//! # Tensor layouts (row-major burn dims; identical memory order to ggml's `ne` reversed)
//!
//! | tensor | shape |
//! |---|---|
//! | `q`, `k` | `[batch, seq, n_k_heads, d_state]` |
//! | `v`, output | `[batch, seq, n_v_heads, d_state]` |
//! | gates (`g`/`alpha`, `beta`) | `[batch, seq, n_v_heads]` |
//! | `dt_bias`, `a` | `[n_v_heads]` |
//! | `state` | `[batch, n_v_heads, d_state (j, value), d_state (i, key)]` |
//! | conv `x` / output | `[batch, seq, channels]` |
//! | conv `window` | `[batch, d_conv - 1, channels]` (oldest first) |
//! | conv `weight` | `[channels, d_conv]` (ggml `ssm_conv1d` `ne = [d_conv, channels]`) |
//!
//! # Kernels (plugins of [`GdnRegistry`] / [`ShortConvRegistry`])
//!
//! * `gdn_reference` — host, ggml's exact op order (AVX2 8×4-lane FMA dot, FMA rank-1 update, glibc
//!   `expf`/`logf`): the oracle under `GgmlCpu`, token by token like the fork. Any device.
//! * `gdn_reference_chunked` — host, chunk 64, WY/UT form (F32 / GgmlCuda): the readable reference of
//!   the chunked algorithm and the oracle of the CubeCL chunked kernel.
//! * `gdn_cube_step` / `gdn_cube_chunked` — CubeCL (every cube runtime: CPU-LLVM, CUDA, ROCm, Metal,
//!   Vulkan), compiled when konyok-backend has a cube runtime ([`konyok_backend::with_cube!`]);
//!   `gdn_cube_step_serial` — the step kernel's unit-per-row layout everywhere (lowest cube
//!   priority; `gdn_cube_step` runs a 32-lane plane per row where planes are 32 lanes, same bits).
//! * `short_conv_reference` (ggml `ssm_conv` order, bit-exact) / `short_conv_cube`.
//!
//! Every kernel validates shapes before touching burn ([`validate_gdn`], [`validate_conv`]) and returns
//! `Err` on bad input; conformance (`konyok-testkit/tests/conformance/gdn.rs`) checks every registered
//! kernel against the references, golden tests (`tests/fork_golden.rs`) check the kernels against
//! dumped llama.cpp-hh activations with the tolerances pre-registered in `tests/preregistration.toml`.
//!
//! # State checkpoints (prompt cache)
//!
//! GDN state is not positional: a prompt-cache hit restores the exact state of a checkpoint
//! ([`GdnCheckpoint`]). A checkpoint of a device tensor is an on-device snapshot (burn tensors are
//! copy-on-write and kernels here never write into an input buffer, they return new state tensors),
//! so taking one costs no host round-trip; [`HostCheckpoint`] exports/imports it for disk persistence.

pub mod gdp;
pub mod ggml;
pub mod host;
pub mod knobs;
pub mod reference;

pub mod cube_kernels;

konyok_core::plugin_anchor!();

konyok_backend::with_cube! {
    /// Device launchers (konyok M4 template T-L), one file each, found by `build.rs`.
    mod dev {
        include!(concat!(env!("OUT_DIR"), "/dev.rs"));
    }
    /// Keep-or-kill cases (konyok M4 template T-KK), one file each, found by `build.rs`.
    mod kk {
        include!(concat!(env!("OUT_DIR"), "/kk.rs"));
    }
}

use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Error, Result, declare_registry, register};
use konyok_ops::kernel::{KernelCtx, KernelPlugin};
use serde::{Deserialize, Serialize};

pub use gdp::{
    GDP_CHUNK, GdpGates, GdpInputs, GdpKernel, GdpRegistry, GdpShape, select_gdp, validate_gdp,
};
pub use host::{GdnReference, GdnReferenceChunked, ShortConvReference};

/// Chunk length of the chunked (WY/UT) algorithm.
pub const CHUNK: usize = 64;

/// Shape of one GDN layer (from GGUF `{arch}.ssm.*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdnShape {
    /// `ssm.state_size` = head_k_dim = head_v_dim.
    pub d_state: usize,
    /// `ssm.group_count` = number of k (and q) heads.
    pub n_k_heads: usize,
    /// `ssm.time_step_rank` = number of v heads.
    pub n_v_heads: usize,
    /// `ssm.conv_kernel`.
    pub d_conv: usize,
}

impl GdnShape {
    /// Channels of the short conv: q, k (`d_state * n_k_heads` each) and v (`d_state * n_v_heads`).
    pub const fn conv_channels(&self) -> usize {
        2 * self.d_state * self.n_k_heads + self.d_state * self.n_v_heads
    }

    /// f32 elements of the recurrent state per sequence (`n_v_heads * d_state^2`).
    pub const fn state_elems(&self) -> usize {
        self.n_v_heads * self.d_state * self.d_state
    }

    /// f32 elements of the conv window per sequence (`(d_conv - 1) * channels`).
    pub const fn window_elems(&self) -> usize {
        self.d_conv.saturating_sub(1) * self.conv_channels()
    }

    /// The output scale `1/sqrt(d_state)` (ggml: `1.0f / sqrtf((float) S_v)`).
    pub fn scale(&self) -> f32 {
        1.0 / (self.d_state as f32).sqrt()
    }

    /// Basic sanity: non-zero sizes, `n_v_heads` a multiple of `n_k_heads`.
    pub fn check(&self) -> Result<()> {
        if self.d_state == 0 || self.n_k_heads == 0 || self.n_v_heads == 0 || self.d_conv == 0 {
            return Err(Error::InvalidInput(format!(
                "gdn: zero dimension in {self:?}"
            )));
        }
        if !self.n_v_heads.is_multiple_of(self.n_k_heads) {
            return Err(Error::InvalidInput(format!(
                "gdn: n_v_heads {} is not a multiple of n_k_heads {}",
                self.n_v_heads, self.n_k_heads
            )));
        }
        Ok(())
    }
}

/// Per-token gates (`[batch, seq, n_v_heads]` each).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum GdnGates {
    /// Already activated: `g` = log-decay (`-exp(A_log) * softplus(alpha + dt_bias)`), `beta` =
    /// `sigmoid(beta_raw)`.
    Activated { g: Tensor<3>, beta: Tensor<3> },
    /// Raw projections, activated inside the kernel exactly as the fork's raw-gates path does:
    /// `beta = sigmoid(beta)`, `g = a[h] * softplus(alpha + dt_bias[h])` (`a` = GGUF `ssm_a` =
    /// `-exp(A_log)`, `dt_bias` = `ssm_dt`, both `[n_v_heads]`).
    Raw {
        alpha: Tensor<3>,
        beta: Tensor<3>,
        dt_bias: Tensor<1>,
        a: Tensor<1>,
    },
}

/// Inputs of one GDN call.
#[derive(Debug, Clone)]
pub struct GdnInputs {
    /// `[batch, seq, n_k_heads, d_state]`, L2-normalised.
    pub q: Tensor<4>,
    /// `[batch, seq, n_k_heads, d_state]`, L2-normalised.
    pub k: Tensor<4>,
    /// `[batch, seq, n_v_heads, d_state]`.
    pub v: Tensor<4>,
    pub gates: GdnGates,
    /// `[batch, n_v_heads, d_state, d_state]` (`M[j][i]`, see the crate docs).
    pub state: Tensor<4>,
}

/// Inputs of a fused single-token decode ([`GdnKernel::decode_fused`]): the whole GDN mixer
/// between the projections and `ssm_out` for ONE token of one sequence.
#[derive(Debug, Clone)]
pub struct GdnDecodeInputs {
    /// The token's qkv projection, `[1, channels]`.
    pub qkv: Tensor<2>,
    /// The conv window, `[d_conv - 1, channels]`.
    pub window: Tensor<2>,
    /// The conv weight, `[channels, d_conv]`.
    pub conv_w: Tensor<2>,
    /// The output gate `z`, `[1, n_v_heads * d_state]`.
    pub z: Tensor<2>,
    /// The raw gates.
    pub gates: DecodeGates,
    /// `[n_v_heads]` each.
    pub dt_bias: Tensor<1>,
    pub a: Tensor<1>,
    /// `[n_v_heads, d_state, d_state]`.
    pub state: Tensor<3>,
    /// The gated RMSNorm weight, `[d_state]`.
    pub norm_w: Tensor<1>,
    /// The q/k L2-norm epsilon and the gated RMSNorm epsilon.
    pub l2_eps: f32,
    pub norm_eps: f32,
    /// The next matmul's (`ssm_out`) Hadamard input transform, to fuse into the kernel: the
    /// output then carries `y` transformed as well.
    pub out_hadamard: Option<GdnOutHadamard>,
}

/// The Hadamard input transform of `ssm_out` (`konyok_ops` `hadamard_kernel`: grouped permutation,
/// signs, normalised FWHT per `block`), for [`GdnDecodeInputs::out_hadamard`].
#[derive(Debug, Clone)]
pub struct GdnOutHadamard {
    /// `[n_v_heads · d_state]`.
    pub signs: Option<Tensor<1>>,
    pub block: usize,
    /// `(hd, nk, rep)` of the grouped permutation (`rep > 1`).
    pub perm: Option<(usize, usize, usize)>,
    /// The layer slot (a kernel may keep per-slot scratch).
    pub slot: usize,
}

/// The raw gates of a fused decode: given, or computed by the kernel itself.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum DecodeGates {
    /// `alpha`, `beta`: `[1, n_v_heads]` each.
    Raw { alpha: Tensor<2>, beta: Tensor<2> },
    /// `alpha = W_alpha · x`, `beta = W_beta · x` from plain weights, in the order of `konyok_quant`'s
    /// `qmatmul_plain_cube` GEMV with an f32 accumulator (ggml mmvf), so the same bits as the two
    /// stand-alone GEMV launches. A kernel that cannot do it returns `None` (compose instead).
    Gemv(GateGemv),
}

/// Plain gate weights for [`DecodeGates::Gemv`].
#[derive(Debug, Clone)]
pub struct GateGemv {
    /// The layer input, `[1, k]` (the normed hidden state; the gate weights are not folded).
    pub x: Tensor<2>,
    /// `[n_v_heads, k]` row-major, packed as little-endian u32 words (`konyok_quant` `upload_words`).
    pub w_alpha: Tensor<1, burn::tensor::Int>,
    pub w_beta: Tensor<1, burn::tensor::Int>,
    /// `F32` or `BF16`.
    pub dtype: konyok_core::DType,
    pub k: usize,
}

/// Output of [`GdnKernel::decode_fused`]: `y = silu(z) * rms_norm(o) * w` (`[1, n_v_heads *
/// d_state]`), the new conv window, the new state, and `y` through
/// [`GdnDecodeInputs::out_hadamard`] when the kernel fused it (`None`: the caller transforms).
pub type GdnDecodeOut = (Tensor<2>, Tensor<2>, Tensor<3>, Option<Tensor<2>>);

/// One GDN implementation.
pub trait GdnKernel: KernelPlugin {
    /// Run the recurrence over `inputs.q/k/v` (seq = 1: decode step; seq > 1: prefill).
    /// Returns `(output [batch, seq, n_v_heads, d_state], new_state)`. Never writes into `inputs`.
    fn forward(
        &self,
        shape: &GdnShape,
        inputs: GdnInputs,
        ctx: &KernelCtx,
    ) -> Result<(Tensor<4>, Tensor<4>)>;

    /// The fused single-token decode path (conv, SiLU, q/k L2 norm, the step and the gated
    /// RMSNorm in one launch), where this kernel has one: `Ok(None)` means "compose it" (the
    /// default). Numerically the composition of the `*_cube` kernels and `konyok_ops`' fused norms.
    fn decode_fused(
        &self,
        shape: &GdnShape,
        inputs: &GdnDecodeInputs,
        ctx: &KernelCtx,
    ) -> Result<Option<GdnDecodeOut>> {
        let _ = (shape, inputs, ctx);
        Ok(None)
    }
}

declare_registry!(
    /// Every compiled-in GDN kernel.
    pub GdnRegistry => dyn GdnKernel
);

/// Short causal depthwise conv over `[batch, seq, channels]` with a carried `[batch, d_conv - 1,
/// channels]` window (ggml `ssm_conv`, no activation). Returns `(output [batch, seq, channels],
/// new_window)`. Kernels live with GDN because they share the recurrent-state cache.
pub trait ShortConvKernel: KernelPlugin {
    fn forward(
        &self,
        x: Tensor<3>,
        window: Tensor<3>,
        weight: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<(Tensor<3>, Tensor<3>)>;

    /// [`forward`](Self::forward) of one sequence (`x` `[seq, channels]`, `window` `[taps − 1,
    /// channels]`) followed by `konyok_ops::tensor::gdn_qkv` (SiLU, the q / k L2 norms, the q / k / v
    /// split into `[seq, heads, d]` tensors) in ONE kernel, each output the bits of the two-kernel
    /// chain: `Some((q, k, v, new_window))`, or `None` where this kernel has no such path (the
    /// default; the caller composes).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_qkv(
        &self,
        _x: Tensor<2>,
        _window: Tensor<2>,
        _weight: Tensor<2>,
        _heads: [usize; 3],
        _eps: f32,
        _ctx: &KernelCtx,
    ) -> Result<Option<(Tensor<3>, Tensor<3>, Tensor<3>, Tensor<2>)>> {
        Ok(None)
    }
}

declare_registry!(
    /// Every compiled-in short-conv kernel.
    pub ShortConvRegistry => dyn ShortConvKernel
);

register!(GdnRegistry, GdnReference);
register!(GdnRegistry, GdnReferenceChunked);
register!(ShortConvRegistry, ShortConvReference);

/// Batch and sequence length of a validated GDN call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnDims {
    pub batch: usize,
    pub seq: usize,
    /// True for raw gates.
    pub raw: bool,
}

fn dims_eq(what: &str, got: &[usize], want: &[usize]) -> Result<()> {
    shape_is("gdn", what, got, want)
}

fn check_f32(what: &str, dtype: burn::tensor::DType) -> Result<()> {
    f32_is("gdn", what, dtype)
}

/// `Err` unless `got == want` (`op`: the error prefix; shared by the GDN and GDP validators).
pub(crate) fn shape_is(op: &str, what: &str, got: &[usize], want: &[usize]) -> Result<()> {
    if got != want {
        return Err(Error::InvalidInput(format!(
            "{op}: {what} has shape {got:?}, expected {want:?}"
        )));
    }
    Ok(())
}

/// `Err` unless `dtype` is f32.
pub(crate) fn f32_is(op: &str, what: &str, dtype: burn::tensor::DType) -> Result<()> {
    if dtype != burn::tensor::DType::F32 {
        return Err(Error::InvalidInput(format!(
            "{op}: {what} must be f32, got {dtype:?}"
        )));
    }
    Ok(())
}

/// Validate a GDN call against `shape` before any burn op runs (all tensors f32, all shapes exact,
/// one device).
pub fn validate_gdn(shape: &GdnShape, inputs: &GdnInputs) -> Result<GdnDims> {
    shape.check()?;
    let qd = inputs.q.dims();
    let (batch, seq) = (qd[0], qd[1]);
    if batch == 0 {
        return Err(Error::InvalidInput("gdn: empty batch".into()));
    }
    let (d, hk, hv) = (shape.d_state, shape.n_k_heads, shape.n_v_heads);
    dims_eq("q", &qd, &[batch, seq, hk, d])?;
    dims_eq("k", &inputs.k.dims(), &[batch, seq, hk, d])?;
    dims_eq("v", &inputs.v.dims(), &[batch, seq, hv, d])?;
    dims_eq("state", &inputs.state.dims(), &[batch, hv, d, d])?;
    let mut f32s = vec![
        ("q", inputs.q.dtype()),
        ("k", inputs.k.dtype()),
        ("v", inputs.v.dtype()),
        ("state", inputs.state.dtype()),
    ];
    let device = inputs.q.device();
    let mut devices = vec![inputs.k.device(), inputs.v.device(), inputs.state.device()];
    let raw = match &inputs.gates {
        GdnGates::Activated { g, beta } => {
            dims_eq("g", &g.dims(), &[batch, seq, hv])?;
            dims_eq("beta", &beta.dims(), &[batch, seq, hv])?;
            f32s.push(("g", g.dtype()));
            f32s.push(("beta", beta.dtype()));
            devices.push(g.device());
            devices.push(beta.device());
            false
        }
        GdnGates::Raw {
            alpha,
            beta,
            dt_bias,
            a,
        } => {
            dims_eq("alpha", &alpha.dims(), &[batch, seq, hv])?;
            dims_eq("beta", &beta.dims(), &[batch, seq, hv])?;
            dims_eq("dt_bias", &dt_bias.dims(), &[hv])?;
            dims_eq("a", &a.dims(), &[hv])?;
            f32s.push(("alpha", alpha.dtype()));
            f32s.push(("beta", beta.dtype()));
            f32s.push(("dt_bias", dt_bias.dtype()));
            f32s.push(("a", a.dtype()));
            devices.push(alpha.device());
            devices.push(beta.device());
            devices.push(dt_bias.device());
            devices.push(a.device());
            true
        }
    };
    for (what, dt) in f32s {
        check_f32(what, dt)?;
    }
    if devices.iter().any(|d| *d != device) {
        return Err(Error::InvalidInput(
            "gdn: inputs live on different devices".into(),
        ));
    }
    Ok(GdnDims { batch, seq, raw })
}

/// Validate a short-conv call; returns `(batch, seq, channels, d_conv)`.
pub fn validate_conv(
    x: &Tensor<3>,
    window: &Tensor<3>,
    weight: &Tensor<2>,
) -> Result<(usize, usize, usize, usize)> {
    let [batch, seq, channels] = x.dims();
    let [ch_w, d_conv] = weight.dims();
    if batch == 0 || channels == 0 || d_conv == 0 {
        return Err(Error::InvalidInput(format!(
            "short_conv: empty dimension (x {:?}, weight {:?})",
            x.dims(),
            weight.dims()
        )));
    }
    if ch_w != channels {
        return Err(Error::InvalidInput(format!(
            "short_conv: weight has {ch_w} channels, x has {channels}"
        )));
    }
    let want = [batch, d_conv - 1, channels];
    if window.dims() != want {
        return Err(Error::InvalidInput(format!(
            "short_conv: window has shape {:?}, expected {want:?}",
            window.dims()
        )));
    }
    for (what, dt) in [
        ("x", x.dtype()),
        ("window", window.dtype()),
        ("weight", weight.dtype()),
    ] {
        if dt != burn::tensor::DType::F32 {
            return Err(Error::InvalidInput(format!(
                "short_conv: {what} must be f32, got {dt:?}"
            )));
        }
    }
    let dev = x.device();
    if window.device() != dev || weight.device() != dev {
        return Err(Error::InvalidInput(
            "short_conv: inputs live on different devices".into(),
        ));
    }
    Ok((batch, seq, channels, d_conv))
}

/// A snapshot of one GDN layer's recurrent state (+ its conv window) for one or more sequences,
/// taken after `tokens` tokens. On-device: holding it keeps the buffers alive; kernels never write
/// into their inputs, so the snapshot stays exact while the live state moves on.
#[derive(Debug, Clone)]
pub struct GdnCheckpoint {
    /// `[batch, n_v_heads, d_state, d_state]`.
    pub state: Tensor<4>,
    /// `[batch, d_conv - 1, channels]`.
    pub window: Tensor<3>,
    /// Tokens consumed when the snapshot was taken.
    pub tokens: u64,
}

impl GdnCheckpoint {
    /// Snapshot the live state and window (on device, no copy, no host round-trip).
    pub fn take(state: &Tensor<4>, window: &Tensor<3>, tokens: u64) -> Self {
        GdnCheckpoint {
            state: state.clone(),
            window: window.clone(),
            tokens,
        }
    }

    /// Check the snapshot against a layer shape.
    pub fn check(&self, shape: &GdnShape) -> Result<()> {
        shape.check()?;
        let [b, hv, d0, d1] = self.state.dims();
        let [bw, kw, cw] = self.window.dims();
        if hv != shape.n_v_heads || d0 != shape.d_state || d1 != shape.d_state {
            return Err(Error::InvalidInput(format!(
                "gdn checkpoint: state {:?} does not fit {shape:?}",
                self.state.dims()
            )));
        }
        if bw != b || kw + 1 != shape.d_conv || cw != shape.conv_channels() {
            return Err(Error::InvalidInput(format!(
                "gdn checkpoint: window {:?} does not fit {shape:?} (batch {b})",
                self.window.dims()
            )));
        }
        Ok(())
    }

    /// Restore: the `(state, window)` to continue from, validated against `shape`.
    pub fn restore(&self, shape: &GdnShape) -> Result<(Tensor<4>, Tensor<3>)> {
        self.check(shape)?;
        Ok((self.state.clone(), self.window.clone()))
    }

    /// Bytes this snapshot pins on its device (f32).
    pub fn bytes(&self) -> u64 {
        ((self.state.shape().num_elements() + self.window.shape().num_elements()) * 4) as u64
    }

    /// Copy to host (for persistence to disk).
    pub fn export(&self) -> Result<HostCheckpoint> {
        Ok(HostCheckpoint {
            state_dims: self.state.dims(),
            state: host::to_vec(self.state.clone())?,
            window_dims: self.window.dims(),
            window: host::to_vec(self.window.clone())?,
            tokens: self.tokens,
        })
    }
}

/// A host copy of a [`GdnCheckpoint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostCheckpoint {
    pub state_dims: [usize; 4],
    pub state: Vec<f32>,
    pub window_dims: [usize; 3],
    pub window: Vec<f32>,
    pub tokens: u64,
}

impl HostCheckpoint {
    /// Upload to `device`; sizes are checked against the recorded dims.
    pub fn import(&self, device: &Device) -> Result<GdnCheckpoint> {
        let n_state: usize = self.state_dims.iter().product();
        let n_window: usize = self.window_dims.iter().product();
        if n_state != self.state.len() || n_window != self.window.len() {
            return Err(Error::InvalidInput(format!(
                "gdn checkpoint: {} state / {} window values for dims {:?} / {:?}",
                self.state.len(),
                self.window.len(),
                self.state_dims,
                self.window_dims
            )));
        }
        Ok(GdnCheckpoint {
            state: Tensor::from_data(TensorData::new(self.state.clone(), self.state_dims), device),
            window: Tensor::from_data(
                TensorData::new(self.window.clone(), self.window_dims),
                device,
            ),
            tokens: self.tokens,
        })
    }
}

/// Select the GDN kernel for `ctx` (load time).
pub fn select_gdn(ctx: &KernelCtx, force: Option<&str>) -> Result<&'static dyn GdnKernel> {
    konyok_ops::select(GdnRegistry::all(), ctx, force)
}

/// Select the short-conv kernel for `ctx` (load time).
pub fn select_short_conv(
    ctx: &KernelCtx,
    force: Option<&str>,
) -> Result<&'static dyn ShortConvKernel> {
    konyok_ops::select(ShortConvRegistry::all(), ctx, force)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bonsai_shape_math() {
        let s = GdnShape {
            d_state: 128,
            n_k_heads: 16,
            n_v_heads: 48,
            d_conv: 4,
        };
        assert_eq!(s.conv_channels(), 2 * 128 * 16 + 128 * 48);
        assert_eq!(s.state_elems(), 48 * 128 * 128);
        assert_eq!(s.window_elems(), 3 * 10240);
        assert!(s.check().is_ok());
        let bad = GdnShape { n_v_heads: 47, ..s };
        assert!(bad.check().is_err());
    }
}
