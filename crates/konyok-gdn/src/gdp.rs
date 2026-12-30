// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Gated `DeltaProduct` (GDP): the gated delta rule with `R` Householder (delta-rule) steps per
//! token and a non-square `d_v × d_k` state (Mistral 5 "NemoChonk": `R` = 3, `d_k` = 128, `d_v` =
//! 64, 24 heads; `DeltaProduct`, Siems et al. 2025).
//!
//! # The recurrence (the oracle: vLLM `nemotron_shortcut/nvidia/gdp_recur.py`)
//!
//! Per sequence `b` and value head `h` the state is `S[j][i]` (`j` < `d_v` the value row, `i` <
//! `d_k` the key column; vLLM's `[HV, 64, 128]`, the same orientation as GDN's `M[j][i]`). Value
//! head `h` reads q/k head `h % n_k_heads`. Per token `t`:
//! ```text
//! S      = S · exp(g_t)                       g_t = a[h] · softplus(alpha_t + dt_bias[h]), a = −exp(A_log)
//! for r < R:                                  (the Householder / delta-rule steps)
//!     S += sigmoid(b_tr) · (v_tr − S k_tr) ⊗ k_tr
//! o_t    = S q_t / sqrt(d_k)
//! ```
//! `q`, `k` are L2-normalised, either by the caller (like GDN) or inside the kernel when
//! [`GdpInputs::l2_eps`] is set (vLLM's `x · rsqrt(|x|² + eps)`, eps 1e-6).
//!
//! # Layouts (row-major burn dims)
//!
//! | tensor | shape |
//! |---|---|
//! | `q` | `[batch, seq, n_k_heads, d_k]` |
//! | `k` | `[batch, seq, R, n_k_heads, d_k]` (vLLM: `[T, R, H, d_k]`) |
//! | `v` | `[batch, seq, R, n_v_heads, d_v]` |
//! | output | `[batch, seq, n_v_heads, d_v]` |
//! | `g` / `alpha` | `[batch, seq, n_v_heads]` |
//! | `beta` | `[batch, seq, R, n_v_heads]` |
//! | `dt_bias`, `a` | `[n_v_heads]` |
//! | `state` | `[batch, n_v_heads, d_v, d_k]` |
//! | verify snapshots | `[batch, seq, n_v_heads, d_v, d_k]` (the state after each token) |
//!
//! `batch` is the number of rows of a call: decode runs `n` slot rows of one token each.
//!
//! # Kernels ([`GdpRegistry`])
//!
//! * `gdp_reference` — host, [`reference::step`] / [`reference::chunked`]; any device.

pub mod reference;

use burn::tensor::{Device, Int, Tensor, TensorData};
use konyok_core::{Error, Result, declare_registry, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_REFERENCE};
use serde::{Deserialize, Serialize};

use crate::host::{from_vec, gates_to_host, to_vec};

/// Tokens per chunk of the chunked algorithm (`R · GDP_CHUNK` sub-steps).
pub const GDP_CHUNK: usize = 16;

/// Shape of one GDP layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdpShape {
    /// Key / query head dim (state columns).
    pub key_dim: usize,
    /// Value head dim (state rows).
    pub value_dim: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    /// Delta-rule steps per token (`gdp_num_householder`).
    pub householder: usize,
}

impl GdpShape {
    /// Mistral 5 Nano / Flash (`NemoChonk`): 24 heads, `d_k` 128, `d_v` 64, 3 steps.
    pub const MISTRAL_FLASH: GdpShape = GdpShape {
        key_dim: 128,
        value_dim: 64,
        key_heads: 24,
        value_heads: 24,
        householder: 3,
    };

    /// f32 elements of the state per sequence (`n_v_heads · d_v · d_k`).
    pub const fn state_elems(&self) -> usize {
        self.value_heads * self.value_dim * self.key_dim
    }

    /// The output scale `1 / sqrt(d_k)`.
    pub fn scale(&self) -> f32 {
        1.0 / (self.key_dim as f32).sqrt()
    }

    /// Non-zero sizes, `n_v_heads` a multiple of `n_k_heads`.
    pub fn check(&self) -> Result<()> {
        if self.key_dim == 0
            || self.value_dim == 0
            || self.key_heads == 0
            || self.value_heads == 0
            || self.householder == 0
        {
            return Err(Error::InvalidInput(format!(
                "gdp: zero dimension in {self:?}"
            )));
        }
        if !self.value_heads.is_multiple_of(self.key_heads) {
            return Err(Error::InvalidInput(format!(
                "gdp: n_v_heads {} is not a multiple of n_k_heads {}",
                self.value_heads, self.key_heads
            )));
        }
        Ok(())
    }
}

/// Gates (see the layout table).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum GdpGates {
    /// `g` = log-decay `[b, t, hv]`, `beta` = `sigmoid(b)` `[b, t, R, hv]`.
    Activated { g: Tensor<3>, beta: Tensor<4> },
    /// Raw: `g = a[h] · softplus(alpha + dt_bias[h])`, `beta = sigmoid(beta)`.
    Raw {
        alpha: Tensor<3>,
        beta: Tensor<4>,
        dt_bias: Tensor<1>,
        a: Tensor<1>,
    },
}

/// Inputs of one GDP call.
#[derive(Debug, Clone)]
pub struct GdpInputs {
    /// `[b, t, hk, d_k]`.
    pub q: Tensor<4>,
    /// `[b, t, R, hk, d_k]`.
    pub k: Tensor<5>,
    /// `[b, t, R, hv, d_v]`.
    pub v: Tensor<5>,
    pub gates: GdpGates,
    /// `[b, hv, d_v, d_k]`.
    pub state: Tensor<4>,
    /// `Some(eps)`: the kernel L2-normalises q and k (`x · rsqrt(|x|² + eps)`); `None`: they
    /// arrive normalised.
    pub l2_eps: Option<f32>,
}

/// One GDP implementation.
pub trait GdpKernel: KernelPlugin {
    /// The recurrence over `seq` tokens (decode: `seq` = 1, `batch` = rows). Returns `(out [b, t,
    /// hv, d_v], new_state [b, hv, d_v, d_k])`. Never writes into `inputs`.
    fn forward(
        &self,
        shape: &GdpShape,
        inputs: GdpInputs,
        ctx: &KernelCtx,
    ) -> Result<(Tensor<4>, Tensor<4>)>;

    /// MTP verify: [`forward`](Self::forward) that also returns the state after every token,
    /// `[b, t, hv, d_v, d_k]` (the last one is the new state). The default runs
    /// [`forward`](Self::forward) once per token, carrying the state from token to token; a kernel
    /// may bring a faster one. Zero tokens is [`Error::InvalidInput`].
    fn verify(
        &self,
        shape: &GdpShape,
        inputs: GdpInputs,
        ctx: &KernelCtx,
    ) -> Result<(Tensor<4>, Tensor<5>)> {
        let dims = validate_gdp(shape, &inputs)?;
        if dims.seq == 0 {
            return Err(Error::InvalidInput("gdp: zero tokens".into()));
        }
        let t = dims.seq;
        let mut outs = Vec::with_capacity(t);
        let mut snaps = Vec::with_capacity(t);
        let mut state = inputs.state.clone();
        for token in 0..t {
            let gates = match &inputs.gates {
                GdpGates::Activated { g, beta } => GdpGates::Activated {
                    g: g.clone().narrow(1, token, 1),
                    beta: beta.clone().narrow(1, token, 1),
                },
                GdpGates::Raw {
                    alpha,
                    beta,
                    dt_bias,
                    a,
                } => GdpGates::Raw {
                    alpha: alpha.clone().narrow(1, token, 1),
                    beta: beta.clone().narrow(1, token, 1),
                    dt_bias: dt_bias.clone(),
                    a: a.clone(),
                },
            };
            let one = GdpInputs {
                q: inputs.q.clone().narrow(1, token, 1),
                k: inputs.k.clone().narrow(1, token, 1),
                v: inputs.v.clone().narrow(1, token, 1),
                gates,
                state: state.clone(),
                l2_eps: inputs.l2_eps,
            };
            let (out, next) = self.forward(shape, one, ctx)?;
            state = next;
            outs.push(out);
            snaps.push(state.clone().unsqueeze_dim::<5>(1));
        }
        Ok((Tensor::cat(outs, 1), Tensor::cat(snaps, 1)))
    }

    /// The state after `keep[b]` accepted tokens of a verify (`0`: `state0`, the state before the
    /// verify; `1..=t`: snapshot `keep − 1`). `keep` `[b]` lives on the device (u32 / i32) and the
    /// default does not check it against `t`; a kernel may bring a faster one (and may check it).
    fn rollback(
        &self,
        shape: &GdpShape,
        initial_state: Tensor<4>,
        snaps: Tensor<5>,
        keep: Tensor<1, Int>,
        _ctx: &KernelCtx,
    ) -> Result<Tensor<4>> {
        let (b, t) = validate_rollback(shape, &initial_state, &snaps, &keep)?;
        let device = initial_state.device();
        let all = Tensor::cat(vec![initial_state.unsqueeze_dim::<5>(1), snaps], 1).reshape([
            b * (t + 1),
            shape.value_heads,
            shape.value_dim,
            shape.key_dim,
        ]);
        let rows: Vec<i32> = (0..b as i32).collect();
        let first: Tensor<1, Int> = Tensor::from_data(TensorData::new(rows, [b]), &device);
        Ok(all.select(
            0,
            first.cast(keep.dtype()).mul_scalar((t + 1) as i64) + keep,
        ))
    }
}

declare_registry!(
    /// Every compiled-in GDP kernel.
    pub GdpRegistry => dyn GdpKernel
);

register!(GdpRegistry, GdpReference);

/// Select the GDP kernel for `ctx` (load time).
pub fn select_gdp(ctx: &KernelCtx, force: Option<&str>) -> Result<&'static dyn GdpKernel> {
    konyok_ops::select(GdpRegistry::all(), ctx, force)
}

/// Batch, sequence length and gate kind of a validated call (the GDN validator's type).
pub type GdpDims = crate::GdnDims;

/// Validate a GDP call against `shape` (all tensors f32, exact shapes, one device).
pub fn validate_gdp(shape: &GdpShape, inputs: &GdpInputs) -> Result<GdpDims> {
    shape.check()?;
    let [b, t, _, _] = inputs.q.dims();
    if b == 0 {
        return Err(Error::InvalidInput("gdp: empty batch".into()));
    }
    let (key_dim, value_dim, key_heads, value_heads, nh) = (
        shape.key_dim,
        shape.value_dim,
        shape.key_heads,
        shape.value_heads,
        shape.householder,
    );
    type Row = (
        &'static str,
        Vec<usize>,
        Vec<usize>,
        burn::tensor::DType,
        Device,
    );
    fn row<const D: usize>(name: &'static str, x: &Tensor<D>, want: &[usize]) -> Row {
        (
            name,
            x.dims().to_vec(),
            want.to_vec(),
            x.dtype(),
            x.device(),
        )
    }
    let mut rows = vec![
        row("q", &inputs.q, &[b, t, key_heads, key_dim]),
        row("k", &inputs.k, &[b, t, nh, key_heads, key_dim]),
        row("v", &inputs.v, &[b, t, nh, value_heads, value_dim]),
        row(
            "state",
            &inputs.state,
            &[b, value_heads, value_dim, key_dim],
        ),
    ];
    let raw = match &inputs.gates {
        GdpGates::Activated { g, beta } => {
            rows.extend([
                row("g", g, &[b, t, value_heads]),
                row("beta", beta, &[b, t, nh, value_heads]),
            ]);
            false
        }
        GdpGates::Raw {
            alpha,
            beta,
            dt_bias,
            a,
        } => {
            rows.extend([
                row("alpha", alpha, &[b, t, value_heads]),
                row("beta", beta, &[b, t, nh, value_heads]),
                row("dt_bias", dt_bias, &[value_heads]),
                row("a", a, &[value_heads]),
            ]);
            true
        }
    };
    let device = inputs.q.device();
    for (what, got, want, dt, dev) in &rows {
        crate::shape_is("gdp", what, got, want)?;
        crate::f32_is("gdp", what, *dt)?;
        if *dev != device {
            return Err(Error::InvalidInput(format!(
                "gdp: {what} lives on another device than q"
            )));
        }
    }
    Ok(GdpDims {
        batch: b,
        seq: t,
        raw,
    })
}

/// Validate a rollback call; returns `(batch, seq)`.
pub fn validate_rollback(
    shape: &GdpShape,
    initial_state: &Tensor<4>,
    snaps: &Tensor<5>,
    keep: &Tensor<1, Int>,
) -> Result<(usize, usize)> {
    shape.check()?;
    let b = initial_state.dims()[0];
    let t = snaps.dims()[1];
    crate::shape_is(
        "gdp",
        "state0",
        &initial_state.dims(),
        &[b, shape.value_heads, shape.value_dim, shape.key_dim],
    )?;
    crate::shape_is(
        "gdp",
        "snaps",
        &snaps.dims(),
        &[b, t, shape.value_heads, shape.value_dim, shape.key_dim],
    )?;
    crate::shape_is("gdp", "keep", &keep.dims(), &[b])?;
    if b == 0 || t == 0 {
        return Err(Error::InvalidInput(
            "gdp rollback: empty batch or verify".into(),
        ));
    }
    Ok((b, t))
}

/// Gates on the host: the GDN's ([`crate::reference::HostGates`]), one value per token and value head.
pub type GdpHostGates<'a> = crate::reference::HostGates<'a>;

/// One GDP call on the host (flat slices in the layouts of the module docs).
#[derive(Debug, Clone, Copy)]
pub struct HostGdp<'a> {
    pub batch: usize,
    pub seq: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub householder: usize,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub gates: GdpHostGates<'a>,
    pub state: &'a [f32],
    pub l2_eps: Option<f32>,
}

impl HostGdp<'_> {
    /// The scale `1 / sqrt(d_k)`.
    pub fn scale(&self) -> f32 {
        1.0 / (self.key_dim as f32).sqrt()
    }

    /// Check every slice length.
    pub fn check(&self) -> Result<()> {
        let (b, t, key_heads, value_heads, key_dim, value_dim, nh) = (
            self.batch,
            self.seq,
            self.key_heads,
            self.value_heads,
            self.key_dim,
            self.value_dim,
            self.householder,
        );
        GdpShape {
            key_dim,
            value_dim,
            key_heads,
            value_heads,
            householder: nh,
        }
        .check()?;
        let want = |what: &str, got: usize, n: usize| -> Result<()> {
            if got != n {
                return Err(Error::InvalidInput(format!(
                    "gdp: {what} has {got} values, expected {n}"
                )));
            }
            Ok(())
        };
        want("q", self.q.len(), b * t * key_heads * key_dim)?;
        want("k", self.k.len(), b * t * nh * key_heads * key_dim)?;
        want("v", self.v.len(), b * t * nh * value_heads * value_dim)?;
        want(
            "state",
            self.state.len(),
            b * value_heads * value_dim * key_dim,
        )?;
        match self.gates {
            GdpHostGates::Activated { g, beta } => {
                want("g", g.len(), b * t * value_heads)?;
                want("beta", beta.len(), b * t * nh * value_heads)?;
            }
            GdpHostGates::Raw {
                alpha,
                beta,
                dt_bias,
                a,
            } => {
                want("alpha", alpha.len(), b * t * value_heads)?;
                want("beta", beta.len(), b * t * nh * value_heads)?;
                want("dt_bias", dt_bias.len(), value_heads)?;
                want("a", a.len(), value_heads)?;
            }
        }
        Ok(())
    }

    /// `(log-decay of token t, beta of its step r)` for head `h`.
    #[inline]
    pub fn gate(&self, b: usize, t: usize, r: usize, h: usize) -> (f32, f32) {
        let gi = (b * self.seq + t) * self.value_heads + h;
        let bi = ((b * self.seq + t) * self.householder + r) * self.value_heads + h;
        reference::gate_of(&self.gates, gi, bi, h)
    }

    /// `q` of token `t` for value head `h`.
    #[inline]
    pub fn q_row(&self, b: usize, t: usize, h: usize) -> &[f32] {
        let o = ((b * self.seq + t) * self.key_heads + h % self.key_heads) * self.key_dim;
        &self.q[o..o + self.key_dim]
    }

    /// `k` of token `t`, step `r`, for value head `h`.
    #[inline]
    pub fn k_row(&self, b: usize, t: usize, r: usize, h: usize) -> &[f32] {
        let o = (((b * self.seq + t) * self.householder + r) * self.key_heads + h % self.key_heads)
            * self.key_dim;
        &self.k[o..o + self.key_dim]
    }

    /// `v` of token `t`, step `r`, head `h`.
    #[inline]
    pub fn value_row(&self, b: usize, t: usize, r: usize, h: usize) -> &[f32] {
        let o =
            (((b * self.seq + t) * self.householder + r) * self.value_heads + h) * self.value_dim;
        &self.v[o..o + self.value_dim]
    }
}

/// Host copies of one call's inputs.
#[derive(Debug, Clone)]
pub struct GdpHostInputs {
    pub shape: GdpShape,
    pub batch: usize,
    pub seq: usize,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// `g` or `alpha`.
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
    /// Raw gates only: `(dt_bias, a)`.
    pub raw: Option<(Vec<f32>, Vec<f32>)>,
    pub state: Vec<f32>,
    pub l2_eps: Option<f32>,
}

impl GdpHostInputs {
    /// Validate and read back.
    pub fn read(shape: &GdpShape, inputs: GdpInputs) -> Result<(Self, burn::tensor::Device)> {
        let dims = validate_gdp(shape, &inputs)?;
        let device = inputs.q.device();
        let (g, beta, raw) = match inputs.gates {
            GdpGates::Activated { g, beta } => gates_to_host(g, beta, None)?,
            GdpGates::Raw {
                alpha,
                beta,
                dt_bias,
                a,
            } => gates_to_host(alpha, beta, Some((dt_bias, a)))?,
        };
        Ok((
            GdpHostInputs {
                shape: *shape,
                batch: dims.batch,
                seq: dims.seq,
                q: to_vec(inputs.q)?,
                k: to_vec(inputs.k)?,
                v: to_vec(inputs.v)?,
                g,
                beta,
                raw,
                state: to_vec(inputs.state)?,
                l2_eps: inputs.l2_eps,
            },
            device,
        ))
    }

    /// The slice view.
    pub fn view(&self) -> HostGdp<'_> {
        let s = &self.shape;
        HostGdp {
            batch: self.batch,
            seq: self.seq,
            key_heads: s.key_heads,
            value_heads: s.value_heads,
            key_dim: s.key_dim,
            value_dim: s.value_dim,
            householder: s.householder,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            gates: match &self.raw {
                None => GdpHostGates::Activated {
                    g: &self.g,
                    beta: &self.beta,
                },
                Some((dt_bias, a)) => GdpHostGates::Raw {
                    alpha: &self.g,
                    beta: &self.beta,
                    dt_bias,
                    a,
                },
            },
            state: &self.state,
            l2_eps: self.l2_eps,
        }
    }
}

/// Read a device `keep` vector (any int dtype) to the host.
pub fn keep_to_host(keep: Tensor<1, Int>) -> Result<Vec<u32>> {
    let data = keep.into_data();
    if let Ok(v) = data.clone().try_into_vec::<i64>() {
        return Ok(v.into_iter().map(|x| x.max(0) as u32).collect());
    }
    if let Ok(v) = data.clone().try_into_vec::<i32>() {
        return Ok(v.into_iter().map(|x| x.max(0) as u32).collect());
    }
    data.try_into_vec::<u32>()
        .map_err(|e| Error::Backend(format!("gdp: reading keep back: {e:?}")))
}

/// `gdp_reference`: the host algorithms as a plugin (the oracle; slow on GPUs). `forward` runs
/// the step form up to [`GDP_CHUNK`] tokens and the chunked form beyond; under
/// [`NumericsProfile::GgmlCpu`] always the step form, so that a prompt and its tokens one by one
/// round alike. The step form equals ggml's op order on the expanded call
/// ([`reference::expand_to_gdn`]) within the family's tolerance, not bit for bit.
#[derive(Debug, Clone, Copy)]
pub struct GdpReference;

impl konyok_core::Plugin for GdpReference {
    fn id(&self) -> &'static str {
        "gdp_reference"
    }
    fn description(&self) -> &'static str {
        "host GDP: token-by-token vLLM order (decode, verify), chunked WY form (prefill)"
    }
}

impl KernelPlugin for GdpReference {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE)
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        matches!(
            profile,
            NumericsProfile::F32 | NumericsProfile::GgmlCpu | NumericsProfile::GgmlCuda
        )
    }
}

impl GdpKernel for GdpReference {
    fn forward(
        &self,
        shape: &GdpShape,
        inputs: GdpInputs,
        ctx: &KernelCtx,
    ) -> Result<(Tensor<4>, Tensor<4>)> {
        let (h, dev) = GdpHostInputs::read(shape, inputs)?;
        let p = h.view();
        let r = if h.seq <= GDP_CHUNK || ctx.numerics == NumericsProfile::GgmlCpu {
            reference::step(&p, false)?
        } else {
            reference::chunked(&p, GDP_CHUNK)?
        };
        let (b, t, value_heads, value_dim, key_dim) = (
            h.batch,
            h.seq,
            shape.value_heads,
            shape.value_dim,
            shape.key_dim,
        );
        Ok((
            from_vec(r.out, [b, t, value_heads, value_dim], &dev),
            from_vec(r.state, [b, value_heads, value_dim, key_dim], &dev),
        ))
    }

    fn verify(
        &self,
        shape: &GdpShape,
        inputs: GdpInputs,
        _ctx: &KernelCtx,
    ) -> Result<(Tensor<4>, Tensor<5>)> {
        let (h, dev) = GdpHostInputs::read(shape, inputs)?;
        let r = reference::step(&h.view(), true)?;
        let (b, t, value_heads, value_dim, key_dim) = (
            h.batch,
            h.seq,
            shape.value_heads,
            shape.value_dim,
            shape.key_dim,
        );
        let snaps = r
            .snaps
            .ok_or_else(|| Error::Internal("gdp: step recorded no snapshots".into()))?;
        Ok((
            from_vec(r.out, [b, t, value_heads, value_dim], &dev),
            from_vec(snaps, [b, t, value_heads, value_dim, key_dim], &dev),
        ))
    }

    fn rollback(
        &self,
        shape: &GdpShape,
        initial_state: Tensor<4>,
        snaps: Tensor<5>,
        keep: Tensor<1, Int>,
        _ctx: &KernelCtx,
    ) -> Result<Tensor<4>> {
        let (b, t) = validate_rollback(shape, &initial_state, &snaps, &keep)?;
        let dev = initial_state.device();
        let st = reference::rollback(
            &to_vec(initial_state)?,
            &to_vec(snaps)?,
            &keep_to_host(keep)?,
            t,
        )?;
        Ok(from_vec(
            st,
            [b, shape.value_heads, shape.value_dim, shape.key_dim],
            &dev,
        ))
    }
}
