// SPDX-License-Identifier: Apache-2.0

//! The element-wise / row-wise ops of the qwen35 graph, dispatched once per model by numerics
//! profile ([`OpsMode`]):
//!
//! * [`OpsMode::Ggml`] (`NumericsProfile::GgmlCpu`): every op runs on the host in the exact op order
//!   of llama.cpp-hh's x86 CPU build (`konyok_ops::reference` / `konyok_ops::ggml`: ggml-ordered rms_norm and
//!   l2_norm, `ggml_vec_silu_f32` / `ggml_vec_swiglu_f32` with the 8-lane `ggml_v_expf`, libm
//!   `expf` sigmoid, `rotate_pairs` RoPE with gcc's FMA contraction). The oracle's spread shows that
//!   one rounding difference anywhere grows to ~0.2 logits through 64 layers, so this mode is
//!   bit-faithful, not merely accurate. Tensors stay on their device (Flex: host memory, so the
//!   copies are memcpys).
//! * [`OpsMode::Tensor`] (every other profile): burn compositions from `konyok_ops::tensor` (fused
//!   CubeCL kernels where they exist), on any device — the CUDA / Metal / ROCm path.
//!
//! Matmuls, attention, GDN and the short conv are kernel plugins selected at load time and are not
//! here. Every function validates shapes before touching burn.

use burn::tensor::{Device, Tensor, TensorData};
use konyok_attn::rope::{self, FreqConvention, RopeParams, RopePos};
use konyok_core::{Error, Result};
use konyok_ops::NumericsProfile;
use konyok_ops::tensor::to_host;

/// How the model's light ops run (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpsMode {
    /// Host, bit-faithful to llama.cpp-hh's x86 CPU build.
    Ggml,
    /// burn tensor ops on the model's device.
    Tensor,
}

impl OpsMode {
    pub fn for_profile(p: NumericsProfile) -> OpsMode {
        match p {
            NumericsProfile::GgmlCpu => OpsMode::Ggml,
            _ => OpsMode::Tensor,
        }
    }
}

/// A norm weight held in both forms (device tensor for the tensor path, host copy for the ggml
/// path).
#[derive(Debug, Clone)]
pub struct NormWeight {
    pub tensor: Tensor<1>,
    pub host: Vec<f32>,
}

impl NormWeight {
    pub fn new(host: Vec<f32>, device: &Device) -> Result<NormWeight> {
        if host.is_empty() {
            return Err(Error::InvalidInput("norm weight is empty".into()));
        }
        let n = host.len();
        Ok(NormWeight {
            tensor: Tensor::from_data(TensorData::new(host.clone(), [n]), device),
            host,
        })
    }

    pub fn width(&self) -> usize {
        self.host.len()
    }
}

fn rows_of(what: &str, x: &Tensor<2>, width: usize) -> Result<usize> {
    let [rows, n] = x.dims();
    if n != width || width == 0 {
        return Err(Error::InvalidInput(format!(
            "{what}: input {:?}, rows must be {width} wide",
            x.dims()
        )));
    }
    Ok(rows)
}

fn same(what: &str, a: &Tensor<2>, b: &Tensor<2>) -> Result<()> {
    if a.dims() != b.dims() {
        return Err(Error::InvalidInput(format!(
            "{what}: shapes {:?} and {:?} differ",
            a.dims(),
            b.dims()
        )));
    }
    Ok(())
}

fn upload(v: Vec<f32>, dims: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(v, dims), device)
}

/// `x` after `f` edits its values on the host.
fn on_host(x: Tensor<2>, f: impl FnOnce(&mut [f32]) -> Result<()>) -> Result<Tensor<2>> {
    let dims = x.dims();
    let device = x.device();
    let mut values = to_host(x)?;
    f(&mut values)?;
    Ok(upload(values, dims, &device))
}

/// The light ops of one model.
#[derive(Debug, Clone, Copy)]
pub struct LightOps {
    pub mode: OpsMode,
    pub profile: NumericsProfile,
}

impl LightOps {
    pub fn new(profile: NumericsProfile) -> LightOps {
        LightOps {
            mode: OpsMode::for_profile(profile),
            profile,
        }
    }

    /// RMSNorm of every row of `x` (`[rows, w.width()]`) with weight `w`.
    pub fn rms_norm(&self, x: Tensor<2>, w: &NormWeight, eps: f32) -> Result<Tensor<2>> {
        rows_of("rms_norm", &x, w.width())?;
        match self.mode {
            OpsMode::Ggml => {
                let dims = x.dims();
                let device = x.device();
                let xs = to_host(x)?;
                let mut out = vec![0.0f32; xs.len()];
                konyok_ops::reference::rms_norm(&xs, &w.host, eps, &mut out)?;
                Ok(upload(out, dims, &device))
            }
            OpsMode::Tensor => Ok(konyok_ops::tensor::rms_norm(
                x,
                w.tensor.clone(),
                f64::from(eps),
            )),
        }
    }

    /// L2-normalise rows of width `n` (`x`: `[rows, n]`).
    pub fn l2_norm(&self, x: Tensor<2>, n: usize, eps: f32) -> Result<Tensor<2>> {
        rows_of("l2_norm", &x, n)?;
        match self.mode {
            OpsMode::Ggml => on_host(x, |v| konyok_ops::reference::l2_norm_rows(v, n, eps)),
            OpsMode::Tensor => Ok(konyok_ops::tensor::l2_norm(x, f64::from(eps))),
        }
    }

    /// SiLU (`ggml_silu` over rows of `x`'s last dimension).
    pub fn silu(&self, x: Tensor<2>) -> Result<Tensor<2>> {
        let [_, n] = x.dims();
        rows_of("silu", &x, n)?;
        match self.mode {
            OpsMode::Ggml => on_host(x, |v| konyok_ops::ggml::silu_rows(v, n)),
            OpsMode::Tensor => Ok(konyok_ops::tensor::silu(x)),
        }
    }

    /// `silu(gate) · up` (`ggml_swiglu_split`).
    pub fn swiglu(&self, gate: Tensor<2>, up: Tensor<2>) -> Result<Tensor<2>> {
        same("swiglu", &gate, &up)?;
        let [_, n] = gate.dims();
        rows_of("swiglu", &gate, n)?;
        match self.mode {
            OpsMode::Ggml => {
                let dims = gate.dims();
                let device = gate.device();
                let g = to_host(gate)?;
                let u = to_host(up)?;
                let mut out = vec![0.0f32; g.len()];
                konyok_ops::ggml::swiglu_rows(&g, &u, n, &mut out)?;
                Ok(upload(out, dims, &device))
            }
            OpsMode::Tensor => Ok(konyok_ops::tensor::swiglu(gate, up)),
        }
    }

    /// Sigmoid (`ggml_sigmoid`: `1/(1 + expf(−x))`).
    pub fn sigmoid(&self, x: Tensor<2>) -> Result<Tensor<2>> {
        match self.mode {
            OpsMode::Ggml => on_host(x, |v| {
                konyok_ops::reference::sigmoid(v);
                Ok(())
            }),
            OpsMode::Tensor => Ok(konyok_ops::tensor::sigmoid(x)),
        }
    }

    /// RoPE on `x [1, heads, seq, head_dim]` at `positions` (one per seq position).
    pub fn rope(&self, p: &RopeParams, x: Tensor<4>, positions: &[RopePos]) -> Result<Tensor<4>> {
        let [b, h, s, d] = x.dims();
        if b != 1 || positions.len() != s {
            return Err(Error::InvalidInput(format!(
                "rope: input {:?} with {} positions",
                x.dims(),
                positions.len()
            )));
        }
        match self.mode {
            OpsMode::Ggml => {
                let device = x.device();
                let mut xs = to_host(x)?;
                for (row, chunk) in xs.chunks_exact_mut(d).enumerate() {
                    let pos = positions[row % s];
                    rope_ggml_row(p, pos, chunk)?;
                }
                Ok(Tensor::from_data(
                    TensorData::new(xs, [b, h, s, d]),
                    &device,
                ))
            }
            OpsMode::Tensor => {
                rope_tensor(p, FreqConvention::for_profile(self.profile), x, positions)
            }
        }
    }
}

/// `konyok_attn::rope::apply`, except in a decode step that is being recorded or replayed
/// (`konyok_ops::graph`): the angles are then gathered on the device at the step buffer's position;
/// tensors built on the host here would be baked into the recording (R03-pos: `k_rope`'s
/// `normal` kind took `apply` directly, so a replayed toyllama step kept its recorded position).
pub(crate) fn rope_tensor(
    p: &RopeParams,
    conv: FreqConvention,
    x: Tensor<4>,
    positions: &[RopePos],
) -> Result<Tensor<4>> {
    let [b, _, s, _] = x.dims();
    if b == 1 && s == 1 && positions.len() == 1 && konyok_ops::graph::persistent() {
        let device = x.device();
        if let Some(at) = konyok_ops::step::active_pos(&device)
            && positions[0] == rope::text_pos(at as i64)
            && let Some(step) = konyok_ops::step::active(&device, at)
        {
            return rope::apply_step(p, conv, x, at, &step);
        }
        konyok_ops::graph::note_baked("a RoPE angle row");
    }
    rope::apply(p, conv, x, positions)
}

/// ggml's CPU `rotate_pairs` on one head vector, in place (NeoX / multi pairing `(i, i + n_rot/2)`,
/// angles from `konyok_attn::rope::cos_sin` in ggml's convention). `ops.cpp` is compiled as GNU C++17
/// with `-O3 -mfma`, so gcc contracts `x0·cos − x1·sin` into `fma(x0, cos, −(x1·sin))` and
/// `x0·sin + x1·cos` into `fma(x0, sin, x1·cos)` (checked bit for bit against the fork's
/// `ggml_rope_multi` dump, `tests/ops.rs`).
pub fn rope_ggml_row(p: &RopeParams, pos: RopePos, x: &mut [f32]) -> Result<()> {
    if matches!(p.kind, rope::RopeKind::Normal) {
        return Err(Error::Unsupported(
            "rope_ggml_row: normal (GPT-J) pairing is not used by qwen35".into(),
        ));
    }
    if p.n_rot > x.len() || !p.n_rot.is_multiple_of(2) {
        return Err(Error::InvalidInput(format!(
            "rope: n_rot {} for a head of {}",
            p.n_rot,
            x.len()
        )));
    }
    let (cos, sin) = rope::cos_sin(p, FreqConvention::Ggml, pos)?;
    let half = p.n_rot / 2;
    for i in 0..half {
        let (x0, x1) = (x[i], x[i + half]);
        x[i] = x0.mul_add(cos[i], -(x1 * sin[i]));
        x[i + half] = x0.mul_add(sin[i], x1 * cos[i]);
    }
    Ok(())
}
