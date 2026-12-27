// SPDX-License-Identifier: Apache-2.0

//! Quantised weights and quantised-matmul kernel plugins.

use crate::QuantFormat;
use crate::cuda_emu::CudaDot;
use crate::ggml::CpuDot;
use burn::tensor::{Int, Tensor};
use konyok_core::{Error, Plugin, Result, SharedBytes, declare_registry, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_REFERENCE};
use std::fmt;

/// A 2-D weight `[rows = out_features, cols = in_features]` in a block format, row-major, each row
/// `row_bytes(cols)` long (ggml layout: `ne0 = cols` is the fastest dimension).
#[derive(Clone)]
pub struct QWeight {
    pub name: String,
    pub format: &'static dyn QuantFormat,
    pub rows: usize,
    pub cols: usize,
    /// Packed bytes on the host (zero-copy view of the weight file).
    pub host: SharedBytes,
    /// Packed bytes uploaded to the device as u32 words (little-endian), when a device kernel
    /// needs them. `None` until `upload`.
    pub device: Option<Tensor<1, Int>>,
    /// Proven by a scan of every code (`CubeQMatmul::prepare`): a 2-bit weight without code 3, i.e.
    /// values `{-d, 0, +d}` only. `false` = not proven, which is always safe.
    pub ternary: bool,
}

impl fmt::Debug for QWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "QWeight({} {}x{} {})",
            self.name,
            self.rows,
            self.cols,
            self.format.id()
        )
    }
}

/// Computes `y[t, r] = sum_c x[t, c] * W[r, c]` for a quantised `W`.
pub trait QMatmulKernel: KernelPlugin {
    /// Whether this kernel handles `format` (in addition to `priority(ctx)`).
    fn supports(&self, format: &dyn QuantFormat) -> bool;

    /// Prepare a weight for this kernel on `device` (upload, repack to a kernel-friendly layout).
    /// Called once at load; the default keeps the host bytes only.
    fn prepare(&self, w: QWeight, _device: &burn::tensor::Device) -> Result<QWeight> {
        Ok(w)
    }

    /// `x`: `[tokens, cols]` f32 on the target device. Returns `[tokens, rows]`.
    fn matmul(&self, w: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>>;

    /// A device-resident form of the weight that this kernel builds once at load, beyond the
    /// packed words of [`QWeight::device`] (e.g. a decoded dense matrix). The caller
    /// (`konyok_graph::Linear`) keeps it beside the weight and passes it back to
    /// [`matmul_prepared`](Self::matmul_prepared). Default: none.
    fn prepare_device(
        &self,
        _w: &QWeight,
        _device: &burn::tensor::Device,
    ) -> Result<Option<Tensor<2>>> {
        Ok(None)
    }

    /// [`matmul`](Self::matmul) with what [`prepare_device`](Self::prepare_device) returned for
    /// this weight (`None` when it returned none). Default: ignores it and calls `matmul`.
    fn matmul_prepared(
        &self,
        w: &QWeight,
        _prepared: Option<&Tensor<2>>,
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Tensor<2>> {
        self.matmul(w, x, ctx)
    }

    /// Whether this kernel takes `tokens` rows of input for `w` as f16 without changing its
    /// result (a half-activation GEMM that rounds the f32 input to half anyway): a producer may
    /// then hand it the input already rounded (f16 tensor) and the kernel skips the conversion.
    /// Default: no.
    fn half_input(&self, _w: &QWeight, _tokens: usize, _ctx: &KernelCtx) -> bool {
        false
    }

    /// Several weights applied to the SAME input `x` (`[tokens, cols]`, every weight `cols` wide):
    /// one `[tokens, rows_i]` output per weight, each equal to what
    /// [`matmul_prepared`](Self::matmul_prepared) returns for it. A kernel may compute them in one
    /// launch (decode: gate + up, qkv + z, q + k + v). Default: one call per weight.
    fn matmul_many_prepared(
        &self,
        ws: &[(&QWeight, Option<&Tensor<2>>)],
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Vec<Tensor<2>>> {
        ws.iter()
            .map(|(w, p)| self.matmul_prepared(w, *p, x.clone(), ctx))
            .collect()
    }

    /// [`matmul_many_prepared`](Self::matmul_many_prepared) of `ws` on `x` together with PLAIN
    /// weights `plain` (F32/F16/BF16, the plain kernel's `matmul`) on `xp` (the same width), in one
    /// launch where this kernel can: e.g. a GDN layer's qkv + z (on the Hadamard-folded input) and
    /// its `ssm_beta` + `ssm_alpha` (on the raw one). Each output must equal what the separate
    /// calls return, bit for bit. `Ok(None)`: not handled here (the default), the caller makes the
    /// separate calls.
    #[allow(clippy::type_complexity)]
    fn matmul_many_with_plain(
        &self,
        _ws: &[(&QWeight, Option<&Tensor<2>>)],
        _x: Tensor<2>,
        _plain: &[&QWeight],
        _xp: Tensor<2>,
        _ctx: &KernelCtx,
    ) -> Result<Option<(Vec<Tensor<2>>, Vec<Tensor<2>>)>> {
        Ok(None)
    }

    /// One token's `up` and `gate` GEMVs (the same input `x`, equal rows) with the SwiGLU
    /// `silu(gate)·up` in the launch: `Some(mid)` (`[1, rows]`), or `None` (the default) where the
    /// kernel has no such path (nothing ran). Numerically the separate launches' class, not their
    /// bits.
    fn matmul_swiglu_prepared(
        &self,
        up: &QWeight,
        gate: &QWeight,
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Option<Tensor<2>>> {
        let _ = (up, gate, x, ctx);
        Ok(None)
    }

    /// True when `matmul`'s output carries the autodiff graph back to `x` (burn ops on the device,
    /// `W` a constant), so adapters *before* this site receive correct gradients. Host kernels
    /// copy `x` off the device and return a fresh tensor, which cuts the graph: `konyok-train` refuses
    /// a model whose downstream sites run such a kernel instead of silently training on truncated
    /// gradients. Default false.
    fn input_differentiable(&self) -> bool {
        false
    }

    /// Input gradient for training through a *frozen* quantised weight: `dx = dy · W`
    /// (`dy`: `[tokens, rows]` → `[tokens, cols]`). This is what LoRA on a quantised base needs
    /// (adapters before this site get gradients; `W` itself never does). Encoder LoRA in M1 uses
    /// dense weights and does not call it; bonsai LoRA (later) needs a transposed quantised kernel
    /// or dequantise-under-autodiff, behind this method. The `#[backend_extension]` for a CubeCL
    /// kernel needs a handwritten `Autodiff` impl that calls this.
    fn matmul_input_grad(
        &self,
        w: &QWeight,
        _dy: Tensor<2>,
        _ctx: &KernelCtx,
    ) -> Result<Tensor<2>> {
        Err(Error::Unsupported(format!(
            "{}: input gradient through quantised weight {}",
            self.id(),
            w.name
        )))
    }
}

declare_registry!(
    /// Every compiled-in quantised-matmul kernel.
    pub QMatmulRegistry => dyn QMatmulKernel
);

/// Reference kernel: single-threaded host code, the oracle for every other kernel ("small tests
/// only" — it is slow by design and obviously equal to the C it mirrors):
/// * `GgmlCpu`: per element, the activation row rounded to the format's ggml `vec_dot_type` and the
///   scalar `vec_dot` emulation of [`crate::ggml`] (bit-exact with the fork's x86 CPU build);
/// * `GgmlCuda`: block formats through the MMVQ emulation of [`crate::cuda_emu`] (Q8_1
///   activations); plain formats as `F32`, the activation first rounded to a BF16/F16 weight's type;
/// * `F32` / `TorchF32`: each row decoded to f32 and dotted with f64 accumulation — the exact
///   value up to one final rounding, so other kernels are judged against the truth, not against
///   another f32 summation order.
#[derive(Debug)]
pub struct ReferenceQMatmul;

impl Plugin for ReferenceQMatmul {
    fn id(&self) -> &'static str {
        "qmatmul_reference"
    }
    fn description(&self) -> &'static str {
        "host scalar oracle: ggml CPU vec_dot / CUDA MMVQ emulation, or dequantise + f64-accumulated dot"
    }
}

impl KernelPlugin for ReferenceQMatmul {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_REFERENCE)
    }
}

impl QMatmulKernel for ReferenceQMatmul {
    fn supports(&self, _format: &dyn QuantFormat) -> bool {
        true
    }

    fn matmul(&self, w: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        let [tokens, cols] = x.dims();
        if cols != w.cols {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} columns, weight has {}",
                w.name, w.cols
            )));
        }
        let row_bytes = crate::row_bytes(w.format, w.cols)?;
        let need = row_bytes
            .checked_mul(w.rows)
            .ok_or_else(|| Error::Format(format!("{}: weight size overflows", w.name)))?;
        if w.host.len() < need {
            return Err(Error::Format(format!(
                "{}: weight needs {need} bytes, have {}",
                w.name,
                w.host.len()
            )));
        }
        let device = x.device();
        let emulate = match ctx.numerics {
            NumericsProfile::GgmlCpu => Some(false),
            NumericsProfile::GgmlCuda if CudaDot::of(w.format).is_ok() => Some(true),
            _ => None,
        };
        if let Some(cuda) = emulate {
            let xs = x
                .try_to_vec_as::<f32>()
                .map_err(|e| Error::Internal(format!("{}: reading the input: {e}", w.name)))?;
            let bytes = &w.host.as_slice()[..need];
            let y = if cuda {
                crate::cuda_emu::mmvq_matmul(CudaDot::of(w.format)?, bytes, w.rows, &xs, cols)?
            } else {
                let dot = CpuDot::of(w.format)?;
                let mut y = vec![0.0f32; tokens * w.rows];
                for (t, xr) in xs.chunks_exact(cols.max(1)).enumerate() {
                    let act = dot.quantize(xr)?;
                    for r in 0..w.rows {
                        y[t * w.rows + r] =
                            dot.dot(&bytes[r * row_bytes..(r + 1) * row_bytes], &act)?;
                    }
                }
                y
            };
            return Ok(Tensor::<2>::from_data(
                burn::tensor::TensorData::new(y, [tokens, w.rows]),
                &device,
            ));
        }
        let mut xs = x
            .try_to_vec_as::<f32>()
            .map_err(|e| Error::Internal(format!("{}: reading the input: {e}", w.name)))?;
        if let (NumericsProfile::GgmlCuda, crate::BlockCodec::Plain(dt)) =
            (ctx.numerics, w.format.codec())
        {
            crate::act::round_plain_act(dt, &mut xs);
        }
        let mut y = vec![0.0f32; tokens * w.rows];
        for r in 0..w.rows {
            let row = w.host.slice(r * row_bytes..(r + 1) * row_bytes)?;
            let dense = crate::decode_row(w.format, row.as_slice(), w.cols)?;
            for (t, xr) in xs.chunks_exact(cols.max(1)).enumerate() {
                y[t * w.rows + r] = crate::cpu::dot_f64_acc(&dense, xr);
            }
        }
        Ok(Tensor::<2>::from_data(
            burn::tensor::TensorData::new(y, [tokens, w.rows]),
            &device,
        ))
    }

    fn matmul_input_grad(&self, w: &QWeight, dy: Tensor<2>, _ctx: &KernelCtx) -> Result<Tensor<2>> {
        crate::input_grad::matmul_input_grad(w, dy)
    }
}

register!(QMatmulRegistry, ReferenceQMatmul);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantRegistry;
    use burn::tensor::TensorData;
    use half::f16;

    #[test]
    fn reference_matmul_q2_0() {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let mut blk = vec![0b10_10_10_10u8; 18];
        blk[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        let w = QWeight {
            name: "t".into(),
            format: QuantRegistry::get("q2_0").unwrap(),
            rows: 1,
            cols: 64,
            host: SharedBytes::from_vec(blk),
            device: None,
            ternary: false,
        };
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.5f32; 64], [1, 64]), &dev);
        let ctx = KernelCtx {
            caps: konyok_backend::BackendCaps::default(),
            numerics: NumericsProfile::F32,
        };
        let k = konyok_ops::select(QMatmulRegistry::all(), &ctx, None).unwrap();
        let y = k.matmul(&w, x, &ctx).unwrap();
        assert_eq!(y.into_data().try_to_vec::<f32>().unwrap(), vec![32.0]);
    }
}
