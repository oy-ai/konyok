// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_ggml_cpu`: the fast host kernel (rayon over output rows, `std::arch` integer dots,
//! scalar fallback). Results are bit-identical to the scalar oracles of [`crate::ggml`] (under
//! `GgmlCpu`) and [`crate::cuda_emu`] (under `GgmlCuda`) on every CPU — the SIMD changes how the
//! exact integer block sums are computed, never the float order.
//!
//! Profiles:
//! * `GgmlCpu`: ggml's x86 CPU `vec_dot` for every M1 codec (`crate::ggml`).
//! * `GgmlCuda`: MMVQ order with Q8_1 activations for block formats (`crate::cuda_emu`); plain
//!   F16/BF16/F32 weights (cuBLAS / mmvf in ggml, not emulated) take the F32 path below, the
//!   activation first rounded to the weight's type (`crate::act::round_plain_act`).
//! * `F32` / `TorchF32`: the weight row is decoded to f32 (`QuantFormat::decode_block`) and dotted
//!   with f64 accumulation ([`dot_f64_acc`]): the exact value up to one final rounding.
//!
//! Inputs are copied to the host (`Tensor::try_to_vec_as`) and the output is uploaded to the input's
//! device: the right trade on CPU devices; on GPUs a CubeCL kernel wins selection.

pub mod simd;

use crate::act::Q8Block;
use crate::cuda_emu::{CudaDot, mmvq_row};
use crate::ggml::{ActRow, CpuDot};
use crate::{QMatmulKernel, QWeight, QuantFormat, row_bytes};
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Error, Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin};
use rayon::prelude::*;
use simd::Isa;

/// Priority of the host kernel: above the reference (0), below any CubeCL kernel (50).
pub const PRIORITY_HOST_FAST: i32 = 10;

/// Rows per rayon task (amortises scheduling over ~10 µs of work at bonsai widths).
const ROWS_PER_TASK: usize = 8;

/// The fast CPU kernel (see the module docs).
#[derive(Debug)]
pub struct GgmlCpuQMatmul;

impl Plugin for GgmlCpuQMatmul {
    fn id(&self) -> &'static str {
        "qmatmul_ggml_cpu"
    }
    fn description(&self) -> &'static str {
        "host rayon + AVX2/NEON integer dots; bit-exact ggml CPU (and ggml CUDA MMVQ) emulation"
    }
}

impl KernelPlugin for GgmlCpuQMatmul {
    fn priority(&self, _ctx: &KernelCtx) -> Option<i32> {
        Some(PRIORITY_HOST_FAST)
    }
    fn reproduces(&self, _profile: NumericsProfile) -> bool {
        true
    }
}

impl QMatmulKernel for GgmlCpuQMatmul {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        CpuDot::of(format).is_ok()
    }

    fn matmul_input_grad(&self, w: &QWeight, dy: Tensor<2>, _ctx: &KernelCtx) -> Result<Tensor<2>> {
        crate::input_grad::matmul_input_grad(w, dy)
    }

    fn matmul(&self, w: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        let [tokens, cols] = x.dims();
        if cols != w.cols {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} columns, weight has {}",
                w.name, w.cols
            )));
        }
        let device = x.device();
        on_host(w, x, &device, "input", w.rows, |xs| {
            host_matmul(w, xs, tokens, ctx.numerics)
        })
    }
}

register!(crate::QMatmulRegistry, GgmlCpuQMatmul);

/// Copies `x` (`[tokens, _]`) to the host, runs `f` on its row-major values and uploads the
/// `[tokens, width]` result to `device`. `what` names `x` in the read error of `w`.
pub(crate) fn on_host(
    w: &QWeight,
    x: Tensor<2>,
    device: &Device,
    what: &str,
    width: usize,
    f: impl FnOnce(&[f32]) -> Result<Vec<f32>>,
) -> Result<Tensor<2>> {
    let [tokens, _] = x.dims();
    let host = x
        .try_to_vec_as::<f32>()
        .map_err(|e| Error::Internal(format!("{}: reading the {what}: {e}", w.name)))?;
    let out = f(&host)?;
    Ok(Tensor::from_data(
        TensorData::new(out, [tokens, width]),
        device,
    ))
}

/// Validated host view of a weight: `rows` rows of `rb` bytes.
pub(crate) fn weight_rows(w: &QWeight) -> Result<(&[u8], usize)> {
    let rb = row_bytes(w.format, w.cols)?;
    let need = rb
        .checked_mul(w.rows)
        .ok_or_else(|| Error::Format(format!("{}: weight size overflows", w.name)))?;
    let bytes = w.host.as_slice();
    if bytes.len() < need {
        return Err(Error::Format(format!(
            "{}: {} rows × {rb} bytes need {need}, have {}",
            w.name,
            w.rows,
            bytes.len()
        )));
    }
    Ok((&bytes[..need], rb))
}

/// `y[t, r] = Σ_c x[t, c] · W[r, c]` on the host under `profile` (`x`: `[tokens, w.cols]`).
pub fn host_matmul(
    w: &QWeight,
    x: &[f32],
    tokens: usize,
    profile: NumericsProfile,
) -> Result<Vec<f32>> {
    if x.len() != tokens * w.cols {
        return Err(Error::InvalidInput(format!(
            "{}: {} activations for {tokens} × {} columns",
            w.name,
            x.len(),
            w.cols
        )));
    }
    let (bytes, rb) = weight_rows(w)?;
    let k = w.cols;
    if tokens == 0 || w.rows == 0 || k == 0 {
        return Ok(vec![0.0; tokens * w.rows]);
    }
    let mut yt = vec![0.0f32; w.rows * tokens];
    match profile {
        NumericsProfile::GgmlCpu => {
            let dot = CpuDot::of(w.format)?;
            let acts = x
                .chunks_exact(k.max(1))
                .map(|row| dot.quantize(row))
                .collect::<Result<Vec<ActRow>>>()?;
            let isa = Isa::detect();
            yt.par_chunks_mut(tokens * ROWS_PER_TASK)
                .enumerate()
                .try_for_each(|(task, out)| -> Result<()> {
                    for (i, o) in out.chunks_exact_mut(tokens).enumerate() {
                        let r = task * ROWS_PER_TASK + i;
                        let wr = &bytes[r * rb..(r + 1) * rb];
                        for (t, a) in acts.iter().enumerate() {
                            o[t] = ggml_cpu_dot(isa, dot, wr, a)?;
                        }
                    }
                    Ok(())
                })?;
        }
        NumericsProfile::GgmlCuda if CudaDot::of(w.format).is_ok() => {
            let dot = CudaDot::of(w.format)?;
            if !k.is_multiple_of(dot.group()) {
                return Err(Error::InvalidInput(format!(
                    "{}: {k} columns is not a multiple of {}",
                    w.name,
                    dot.group()
                )));
            }
            let acts: Vec<Vec<Q8Block>> = x
                .chunks_exact(k.max(1))
                .map(crate::act::quantize_q8_1_cuda)
                .collect();
            yt.par_chunks_mut(tokens * ROWS_PER_TASK)
                .enumerate()
                .for_each(|(task, out)| {
                    for (i, o) in out.chunks_exact_mut(tokens).enumerate() {
                        let r = task * ROWS_PER_TASK + i;
                        let wr = &bytes[r * rb..(r + 1) * rb];
                        for (t, a) in acts.iter().enumerate() {
                            o[t] = mmvq_row(dot, wr, a, k, tokens);
                        }
                    }
                });
        }
        _ => {
            let fmt = w.format;
            let rounded;
            let x = match (profile, fmt.codec()) {
                (NumericsProfile::GgmlCuda, crate::BlockCodec::Plain(dt)) => {
                    let mut v = x.to_vec();
                    crate::act::round_plain_act(dt, &mut v);
                    rounded = v;
                    &rounded[..]
                }
                _ => x,
            };
            yt.par_chunks_mut(tokens * ROWS_PER_TASK)
                .enumerate()
                .try_for_each_init(
                    || vec![0.0f32; k],
                    |dense, (task, out)| -> Result<()> {
                        for (i, o) in out.chunks_exact_mut(tokens).enumerate() {
                            let r = task * ROWS_PER_TASK + i;
                            decode_row_into(fmt, &bytes[r * rb..(r + 1) * rb], dense)?;
                            for (t, ot) in o.iter_mut().enumerate() {
                                *ot = dot_f64_acc(dense, &x[t * k..(t + 1) * k]);
                            }
                        }
                        Ok(())
                    },
                )?;
        }
    }
    let mut y = vec![0.0f32; tokens * w.rows];
    for r in 0..w.rows {
        for t in 0..tokens {
            y[t * w.rows + r] = yt[r * tokens + t];
        }
    }
    Ok(y)
}

#[inline]
fn ggml_cpu_dot(isa: Isa, dot: CpuDot, wr: &[u8], a: &ActRow) -> Result<f32> {
    match (dot, a) {
        (CpuDot::Affine2Bit { group }, ActRow::Q8(q)) => Ok(isa.dot_affine2(group, wr, q)),
        (CpuDot::SymInt8, ActRow::Q8(q)) => Ok(isa.dot_q8_0(wr, q)),
        _ => dot.dot(wr, a),
    }
}

/// Decode one row of `out.len()` values.
fn decode_row_into(fmt: &dyn QuantFormat, row: &[u8], out: &mut [f32]) -> Result<()> {
    let (bb, be) = (fmt.block_bytes(), fmt.block_elems());
    for (blk, o) in row.chunks_exact(bb).zip(out.chunks_exact_mut(be)) {
        fmt.decode_block(blk, o)?;
    }
    Ok(())
}

/// The `F32` profile's dot: f32 products accumulated in f64, rounded once — the exact sum up to
/// the final rounding (no summation-order noise), so every kernel under `F32` is judged against
/// the true value.
pub fn dot_f64_acc(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for (a, b) in w.iter().zip(x) {
        acc = f64::from(*a).mul_add(f64::from(*b), acc);
    }
    acc as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantRegistry;
    use crate::oracle::load_vecdot_oracle;
    use konyok_core::{GgmlType, SharedBytes};

    fn weight(fmt: &'static dyn QuantFormat, rows: usize, cols: usize, w: Vec<u8>) -> QWeight {
        QWeight {
            name: "t".into(),
            format: fmt,
            rows,
            cols,
            host: SharedBytes::from_vec(w),
            device: None,
            ternary: false,
        }
    }

    /// The kernel reproduces the fork's vec_dot outputs bit for bit on every oracle case whose
    /// format is registered here (PQ2_0 lives in a plugin: the conformance suite runs those).
    #[test]
    fn host_kernel_equals_the_ggml_oracle() {
        let mut n = 0;
        for case in load_vecdot_oracle().unwrap() {
            let Ok(fmt) = crate::format_for_ggml(case.wtype) else {
                assert_eq!(case.wtype, GgmlType(142), "{}", case.name);
                continue;
            };
            let w = weight(fmt, case.rows, case.cols, case.w.clone());
            let y = host_matmul(&w, &case.x, case.tokens, NumericsProfile::GgmlCpu).unwrap();
            for (i, (a, b)) in y.iter().zip(&case.y).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{} [{i}]: {a} vs {b}", case.name);
            }
            n += 1;
        }
        assert!(n >= 20, "{n}");
    }

    #[test]
    fn cuda_profile_equals_the_mmvq_emulation() {
        let fmt = QuantRegistry::get("q2_0").unwrap();
        let k = 1024;
        let w: Vec<u8> = (0..3 * k / 64 * 18).map(|i| (i * 37 % 251) as u8).collect();
        let x: Vec<f32> = (0..2 * k)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) / 50.0)
            .collect();
        let qw = weight(fmt, 3, k, w.clone());
        let got = host_matmul(&qw, &x, 2, NumericsProfile::GgmlCuda).unwrap();
        let want =
            crate::cuda_emu::mmvq_matmul(CudaDot::Affine2Bit { group: 64 }, &w, 3, &x, k).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn f32_profile_is_close_to_an_f64_sum() {
        let fmt = QuantRegistry::get("q8_0").unwrap();
        let k = 96;
        let w: Vec<u8> = (0..2 * k / 32 * 34)
            .map(|i| {
                if i % 34 == 1 {
                    0x20
                } else {
                    (i * 7 % 255) as u8
                }
            })
            .collect();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 - 40.0) / 17.0).collect();
        let qw = weight(fmt, 2, k, w.clone());
        let got = host_matmul(&qw, &x, 1, NumericsProfile::F32).unwrap();
        for r in 0..2 {
            let dense = crate::decode_row(fmt, &w[r * 102..(r + 1) * 102], k).unwrap();
            let exact: f64 = dense
                .iter()
                .zip(&x)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            assert!((f64::from(got[r]) - exact).abs() < 1e-5 * exact.abs().max(1.0));
        }
    }

    #[test]
    fn bad_inputs_are_errors_not_panics() {
        let fmt = QuantRegistry::get("q2_0").unwrap();
        let qw = weight(fmt, 2, 64, vec![0u8; 18]);
        assert!(host_matmul(&qw, &[0.0; 64], 1, NumericsProfile::GgmlCpu).is_err());
        let qw = weight(fmt, 1, 64, vec![0u8; 18]);
        assert!(host_matmul(&qw, &[0.0; 63], 1, NumericsProfile::GgmlCpu).is_err());
        let qw = weight(fmt, 1, 100, vec![0u8; 100]);
        assert!(host_matmul(&qw, &[0.0; 100], 1, NumericsProfile::GgmlCpu).is_err());
    }

    /// Acceptance: a 5120 × 17408 GEMV (bonsai FFN shape, both orientations) under 50 ms on
    /// 6 threads. Release-mode numbers are the measured ones (`cargo test --release`); the
    /// debug-profile bound is looser.
    #[test]
    fn gemv_bonsai_ffn_shape_is_fast() {
        let fmt = QuantRegistry::get("q2_0").unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(6)
            .build()
            .unwrap();
        for (rows, cols) in [(17408usize, 5120usize), (5120, 17408)] {
            let rb = cols / 64 * 18;
            let w: Vec<u8> = (0..rows * rb)
                .map(|i| (i.wrapping_mul(2654435761) >> 7) as u8)
                .collect();
            let qw = weight(fmt, rows, cols, w);
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 31 % 101) as f32 - 50.0) / 25.0)
                .collect();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                let y = pool
                    .install(|| host_matmul(&qw, &x, 1, NumericsProfile::GgmlCpu))
                    .unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
                assert_eq!(y.len(), rows);
            }
            let bound = if cfg!(debug_assertions) { 0.5 } else { 0.05 };
            eprintln!("gemv {rows}x{cols}: best {:.2} ms", best * 1e3);
            assert!(best < bound, "{rows}x{cols}: {best:.4} s");
        }
    }
}
