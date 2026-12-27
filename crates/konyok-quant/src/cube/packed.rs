// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_kq_packed`: Q4_K / Q5_K / Q6_K weights on CUDA and Vulkan under the `F32` profile stay
//! on the device as the packed ggml blocks they are stored in ([`upload_weight_words`]), instead of
//! `qmatmul_kquant_dense`'s dense f32 copy (4 bytes per weight: Qwen3.5-2B Q4_K_M held 7.2 GB of a
//! 6 GB GTX 1660 Ti, which paged it over the bus on every token; the 4B models ran out of memory).
//!
//! * Decode (at most [`GEMV_MAX_TOKENS`] tokens): [`kq_gemv_cube::gemv`], the portable GEMV.
//! * Prefill: per call, slabs of at most [`SLAB_VALUES`] weights are decoded by [`dequant_slab`]
//!   (`crate::sk::ld16` / `dc16`) into a transient f32 `[cols, slab rows]` matrix for the burn
//!   matmul `qmatmul_dense` runs; the matrix goes back to the pool after the call.
//!
//! Numerics: the `F32` class (exact weights, f32 sums in blocked orders). `TorchF32` keeps
//! `qmatmul_kquant_dense`.

use super::kq_gemv_cube::{self, GemvFmt};
use super::{to_cube, to_cube_f, u32_of, units_per_cube, upload_weight_words, upload_words};
use crate::sk::{F_Q4_K, F_Q5_K, F_Q6_K, RAW, bb_of, dc16, ld16, qk_of, tab_of};
use crate::{BlockCodec, KQuantKind, QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat};
use burn::tensor::{DType, Int, TensorData};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use konyok_backend::{DeviceKind, burn_cubecl, cubecl, kernel_output};
use konyok_core::{Error, Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin};

/// A burn matrix (the name `Tensor` is the `#[cube]` tensor here).
type Matrix = burn::tensor::Tensor<2>;

/// Most tokens the GEMV takes; more go to the slab GEMM.
pub const GEMV_MAX_TOKENS: usize = 8;

/// Most weights the prefill decodes at once (64 MiB of f32).
pub const SLAB_VALUES: usize = 1 << 24;

/// The GEMV format and the `crate::sk` decoder id of a format this kernel runs.
pub fn packed_format(format: &dyn QuantFormat) -> Option<(GemvFmt, u32)> {
    match format.codec() {
        BlockCodec::KQuant(KQuantKind::Q4K) => Some((GemvFmt::Q4K, F_Q4_K)),
        BlockCodec::KQuant(KQuantKind::Q5K) => Some((GemvFmt::Q5K, F_Q5_K)),
        BlockCodec::KQuant(KQuantKind::Q6K) => Some((GemvFmt::Q6K, F_Q6_K)),
        _ => None,
    }
}

/// Unit `unit` decodes the 16 values of row `first + unit % rows`, columns `16·(unit / rows) ..`,
/// into `out` (`[cols, rows]`, contiguous): consecutive units write consecutive rows.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dequant_slab(
    words: &Tensor<i32>,
    table: &Tensor<i32>,
    out: &mut Tensor<f32>,
    first: u32,
    rows: u32,
    cols: u32,
    #[comptime] format: u32,
    #[comptime] group: u32,
) {
    let (rows, cols) = (rows as usize, cols as usize);
    let unit = ABSOLUTE_POS;
    if unit < rows * (cols / 16) {
        let (row, chunk) = (unit % rows, unit / rows);
        let block = comptime![qk_of(format, group)];
        let bytes = comptime![bb_of(format, group)];
        let start = ((first as usize + row) * (cols / block) + chunk * 16 / block) * bytes;
        let inner = (chunk * 16) % block;
        let mut raw = Array::<u32>::new(RAW);
        let mut values = Array::<f32>::new(16usize);
        ld16(words, table, start, inner, &mut raw, 0, format, group);
        dc16(&raw, table, 0, inner, &mut values, format, group);
        #[unroll]
        for item in 0..16usize {
            out[(chunk * 16 + item) * rows + row] = values[item];
        }
    }
}

/// `[tokens, rows] = x · Wᵀ` for the packed weight `words` (`rows × cols` values of `format`, from
/// [`upload_words`]) and the contiguous f32 `input`; the prefill decodes `slab` weights at most at
/// once.
pub fn packed_matmul(
    format: (GemvFmt, u32),
    words: &CubeTensor,
    input: CubeTensor,
    [rows, cols, tokens]: [usize; 3],
    slab: usize,
) -> Result<Matrix> {
    let client = input.client.clone();
    let plane_ops = client
        .properties()
        .features
        .plane
        .contains(cubecl::features::Plane::Ops);
    if tokens <= GEMV_MAX_TOKENS
        && plane_ops
        && kq_gemv_cube::plane_width(&client).is_some_and(|width| width >= 8)
    {
        let out = kq_gemv_cube::gemv(format.0, words, &input, rows, cols, tokens)?;
        return Ok(Matrix::from_primitive::<CubeBackend>(out));
    }
    slab_matmul(format.1, words, input, [rows, cols], slab)
}

/// The packed words (the first `need` bytes of `weight`) and the f32 input of a call, both
/// contiguous on the device of `x`. The uploaded copy is used when it lives there.
pub(super) fn device_operands(
    weight: &QWeight,
    need: usize,
    x: Matrix,
) -> Result<(CubeTensor, CubeTensor)> {
    let device = x.device();
    let words = match &weight.device {
        Some(uploaded) if uploaded.device() == device => uploaded.clone(),
        _ => upload_words(&weight.host.as_slice()[..need], &device),
    };
    let words = into_contiguous(to_cube(words, &weight.name)?);
    let x = if x.dtype() == DType::F32 {
        x
    } else {
        x.cast(DType::F32)
    };
    let input = into_contiguous(to_cube_f(x, &weight.name)?);
    Ok((words, input))
}

/// `[tokens, rows] = x · Wᵀ` for any block format of `crate::sk` without a group (`format` its id):
/// slabs of at most `slab` weights are decoded to a transient f32 `[cols, slab rows]` matrix for
/// the burn matmul. `words` from [`upload_words`], `input` contiguous f32 `[tokens, cols]`.
pub(super) fn slab_matmul(
    format: u32,
    words: &CubeTensor,
    input: CubeTensor,
    [rows, cols]: [usize; 2],
    slab: usize,
) -> Result<Matrix> {
    let client = input.client.clone();
    let device = input.device.clone();
    let x = Matrix::from_primitive::<CubeBackend>(input);
    let table = tab_of(format);
    let size = table.len();
    let table =
        burn::tensor::Tensor::<1, Int>::from_data(TensorData::new(table, [size]), &x.device());
    let table = to_cube(table, "packed table")?;
    let step = (slab / cols).max(1);
    let width = units_per_cube(&client).clamp(1, 256);
    let mut parts = Vec::with_capacity(rows.div_ceil(step));
    for first in (0..rows).step_by(step) {
        let count = step.min(rows - first);
        let dense = kernel_output(
            client.clone(),
            device.clone(),
            [cols, count].into(),
            DType::F32,
        );
        let units = count * (cols / 16);
        dequant_slab::launch(
            &client,
            CubeCount::Static(u32_of(units.div_ceil(width as usize), "slab cubes")?, 1, 1),
            CubeDim::new_1d(width),
            words.clone().into_tensor_arg(),
            table.clone().into_tensor_arg(),
            dense.clone().into_tensor_arg(),
            u32_of(first, "first row")?,
            u32_of(count, "slab rows")?,
            u32_of(cols, "cols")?,
            format,
            0,
        );
        parts.push(
            x.clone()
                .matmul(Matrix::from_primitive::<CubeBackend>(dense)),
        );
    }
    match parts.len() {
        1 => parts
            .pop()
            .ok_or_else(|| Error::Internal("packed: no slab".into())),
        _ => Ok(Matrix::cat(parts, 1)),
    }
}

/// The kernel (see the module docs).
#[derive(Debug)]
pub struct PackedMatmul;

impl Plugin for PackedMatmul {
    fn id(&self) -> &'static str {
        "qmatmul_kq_packed"
    }
    fn description(&self) -> &'static str {
        "Q4_K/Q5_K/Q6_K kept packed on CUDA/Vulkan (F32): cube GEMV, per-call slab dequant + matmul"
    }
}

impl KernelPlugin for PackedMatmul {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        (ctx.caps.cubecl_kernels && matches!(ctx.caps.kind, DeviceKind::Cuda | DeviceKind::Vulkan))
            .then_some(crate::dense::PRIORITY_DENSE + 1)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile == NumericsProfile::F32
    }
}

impl QMatmulKernel for PackedMatmul {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        packed_format(format).is_some()
    }

    fn prepare(&self, mut weight: QWeight, device: &burn::tensor::Device) -> Result<QWeight> {
        weight.device = Some(upload_weight_words(weight.host.as_slice(), device));
        Ok(weight)
    }

    fn matmul(&self, weight: &QWeight, x: Matrix, _ctx: &KernelCtx) -> Result<Matrix> {
        let [tokens, cols] = x.dims();
        let format = packed_format(weight.format).filter(|found| cols.is_multiple_of(found.0.qk()));
        let need = format.map_or(usize::MAX, |found| found.0.row_bytes(cols) * weight.rows);
        let Some(format) = format.filter(|_| cols == weight.cols && weight.host.len() >= need)
        else {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} columns, weight {} x {} {} in {} bytes",
                weight.name,
                weight.rows,
                weight.cols,
                weight.format.id(),
                weight.host.len()
            )));
        };
        let device = x.device();
        if tokens == 0 || weight.rows == 0 {
            return Ok(Matrix::zeros([tokens, weight.rows], &device));
        }
        let (words, input) = device_operands(weight, need, x)?;
        packed_matmul(
            format,
            &words,
            input,
            [weight.rows, cols, tokens],
            SLAB_VALUES,
        )
    }
}

register!(QMatmulRegistry, PackedMatmul);

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    /// The GEMV and the slab GEMM (one slab and several) against the f64 dot of the decoded rows.
    #[test]
    fn packed_matches_the_decoded_rows() {
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let formats = [
            (GemvFmt::Q4K, F_Q4_K),
            (GemvFmt::Q5K, F_Q5_K),
            (GemvFmt::Q6K, F_Q6_K),
        ];
        let shapes = [
            (70, 512, 1, SLAB_VALUES),
            (33, 768, 5, SLAB_VALUES),
            (300, 512, 40, 32_768),
        ];
        let cases: Vec<_> = formats
            .into_iter()
            .flat_map(|format| shapes.map(|shape| (format, shape)))
            .collect();
        for (spec, device) in konyok_kernel::devices() {
            let mut random = konyok_kernel::Rng(7);
            for &(format, (rows, cols, tokens, slab)) in &cases {
                let bytes = kq_gemv_cube::random_weight(&mut random, format.0, rows, cols);
                let input: Vec<f32> = (0..tokens * cols).map(|_| random.unit()).collect();
                let words = to_cube(upload_words(&bytes, &device), "words").unwrap();
                let activations = konyok_kernel::upload_f32(&device, input.clone(), tokens, cols);
                let shape = [rows, cols, tokens];
                let got = packed_matmul(format, &words, activations.unwrap(), shape, slab);
                let got = got.unwrap().into_data().try_into_vec_as::<f32>().unwrap();
                let stride = format.0.row_bytes(cols);
                for (row, block) in bytes.chunks_exact(stride).take(rows).enumerate() {
                    let dense = kq_gemv_cube::dequant_row(format.0, block);
                    for token in 0..tokens {
                        let terms = || dense.iter().zip(&input[token * cols..][..cols]);
                        let want: f64 = terms().map(|(value, &item)| value * f64::from(item)).sum();
                        let size: f64 = terms()
                            .map(|(value, &item)| (value * f64::from(item)).abs())
                            .sum();
                        let value = f64::from(got[token * rows + row]);
                        assert!(
                            (value - want).abs() <= 1e-6 + size * cols as f64 * 6e-8,
                            "{spec} {format:?} {rows}x{cols}x{tokens} {token},{row}: {value} {want}"
                        );
                    }
                }
            }
        }
    }
}
