// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_dequant`: the portable fallback of the block formats (k- and i-quants, MXFP4) that no
//! native kernel serves on a CubeCL device. The weight stays packed; every call decodes slabs of it
//! through `crate::sk::ld16` / `dc16` (bit-exact with `QuantFormat::decode_block`) into f32 and
//! multiplies them with the burn matmul (`packed::slab_matmul`). Slow, but no model is refused or
//! run on the host.
//!
//! Numerics: the `F32` class only; the ggml profiles stay with the reference kernels. Priority:
//! below every native and dense kernel, above the host ones.

use super::packed::{SLAB_VALUES, device_operands, slab_matmul};
use super::upload_weight_words;
use crate::sk::{fmt_of, qk_of};
use crate::{BlockCodec, QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat, row_bytes};
use burn::tensor::{Device, Tensor};
use konyok_core::{Error, Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_CUBE};
use std::collections::BTreeSet;
use std::sync::{Mutex, PoisonError};

/// The most tokens a call is logged as a GEMV.
const GEMV_TOKENS: usize = super::packed::GEMV_MAX_TOKENS;

/// The kernel (see the module docs).
#[derive(Debug)]
pub struct DequantMatmul;

/// The `crate::sk` decoder id of a format this kernel runs.
fn decoder(format: &dyn QuantFormat) -> Option<u32> {
    match format.codec() {
        codec @ BlockCodec::KQuant(_) => fmt_of(codec).map(|found| found.0),
        _ => None,
    }
}

/// Logs `fallback: <format> <op> on <backend>` the first time each combination runs.
fn log_once(format: &str, tokens: usize, ctx: &KernelCtx) {
    static LOGGED: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let op = if tokens <= GEMV_TOKENS {
        "gemv"
    } else {
        "gemm"
    };
    let backend = format!("{:?}", ctx.caps.kind).to_lowercase();
    let line = format!("fallback: {format} {op} on {backend}");
    let first = LOGGED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(line.clone());
    if first {
        tracing::warn!("{line}");
    }
}

impl Plugin for DequantMatmul {
    fn id(&self) -> &'static str {
        "qmatmul_dequant"
    }
    fn description(&self) -> &'static str {
        "portable fallback: block weights decoded per call to f32 + burn matmul (F32)"
    }
}

impl KernelPlugin for DequantMatmul {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        ctx.caps.cubecl_kernels.then_some(PRIORITY_CUBE)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile == NumericsProfile::F32
    }
}

impl QMatmulKernel for DequantMatmul {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        decoder(format).is_some()
    }

    fn prepare(&self, mut weight: QWeight, device: &Device) -> Result<QWeight> {
        weight.device = Some(upload_weight_words(weight.host.as_slice(), device));
        Ok(weight)
    }

    fn matmul(&self, weight: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        let [tokens, cols] = x.dims();
        let id = weight.format.id();
        let Some(format) =
            decoder(weight.format).filter(|&format| cols.is_multiple_of(qk_of(format, 0)))
        else {
            return Err(Error::InvalidInput(format!(
                "{}: {id} weight with {cols} input columns",
                weight.name
            )));
        };
        let need = row_bytes(weight.format, cols)?.checked_mul(weight.rows);
        let Some(need) = need.filter(|&need| cols == weight.cols && weight.host.len() >= need)
        else {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} columns, weight {} x {} {id} in {} bytes",
                weight.name,
                weight.rows,
                weight.cols,
                weight.host.len()
            )));
        };
        let device = x.device();
        if tokens == 0 || weight.rows == 0 {
            return Ok(Tensor::zeros([tokens, weight.rows], &device));
        }
        log_once(id, tokens, ctx);
        let (words, input) = device_operands(weight, need, x)?;
        slab_matmul(format, &words, input, [weight.rows, cols], SLAB_VALUES)
    }
}

register!(QMatmulRegistry, DequantMatmul);
