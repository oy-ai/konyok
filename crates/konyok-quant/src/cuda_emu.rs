// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! Host emulation of ggml CUDA's quantised mat-vec (`mul_mat_vec_q`, MMVQ) — the `GgmlCuda` profile
//! for block-quantised weights (ARCHITECTURE.md §5.2). Read from llama.cpp-hh `ggml-cuda/mmvq.cu`,
//! `vecdotq.cuh`, `quantize.cu` (RTX 3090 = `MMVQ_PARAMETERS_GENERIC`):
//!
//! * activations → Q8_1 ([`crate::act::quantize_q8_1_cuda`]); the dot reads `d` as f16;
//! * a *unit* is what one `vec_dot_*_q8_1` call covers: one 32-value chunk for `Affine2Bit`
//!   (`VDR = 1`, `qi = group/32`), 8 values for Q8_0 (`VDR = 2`, `qi = 8`); unit result
//!   `(d_w · d_a) · (float) isum` with `isum` the exact `dp4a` sum;
//! * `nwarps` = 4 for 1-4 tokens, 2 for 5-8 (`calc_nwarps`, generic table); thread `tid` of
//!   `32 · nwarps` accumulates units `tid, tid + 32·nwarps, …` in order: `tmp += unit`, contracted by
//!   nvcc (`--fmad=true`) to `tmp = fma(d_w·d_a, isum, tmp)`;
//! * warps 1.. park their partials in shared memory, warp 0 lane `x` adds them in warp order, then
//!   `warp_reduce_sum<32>` (xor butterfly 16, 8, 4, 2, 1), lane 0 writes.
//!
//! What is assumed, not yet checked against a GPU dump: the FMA contraction of `tmp +=` (nvcc
//! default) and that NVRTC/NVCC division in `quantize_q8_1` is IEEE (no `--use_fast_math` in the
//! fork's CUDA flags). Batches > 8 tokens run MMQ in ggml (a different order); this emulation keeps
//! the MMVQ order there, so `GgmlCuda` is exact only for decode-sized batches. The verdict on L3
//! uses the pre-registered tolerances, not bit equality.

use crate::act::{Q8Block, QK8, quantize_q8_1_cuda, xor_butterfly_sum};
use crate::ggml::isum_2bit;
use crate::{BlockCodec, QuantFormat};
use half::f16;
use konyok_core::{Error, Result};

/// The MMVQ dot family of a weight format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaDot {
    /// 2-bit affine codes, `group` values per scale (multiple of 32).
    Affine2Bit { group: usize },
    /// Q8_0.
    SymInt8,
}

impl CudaDot {
    pub fn of(fmt: &dyn QuantFormat) -> Result<CudaDot> {
        match fmt.codec() {
            BlockCodec::Affine2Bit { group } if group > 0 && group.is_multiple_of(QK8) => {
                Ok(CudaDot::Affine2Bit { group })
            }
            BlockCodec::SymInt8 { group: 32 } => Ok(CudaDot::SymInt8),
            other => Err(Error::Unsupported(format!(
                "{}: no ggml CUDA MMVQ emulation for codec {other:?}",
                fmt.id()
            ))),
        }
    }

    /// Activation values one `vec_dot_*_q8_1` call covers.
    pub const fn unit_elems(self) -> usize {
        match self {
            CudaDot::Affine2Bit { .. } => 32,
            CudaDot::SymInt8 => 8,
        }
    }

    /// Weight values per block (K must be a multiple).
    pub const fn group(self) -> usize {
        match self {
            CudaDot::Affine2Bit { group } => group,
            CudaDot::SymInt8 => 32,
        }
    }

    /// Bytes per weight block.
    pub const fn block_bytes(self) -> usize {
        match self {
            CudaDot::Affine2Bit { group } => 2 + group / 4,
            CudaDot::SymInt8 => 34,
        }
    }

    /// `(scale, isum)` of unit `u` of a weight row against Q8_1 activations: the unit's value is
    /// `scale · isum`, `scale = d_w · d_a` in f32.
    #[inline]
    pub fn unit(self, w: &[u8], a: &[Q8Block], u: usize) -> (f32, i32) {
        match self {
            CudaDot::Affine2Bit { group } => {
                let sub = group / QK8;
                let (b, k) = (u / sub, u % sub);
                let bb = 2 + group / 4;
                let blk = &w[b * bb..(b + 1) * bb];
                let d2 = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                (d2 * a[u].d, isum_2bit(&blk[2 + k * 8..], &a[u].qs))
            }
            CudaDot::SymInt8 => {
                let (b, p) = (u / 4, u % 4);
                let blk = &w[b * 34..(b + 1) * 34];
                let d0 = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let y = &a[b];
                let mut s = 0i32;
                for j in 8 * p..8 * p + 8 {
                    s += i32::from(blk[2 + j] as i8) * i32::from(y.qs[j]);
                }
                (d0 * y.d, s)
            }
        }
    }
}

/// `calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC)`.
pub const fn mmvq_nwarps(tokens: usize) -> usize {
    match tokens {
        0..=4 => 4,
        5..=8 => 2,
        _ => 1,
    }
}

/// One output element as MMVQ computes it (`batch_tokens` = the `ncols_dst` of the launch, which
/// fixes `nwarps`).
pub fn mmvq_row(dot: CudaDot, w: &[u8], a: &[Q8Block], k: usize, batch_tokens: usize) -> f32 {
    let nthreads = 32 * mmvq_nwarps(batch_tokens);
    let units = k / dot.unit_elems();
    let mut tmp = vec![0.0f32; nthreads];
    for (tid, t) in tmp.iter_mut().enumerate() {
        let mut u = tid;
        while u < units {
            let (scale, isum) = dot.unit(w, a, u);
            *t = scale.mul_add(isum as f32, *t);
            u += nthreads;
        }
    }
    let lanes: [f32; 32] = std::array::from_fn(|x| {
        let mut v = tmp[x];
        for wp in 1..nthreads / 32 {
            v += tmp[32 * wp + x];
        }
        v
    });
    xor_butterfly_sum(&lanes)
}

/// `y[t, r]` for all tokens (`x`: `[tokens, k]`), rows `rows` of `w` (row-major, ggml layout).
pub fn mmvq_matmul(dot: CudaDot, w: &[u8], rows: usize, x: &[f32], k: usize) -> Result<Vec<f32>> {
    if k == 0 || !k.is_multiple_of(dot.group()) || !x.len().is_multiple_of(k) {
        return Err(Error::InvalidInput(format!(
            "mmvq: k = {k} must be a positive multiple of {}",
            dot.group()
        )));
    }
    let rb = k / dot.group() * dot.block_bytes();
    if w.len() < rows * rb {
        return Err(Error::InvalidInput(format!(
            "mmvq: {rows} rows need {} bytes, have {}",
            rows * rb,
            w.len()
        )));
    }
    let tokens = x.len() / k;
    let acts: Vec<Vec<Q8Block>> = x.chunks_exact(k).map(quantize_q8_1_cuda).collect();
    let mut y = vec![0.0f32; tokens * rows];
    for (t, a) in acts.iter().enumerate() {
        for r in 0..rows {
            y[t * rows + r] = mmvq_row(dot, &w[r * rb..(r + 1) * rb], a, k, tokens);
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantRegistry;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    /// The exact value is the f64 sum of `scale * isum` over the units; the warp count changes the
    /// order (and possibly the bits), never the value beyond rounding.
    #[test]
    fn mmvq_matches_a_plain_sum_within_float_noise() {
        let mut s = 7u64;
        let k = 5120;
        let group = 128;
        let rb = k / group * 34;
        let mut w = vec![0u8; rb];
        for (i, b) in w.iter_mut().enumerate() {
            *b = if i % 34 < 2 { 0 } else { lcg(&mut s) as u8 };
        }
        for blk in w.as_chunks_mut::<34>().0 {
            blk[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
        }
        let x: Vec<f32> = (0..k)
            .map(|_| (lcg(&mut s) % 2000) as f32 / 1000.0 - 1.0)
            .collect();
        let dot = CudaDot::Affine2Bit { group };
        let y = mmvq_matmul(dot, &w, 1, &x, k).unwrap();
        let a = quantize_q8_1_cuda(&x);
        let exact: f64 = (0..k / 32)
            .map(|u| {
                let (sc, is) = dot.unit(&w, &a, u);
                f64::from(sc) * f64::from(is)
            })
            .sum();
        assert!((f64::from(y[0]) - exact).abs() < 1e-4 * exact.abs().max(1.0));
        let y8 = mmvq_row(dot, &w, &a, k, 8);
        assert!((y8 - y[0]).abs() < 1e-4);
    }

    /// Every activation code is 127 with scale `f16(1/127)`: `32 · 127 · f16(1/127) ≈ 32`.
    #[test]
    fn q8_0_units_cover_the_block() {
        let fmt = QuantRegistry::get("q8_0").unwrap();
        let dot = CudaDot::of(fmt).unwrap();
        let mut w = vec![0u8; 34];
        w[..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        for j in 0..32 {
            w[2 + j] = 1;
        }
        let x = vec![1.0f32; 32];
        let y = mmvq_matmul(dot, &w, 1, &x, 32).unwrap();
        assert!((y[0] - 32.0).abs() < 0.01, "{}", y[0]);
        assert!(mmvq_matmul(dot, &w, 1, &x[..16], 16).is_err());
    }
}
