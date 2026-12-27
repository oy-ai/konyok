// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! Activation rounding as the oracles do it before a quantised dot (ARCHITECTURE.md §5.2).
//!
//! * [`quantize_q8_0_x86`]: ggml CPU `quantize_row_q8_0`, x86 AVX/AVX2 path (`arch/x86/quants.c`):
//!   `amax` over the 32-block, `d = f16(amax / 127)`, `id = 127 / amax` (0 when amax = 0),
//!   `q = round_half_even(x · id)` (`_mm256_round_ps(_MM_ROUND_NEAREST)`), saturated to i8 by the
//!   pack instructions. This is NOT `quantize_row_q8_0_ref` (`roundf(x / d)`), which ARM and
//!   no-AVX builds use — the `GgmlCpu` profile pins the x86 build.
//! * [`quantize_q8_1_cuda`]: ggml CUDA `quantize_q8_1` (`ggml-cuda/quantize.cu`): `d = amax / 127`,
//!   `q = amax == 0 ? 0 : roundf(x / d)` (round half away from zero, true IEEE division), and the
//!   block stores `ds = half2(d, sum)` — the dot kernels read `d` back *rounded to f16*.
//! * [`round_f16`] / [`round_bf16`]: `from_float` of the F16 / BF16 `vec_dot_type` (RNE).

use half::{bf16, f16};

/// Values per Q8_0 / Q8_1 activation block.
pub const QK8: usize = 32;

/// One Q8 activation block, decoded for kernels: the scale as f32 (already rounded through f16, as
/// the dot kernels read it) and the 32 signed codes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q8Block {
    /// The block scale exactly as the dot kernels use it (`f16 → f32`).
    pub d: f32,
    /// Sum of the f32 inputs (Q8_1 only; ggml stores it as f16 in `ds.y`). 0 for Q8_0.
    pub s: f32,
    pub qs: [i8; QK8],
}

impl Q8Block {
    /// The ggml `block_q8_0` bytes (`f16 d; i8 qs[32]`).
    pub fn to_q8_0_bytes(&self) -> [u8; 34] {
        let mut out = [0u8; 34];
        out[..2].copy_from_slice(&f16::from_f32(self.d).to_le_bytes());
        for (o, &q) in out[2..].iter_mut().zip(&self.qs) {
            *o = q as u8;
        }
        out
    }
}

/// `x` rounded to the nearest integer, ties to even, saturated to i8 — `_mm256_round_ps` with
/// `_MM_ROUND_NEAREST`, `_mm256_cvtps_epi32`, then `packs_epi32` / `packs_epi16`. NaN converts to
/// `i32::MIN`, which the packs saturate to -128.
#[inline]
fn rne_i8(v: f32) -> i8 {
    let r = v.round_ties_even();
    if r.is_nan() {
        return i8::MIN;
    }
    r.clamp(-128.0, 127.0) as i8
}

/// C `roundf` (half away from zero) computed exactly (`f32::round` is exactly that). C converts
/// the float to `int8_t`, which is exact for `|v| <= 127` (always, since `|x/d| <= 127`).
#[inline]
fn roundf_i8(v: f32) -> i8 {
    v.round().clamp(-128.0, 127.0) as i8
}

/// `amax` of a block as the x86 code computes it: `max(|x|)` with `_mm256_max_ps` (a NaN input
/// propagates as the second operand rule dictates; inputs are finite in practice).
#[inline]
fn amax(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |m, v| {
        let a = v.abs();
        if a > m { a } else { m }
    })
}

/// ggml x86 `quantize_row_q8_0` of one 32-value block.
pub fn quantize_block_q8_0_x86(x: &[f32; QK8]) -> Q8Block {
    let m = amax(x);
    let d = f16::from_f32(m / 127.0).to_f32();
    let id = if m != 0.0 { 127.0 / m } else { 0.0 };
    let mut qs = [0i8; QK8];
    for (q, &v) in qs.iter_mut().zip(x) {
        *q = rne_i8(v * id);
    }
    Q8Block { d, s: 0.0, qs }
}

/// ggml x86 `quantize_row_q8_0` of a row (`x.len()` must be a multiple of 32; callers validate).
pub fn quantize_q8_0_x86(x: &[f32]) -> Vec<Q8Block> {
    x.as_chunks::<QK8>()
        .0
        .iter()
        .map(quantize_block_q8_0_x86)
        .collect()
}

/// ggml CUDA `quantize_q8_1` of one 32-value block (`d` and `s` returned rounded through f16, as
/// the dot kernels read `ds`). `s` is summed in the order of `warp_reduce_sum<32>`.
pub fn quantize_block_q8_1_cuda(x: &[f32; QK8]) -> Q8Block {
    let m = amax(x);
    let d = m / 127.0;
    let mut qs = [0i8; QK8];
    if m != 0.0 {
        for (q, &v) in qs.iter_mut().zip(x) {
            *q = roundf_i8(v / d);
        }
    }
    let s = xor_butterfly_sum(x);
    Q8Block {
        d: f16::from_f32(d).to_f32(),
        s: f16::from_f32(s).to_f32(),
        qs,
    }
}

/// ggml CUDA `quantize_q8_1` of a row.
pub fn quantize_q8_1_cuda(x: &[f32]) -> Vec<Q8Block> {
    x.as_chunks::<QK8>()
        .0
        .iter()
        .map(quantize_block_q8_1_cuda)
        .collect()
}

/// The value every lane holds after ggml's `warp_reduce_sum<32>` (`x += shfl_xor(x, off)` for
/// off = 16, 8, 4, 2, 1). Lane `l` adds its partner `l ^ off`; float addition is commutative, so all
/// lanes agree bit for bit and lane 0's value is returned.
pub fn xor_butterfly_sum(v: &[f32; 32]) -> f32 {
    let mut a = *v;
    let mut off = 16;
    while off > 0 {
        let prev = a;
        for (l, x) in a.iter_mut().enumerate() {
            *x = prev[l] + prev[l ^ off];
        }
        off >>= 1;
    }
    a[0]
}

/// `from_float` of the F16 `vec_dot_type` (`_mm256_cvtps_ph(x, 0)`, round to nearest even).
pub fn round_f16(x: &[f32]) -> Vec<f16> {
    x.iter().map(|&v| f16::from_f32(v)).collect()
}

/// `from_float` of the BF16 `vec_dot_type` (`GGML_FP32_TO_BF16`: round to nearest even).
pub fn round_bf16(x: &[f32]) -> Vec<bf16> {
    x.iter().map(|&v| bf16::from_f32(v)).collect()
}

/// The activation a plain `dtype` weight is dotted with under `GgmlCuda`, rounded in place: BF16
/// and F16 weights get the activation rounded to their own type (round to nearest even), F32
/// weights keep it. That is ggml's CPU `vec_dot_type` (the L3 reference) and what llama.cpp-hh
/// CUDA's prefill paths for these weights (mmf / cuBLAS `GemmEx`) feed the tensor cores; only its
/// decode mmvf reads f32 activations, and the engine rounds there too (closer to the reference).
/// Bonsai's `ssm_alpha` / `ssm_beta` (BF16) are why it matters: unrounded, layer 0's alpha sat
/// 6e-4 (relative RMS) off the CPU's (task engine-l3-bisect, 11-07).
pub fn round_plain_act(dtype: konyok_core::DType, x: &mut [f32]) {
    match dtype {
        konyok_core::DType::BF16 => x.iter_mut().for_each(|v| *v = bf16::from_f32(*v).to_f32()),
        konyok_core::DType::F16 => x.iter_mut().for_each(|v| *v = f16::from_f32(*v).to_f32()),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_act_rounding_is_the_weight_type() {
        let x = [1.0f32 + f32::EPSILON, 0.1, -3.3e-3, 70000.0, 1e-7, -2.5e-6];
        let (mut b, mut h, mut f) = (x, x, x);
        round_plain_act(konyok_core::DType::BF16, &mut b);
        round_plain_act(konyok_core::DType::F16, &mut h);
        round_plain_act(konyok_core::DType::F32, &mut f);
        for i in 0..x.len() {
            assert_eq!(b[i].to_bits(), bf16::from_f32(x[i]).to_f32().to_bits());
            assert_eq!(h[i].to_bits(), f16::from_f32(x[i]).to_f32().to_bits());
            assert_eq!(f[i].to_bits(), x[i].to_bits());
        }
    }

    /// `amax = 127` makes `id = 1`, so `x * id = x` and the .5 ties expose the rounding rule.
    #[test]
    fn q8_0_x86_rounds_half_to_even() {
        let mut x = [0.0f32; 32];
        x[0] = 127.0;
        x[1] = 0.5;
        x[2] = 1.5;
        x[3] = 2.5;
        x[4] = -0.5;
        x[5] = -2.5;
        let b = quantize_block_q8_0_x86(&x);
        assert_eq!(&b.qs[..6], &[127, 0, 2, 2, 0, -2]);
        assert_eq!(b.d, 1.0);
    }

    #[test]
    fn q8_1_cuda_rounds_half_away() {
        let mut x = [0.0f32; 32];
        x[0] = 127.0;
        x[1] = 0.5;
        x[2] = 2.5;
        x[3] = -2.5;
        let b = quantize_block_q8_1_cuda(&x);
        assert_eq!(&b.qs[..4], &[127, 1, 3, -3]);
        assert_eq!(b.d, 1.0);
        assert_eq!(b.s, 127.5);
    }

    #[test]
    fn zero_block_quantises_to_zero() {
        let x = [0.0f32; 32];
        assert_eq!(quantize_block_q8_0_x86(&x).qs, [0; 32]);
        assert_eq!(quantize_block_q8_1_cuda(&x).qs, [0; 32]);
    }

    #[test]
    fn butterfly_is_a_full_sum() {
        let v: [f32; 32] = std::array::from_fn(|i| i as f32);
        assert_eq!(xor_butterfly_sum(&v), 496.0);
    }
}
