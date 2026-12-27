// SPDX-License-Identifier: Apache-2.0

//! `std::arch` integer block dots for the fast CPU kernel, runtime-detected, with the scalar
//! oracle (`crate::ggml`) as the fallback. Every routine returns exactly what its scalar twin
//! returns (integers are exact; float steps use the same operations in the same order) — tested
//! below against the scalar code on random data.
//!
//! Safety model: the `#[target_feature]` functions are safe to call only where the feature exists;
//! [`Isa`] variants are constructed only after runtime detection, so its methods' `unsafe` calls
//! hold. Every raw load reads from a slice re-sliced to the exact length loaded (bounds-checked).

use crate::act::{Q8Block, QK8};

/// The instruction set the kernel runs with, detected once per call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Isa {
    /// The best instruction set this CPU supports.
    pub fn detect() -> Isa {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Isa::Avx2Fma;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Isa::Neon;
            }
        }
        Isa::Scalar
    }

    /// Every instruction set usable on this CPU (tests compare them all).
    pub fn available() -> Vec<Isa> {
        let mut v = vec![Isa::Scalar];
        let best = Isa::detect();
        if best != Isa::Scalar {
            v.push(best);
        }
        v
    }

    /// ggml's 2-bit block dot (`vec_dot_{q2_0,pq2_0}_q8_0`, the `GgmlCpu` oracle's contraction
    /// [`crate::ggml::GGML_CPU_ORACLE`]: unfused accumulations) over one weight row.
    /// `w.len() == blocks · (2 + group/4)`, `a.len() == blocks · group/32` (checked by the caller).
    pub fn dot_affine2(self, group: usize, w: &[u8], a: &[Q8Block]) -> f32 {
        match self {
            Isa::Scalar => crate::ggml::dot_affine2(group, w, a, crate::ggml::GGML_CPU_ORACLE),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Avx2Fma` is only constructed by `detect` after both features were detected.
            Isa::Avx2Fma => unsafe { x86::dot_affine2(group, w, a) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Neon` is only constructed by `detect` after NEON was detected.
            Isa::Neon => unsafe { arm::dot_affine2(group, w, a) },
        }
    }

    /// x86 AVX2 `ggml_vec_dot_q8_0_q8_0` over one weight row (`w.len() == a.len() · 34`).
    pub fn dot_q8_0(self, w: &[u8], a: &[Q8Block]) -> f32 {
        match self {
            Isa::Scalar => crate::ggml::dot_q8_0(w, a),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Avx2Fma` is only constructed by `detect` after both features were detected.
            Isa::Avx2Fma => unsafe { x86::dot_q8_0(w, a) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Neon` is only constructed by `detect` after NEON was detected.
            Isa::Neon => unsafe { arm::dot_q8_0(w, a) },
        }
    }
}

#[inline]
fn f16_le(b: &[u8]) -> f32 {
    half::f16::from_le_bytes([b[0], b[1]]).to_f32()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Q8Block, QK8, f16_le};
    use std::arch::x86_64::*;

    /// Exact `Σ (code − 1) · qy` of one 32-value sub-block (the first 8 bytes of `qs`; panics on
    /// fewer).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn isum_2bit(qs: &[u8], qy: &[i8; QK8]) -> i32 {
        let idxlo = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        let idxhi = _mm_setr_epi8(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
        let mul = _mm256_setr_epi16(64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1);
        let three = _mm256_set1_epi16(3);
        let mut b8 = [0u8; 16];
        b8[..8].copy_from_slice(&qs[..8]);
        // SAFETY: `b8` is 16 readable bytes; loadu has no alignment requirement.
        let src = unsafe { _mm_loadu_si128(b8.as_ptr().cast()) };
        let rep = _mm256_set_m128i(_mm_shuffle_epi8(src, idxhi), _mm_shuffle_epi8(src, idxlo));
        let r0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rep));
        let r1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(rep));
        let r0 = _mm256_and_si256(_mm256_srli_epi16::<6>(_mm256_mullo_epi16(r0, mul)), three);
        let r1 = _mm256_and_si256(_mm256_srli_epi16::<6>(_mm256_mullo_epi16(r1, mul)), three);
        let codes = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r0, r1));
        // SAFETY: `qy` is exactly 32 readable bytes; loadu has no alignment requirement.
        let y = unsafe { _mm256_loadu_si256(qy.as_ptr().cast()) };
        let ones16 = _mm256_set1_epi16(1);
        let dp = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, y), ones16);
        let sy = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), y), ones16);
        hsum_i32_8(_mm256_sub_epi32(dp, sy))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_i32_8(a: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
        let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
        _mm_cvtsi128_si32(s)
    }

    /// Callable only where AVX2 + FMA are available. `w` holds at most `a.len() / (group/32)`
    /// blocks of `2 + group/4` bytes (asserted).
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn dot_affine2(group: usize, w: &[u8], a: &[Q8Block]) -> f32 {
        let bb = 2 + group / 4;
        let sub = group / QK8;
        assert!(w.len() / bb * sub <= a.len());
        let mut sumf = 0.0f32;
        for (i, blk) in w.chunks_exact(bb).enumerate() {
            let d0 = f16_le(blk);
            let mut sumi = 0.0f32;
            for k in 0..sub {
                let y = &a[i * sub + k];
                let is = isum_2bit(&blk[2 + k * 8..], &y.qs);
                sumi += y.d * is as f32;
            }
            sumf += d0 * sumi;
        }
        sumf
    }

    /// Callable only where AVX2 + FMA are available. `w.len() >= a.len() · 34` (asserted).
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn dot_q8_0(w: &[u8], a: &[Q8Block]) -> f32 {
        assert!(w.len() >= a.len() * 34);
        let mut acc = _mm256_setzero_ps();
        let ones16 = _mm256_set1_epi16(1);
        for (blk, y) in w.as_chunks::<34>().0.iter().zip(a) {
            let d = _mm256_set1_ps(f16_le(blk) * y.d);
            // SAFETY: `blk[2..]` is 32 readable bytes; loadu has no alignment requirement.
            let qx = unsafe { _mm256_loadu_si256(blk[2..].as_ptr().cast()) };
            // SAFETY: `y.qs` is 32 readable bytes.
            let qy = unsafe { _mm256_loadu_si256(y.qs.as_ptr().cast()) };
            let ax = _mm256_sign_epi8(qx, qx);
            let sy = _mm256_sign_epi8(qy, qx);
            let q = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16));
            acc = _mm256_fmadd_ps(d, q, acc);
        }
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` is 8 writable f32s; storeu has no alignment requirement.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        crate::ggml::hsum_float_8(&lanes)
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{Q8Block, QK8, f16_le};
    use std::arch::aarch64::*;

    /// Exact `Σ (code − 1) · qy` of one 32-value sub-block (the first 8 bytes of `qs`; panics on
    /// fewer).
    #[inline]
    #[target_feature(enable = "neon")]
    fn isum_2bit(qs: &[u8], qy: &[i8; QK8]) -> i32 {
        let qs = &qs[..8];
        // SAFETY: `qs` is exactly 8 readable bytes.
        let b = unsafe { vld1_u8(qs.as_ptr()) };
        // SAFETY: `qy` is exactly 32 readable bytes.
        let q = unsafe { vld4_s8(qy.as_ptr()) };
        let three = vdup_n_u8(3);
        let one = vdup_n_s8(1);
        let c0 = vsub_s8(vreinterpret_s8_u8(vand_u8(b, three)), one);
        let c1 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8::<2>(b), three)), one);
        let c2 = vsub_s8(vreinterpret_s8_u8(vand_u8(vshr_n_u8::<4>(b), three)), one);
        let c3 = vsub_s8(vreinterpret_s8_u8(vshr_n_u8::<6>(b)), one);
        let mut acc = vdupq_n_s32(0);
        acc = vpadalq_s16(acc, vmull_s8(c0, q.0));
        acc = vpadalq_s16(acc, vmull_s8(c1, q.1));
        acc = vpadalq_s16(acc, vmull_s8(c2, q.2));
        acc = vpadalq_s16(acc, vmull_s8(c3, q.3));
        vaddvq_s32(acc)
    }

    /// Callable only where NEON is available; sizes as in the x86 twin (asserted).
    #[target_feature(enable = "neon")]
    pub(super) fn dot_affine2(group: usize, w: &[u8], a: &[Q8Block]) -> f32 {
        let bb = 2 + group / 4;
        let sub = group / QK8;
        assert!(w.len() / bb * sub <= a.len());
        let mut sumf = 0.0f32;
        for (i, blk) in w.chunks_exact(bb).enumerate() {
            let d0 = f16_le(blk);
            let mut sumi = 0.0f32;
            for k in 0..sub {
                let y = &a[i * sub + k];
                let is = isum_2bit(&blk[2 + k * 8..], &y.qs);
                sumi += y.d * is as f32;
            }
            sumf += d0 * sumi;
        }
        sumf
    }

    /// The 8 x86 lanes (sums of 4 consecutive products) of one Q8_0 × Q8_0 block. Equal to
    /// `ggml::q8_0_lanes` whenever the activation has no −128 (ours never do: |x·127/amax| <= 127).
    ///
    /// Panics when `x` has fewer than 32 bytes.
    #[inline]
    #[target_feature(enable = "neon")]
    fn lanes(x: &[u8], y: &[i8; QK8]) -> [i32; 8] {
        let x = &x[..32];
        let mut out = [0i32; 8];
        for h in 0..2 {
            // SAFETY: 16 bytes at offset 16h are readable in both inputs.
            let xv = unsafe { vld1q_s8(x[16 * h..].as_ptr().cast()) };
            // SAFETY: as above.
            let yv = unsafe { vld1q_s8(y[16 * h..].as_ptr()) };
            let lo = vmull_s8(vget_low_s8(xv), vget_low_s8(yv));
            let hi = vmull_s8(vget_high_s8(xv), vget_high_s8(yv));
            let q = vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi));
            // SAFETY: `out[4h..4h+4]` is 4 writable i32s.
            unsafe { vst1q_s32(out[4 * h..].as_mut_ptr(), q) };
        }
        out
    }

    /// Callable only where NEON is available; `w.len() >= a.len() · 34` (asserted).
    #[target_feature(enable = "neon")]
    pub(super) fn dot_q8_0(w: &[u8], a: &[Q8Block]) -> f32 {
        assert!(w.len() >= a.len() * 34);
        let mut acc = [0.0f32; 8];
        for (blk, y) in w.as_chunks::<34>().0.iter().zip(a) {
            let d = f16_le(blk) * y.d;
            let l = lanes(&blk[2..], &y.qs);
            for (s, &v) in acc.iter_mut().zip(&l) {
                *s = d.mul_add(v as f32, *s);
            }
        }
        crate::ggml::hsum_float_8(&acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::act::quantize_q8_0_x86;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    fn act(seed: &mut u64, k: usize) -> Vec<Q8Block> {
        let x: Vec<f32> = (0..k)
            .map(|i| {
                let v = (lcg(seed) % 20001) as f32 / 10000.0 - 1.0;
                if i % 61 == 0 { v * 30.0 } else { v }
            })
            .collect();
        quantize_q8_0_x86(&x)
    }

    /// Every SIMD routine (the unsafe code) equals the scalar oracle bit for bit.
    #[test]
    fn simd_dots_equal_the_scalar_oracle() {
        let mut s = 11u64;
        for isa in Isa::available() {
            for &(group, k) in &[(64usize, 5120usize), (128, 17408), (128, 128), (256, 1024)] {
                let bb = 2 + group / 4;
                let mut w: Vec<u8> = (0..k / group * bb).map(|_| lcg(&mut s) as u8).collect();
                for blk in w.chunks_exact_mut(bb) {
                    let d = half::f16::from_f32((lcg(&mut s) % 100) as f32 / 1000.0 - 0.05);
                    blk[..2].copy_from_slice(&d.to_le_bytes());
                }
                let a = act(&mut s, k);
                let want = crate::ggml::dot_affine2(group, &w, &a, crate::ggml::GGML_CPU_ORACLE);
                assert_eq!(
                    isa.dot_affine2(group, &w, &a).to_bits(),
                    want.to_bits(),
                    "{isa:?} group {group}"
                );
            }
            for &k in &[32usize, 5120, 2080] {
                let mut w: Vec<u8> = (0..k / 32 * 34).map(|_| lcg(&mut s) as u8).collect();
                for blk in w.as_chunks_mut::<34>().0 {
                    let d = half::f16::from_f32((lcg(&mut s) % 100) as f32 / 1000.0);
                    blk[..2].copy_from_slice(&d.to_le_bytes());
                }
                let a = act(&mut s, k);
                let want = crate::ggml::dot_q8_0(&w, &a);
                assert_eq!(isa.dot_q8_0(&w, &a).to_bits(), want.to_bits(), "{isa:?}");
            }
        }
    }

    #[test]
    fn detection_is_stable() {
        assert_eq!(Isa::detect(), Isa::detect());
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            assert_eq!(Isa::detect(), Isa::Avx2Fma);
        }
    }
}
