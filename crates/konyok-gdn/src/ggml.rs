// SPDX-License-Identifier: Apache-2.0

//! ggml CPU numerics the GDN oracle uses, reproduced operation by operation.
//!
//! The pinned oracle build (ARCHITECTURE.md §5.2) is x86-64 with AVX2 + FMA, gcc in `gnu++17` mode
//! (default `-ffp-contract=fast`). What that means for the ops the GDN step uses:
//!
//! * `ggml_vec_dot_f32` (`vec.cpp`, `GGML_SIMD` AVX branch): `GGML_F32_STEP = 32`, `GGML_F32_EPR = 8`,
//!   four 8-lane accumulators `sum[j] = fma(x, y, sum[j])` over blocks of 32, then
//!   `GGML_F32x8_REDUCE`: `sum0 += sum2; sum1 += sum3; sum0 += sum1`, low+high 128-bit halves,
//!   two `_mm_hadd_ps`; leftovers (`n % 32`, none for bonsai's `d_state = 128`) as gcc 13
//!   vectorises that loop: the products added one by one unfused, the last `rem % 4` as scalar FMAs
//!   (the same function as `konyok_quant::ggml::dot_f32`, which the vec_dot oracle pins);
//! * `ggml_vec_mad_f32`: `y = fma(x, v, y)` per element (SIMD body and contracted leftovers);
//! * `ggml_vec_scale_f32`: `y *= v` (exact per element);
//! * `expf` / `logf` from the C library (glibc): Rust's `f32::exp` / `f32::ln` call the same
//!   functions on linux-gnu targets.
//!
//! Other oracle builds (AVX-512: 16 lanes, ARM NEON/SVE, no-SIMD scalar with an f64 sum) order the
//! dot differently; [`DotOrder`] names the one we emulate so a second oracle can be added.

/// Which `ggml_vec_dot_f32` summation order to emulate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DotOrder {
    /// x86 AVX2 + FMA: 4 accumulators × 8 lanes, see the module docs.
    Avx2Fma,
}

/// `ggml_vec_dot_f32` in the AVX2+FMA order.
#[inline]
pub fn vec_dot_f32(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    let np = n & !31;
    let mut acc = [[0.0f32; 8]; 4];
    let mut i = 0;
    while i < np {
        for (j, a) in acc.iter_mut().enumerate() {
            let base = i + 8 * j;
            for (l, s) in a.iter_mut().enumerate() {
                *s = x[base + l].mul_add(y[base + l], *s);
            }
        }
        i += 32;
    }
    let mut v = [0.0f32; 8];
    for l in 0..8 {
        let x0 = acc[0][l] + acc[2][l];
        let x1 = acc[1][l] + acc[3][l];
        v[l] = x0 + x1;
    }
    let t0 = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]];
    let mut sum = (t0[0] + t0[1]) + (t0[2] + t0[3]);
    let fused_from = n - (n - np) % 4;
    for k in np..n {
        sum = if k >= fused_from {
            x[k].mul_add(y[k], sum)
        } else {
            sum + x[k] * y[k]
        };
    }
    sum
}

/// `ggml_vec_mad_f32`: `y += x * v` with one rounding (FMA).
#[inline]
pub fn vec_mad_f32(y: &mut [f32], x: &[f32], v: f32) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = xi.mul_add(v, *yi);
    }
}

/// `ggml_vec_scale_f32`: `y *= v`.
#[inline]
pub fn vec_scale_f32(y: &mut [f32], v: f32) {
    for yi in y.iter_mut() {
        *yi *= v;
    }
}

pub use konyok_ops::libm::{expf, logf};

/// The fork's raw-gate beta: `1.0f / (1.0f + expf(-beta))`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + expf(-x))
}

/// The fork's raw-gate softplus: `(x > 20.0f) ? x : logf(1.0f + expf(x))`.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { logf(1.0 + expf(x)) }
}

/// The fork's raw-gate log-decay: `a * softplus(alpha + dt_bias)`.
#[inline]
pub fn raw_log_decay(alpha: f32, dt_bias: f32, a: f32) -> f32 {
    a * softplus(alpha + dt_bias)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn dot_matches_plain_sum_for_exact_values() {
        let x: Vec<f32> = (0..133).map(|i| (i % 7) as f32 - 3.0).collect();
        let y: Vec<f32> = (0..133).map(|i| (i % 5) as f32 - 2.0).collect();
        let plain: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert_eq!(vec_dot_f32(&x, &y), plain);
        assert_eq!(vec_dot_f32(&x[..5], &y[..5]), {
            let s: f32 = x[..5].iter().zip(&y[..5]).map(|(a, b)| a * b).sum();
            s
        });
    }

    #[test]
    fn dot_order_is_the_lane_order() {
        let mut x = vec![0.0f32; 32];
        let y = vec![1.0f32; 32];
        x[0] = 1e8;
        x[16] = 1.0;
        x[8] = -1e8;
        assert_eq!(vec_dot_f32(&x, &y), 0.0);
        let mut x2 = x.clone();
        x2.swap(16, 1);
        assert_eq!(vec_dot_f32(&x2, &y), 1.0);
    }

    /// The 32-lane plane form of the dot (`cube_kernels::imp::lane_sum_ggml`, used by the CUDA
    /// step kernel): lane `l` accumulates `fma(x[32 c + l], y[32 c + l], acc)` over `c`, then the
    /// xor butterfly 16, 8, 4, 1, 2 with `cur[l] + cur[l ^ mask]`.
    fn plane_dot(x: &[f32], y: &[f32], masks: [usize; 5]) -> [f32; 32] {
        let mut cur = [0.0f32; 32];
        for (l, acc) in cur.iter_mut().enumerate() {
            for c in 0..x.len() / 32 {
                *acc = x[32 * c + l].mul_add(y[32 * c + l], *acc);
            }
        }
        for m in masks {
            let prev = cur;
            for (l, v) in cur.iter_mut().enumerate() {
                *v = prev[l] + prev[l ^ m];
            }
        }
        cur
    }

    #[test]
    fn lane_sum_matches_dot_ggml() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            u * 2f32.powi(((seed >> 20) % 24) as i32 - 12)
        };
        let mut plain_differs = 0;
        for d in [32usize, 64, 128, 256] {
            for _ in 0..2000 {
                let x: Vec<f32> = (0..d).map(|_| rnd()).collect();
                let y: Vec<f32> = (0..d).map(|_| rnd()).collect();
                let want = vec_dot_f32(&x, &y);
                for got in plane_dot(&x, &y, [16, 8, 4, 1, 2]) {
                    assert_eq!(got.to_bits(), want.to_bits(), "d = {d}");
                }
                if plane_dot(&x, &y, [16, 8, 4, 2, 1])[0].to_bits() != want.to_bits() {
                    plain_differs += 1;
                }
            }
        }
        assert!(
            plain_differs > 0,
            "the test inputs do not distinguish orders"
        );
    }

    #[test]
    fn gates() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert_eq!(softplus(25.0), 25.0);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-7);
        assert!(raw_log_decay(0.3, -0.1, -2.0) < 0.0);
    }
}
