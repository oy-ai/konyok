// SPDX-License-Identifier: Apache-2.0

//! Bit-level emulation of ggml's x86-64 AVX2 CPU kernels (the `GgmlCpu` numerics profile,
//! ARCHITECTURE.md §5.2), for the ops whose rounding differs from a plain scalar loop:
//!
//! * [`v_expf`]: `ggml_v_expf` (`vec.h`, the `__AVX2__ && __FMA__` variant, ARM's optimized-routines
//!   `expf`; max error 1.45 ulp) used 8 lanes at a time by `ggml_vec_silu_f32`,
//!   `ggml_vec_swiglu_f32` and `ggml_vec_soft_max_f32`; the `n % 8` tail of a row uses libm `expf`.
//! * [`silu_rows`], [`swiglu_rows`]: that 8-lane body + scalar tail, per row.
//! * [`soft_max_rows`]: `ggml_compute_forward_soft_max_f32` (no mask/ALiBi/sinks): the row is
//!   scaled, `ggml_vec_soft_max_f32` sums each 8-lane group in the AVX2 horizontal-add order into an
//!   f64, and the row is scaled by `(float)(1.0/sum)`.
//! * [`gelu_rows`]: `ggml_vec_gelu_f32` under `GGML_GELU_FP16` (the default): f16 table lookup.
//! * [`vec_dot_f16`], [`vec_mad_f16`], [`vec_scale_f16`]: the F16C/FMA paths used by CPU flash
//!   attention with F16 K/V (`konyok-attn`'s `ggml_cpu` kernel).
//! * [`fp16`]: `GGML_CPU_FP32_TO_FP16` = F16C `_cvtss_sh(x, 0)` (round to nearest even), as `half`.
//!
//! Every lane computation is per element, so emulating a vector op is an element-wise loop with the
//! same fused multiply-adds (`f32::mul_add` is exactly-rounded FMA on every platform). What cannot
//! be reproduced bit-for-bit is the compiler's floating-point contraction of ggml's *scalar* C
//! expressions (gcc's default `-ffp-contract=fast` may fuse `a*b + c`); those ops are compared with
//! the 1e-6 golden tolerance (`golden/ops/ggml_*`), not bit-exactly.

use crate::reference::{check_len, check_rows, gelu_tanh_one, silu_one};
use half::f16;
use konyok_core::Result;

/// Lanes of an AVX2 f32 vector (`GGML_F32_EPR`).
pub const LANES: usize = 8;
/// `GGML_F16_STEP` / `GGML_F32_STEP` on AVX2: 4 accumulators of 8 lanes.
pub const STEP: usize = 32;

const R: f32 = f32::from_bits(0x4b40_0000);
const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b);
const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
const C5: f32 = f32::from_bits(0x3c07_2010);
const C4: f32 = f32::from_bits(0x3d2b_9f17);
const C3: f32 = f32::from_bits(0x3e2a_af33);
const C2: f32 = f32::from_bits(0x3eff_fedb);
const C1: f32 = f32::from_bits(0x3f7f_fff6);

/// One lane of ggml's AVX2 `ggml_v_expf` (vec.h). `_mm256_fmadd_ps(a,b,c) = a·b+c` and
/// `_mm256_fnmadd_ps(a,b,c) = −(a·b)+c`, both single-rounded. The vector code takes the slow
/// branch when *any* lane needs it, but the slow branch selects per lane with the same `c` test,
/// so per-lane evaluation is identical.
pub fn v_expf(x: f32) -> f32 {
    let z = x.mul_add(LOG2E, R);
    let n = z - R;
    let b = (-n).mul_add(LN2_LO, (-n).mul_add(LN2_HI, x));
    let e = z.to_bits().wrapping_shl(23);
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));
    let c = n.abs() > 126.0;
    let u = b * b;
    let j = C5
        .mul_add(b, C4)
        .mul_add(u, C3.mul_add(b, C2))
        .mul_add(u, C1 * b);
    if !c {
        return j.mul_add(k, k);
    }
    let g: u32 = if n <= 0.0 { 0x8200_0000 } else { 0 };
    let s1 = f32::from_bits(g.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(g));
    if n.abs() > 192.0 {
        s1 * s1
    } else {
        s2.mul_add(j, s2) * s1
    }
}

/// One lane of `ggml_v_silu`: `x / (1 + v_expf(0 − x))`.
pub fn v_silu(x: f32) -> f32 {
    x / (1.0 + v_expf(0.0 - x))
}

/// `ggml_vec_silu_f32` over rows of width `n`, in place: each row's first `n − n % 8` elements use
/// [`v_silu`], the tail `ggml_silu_f32` (libm `expf`).
pub fn silu_rows(x: &mut [f32], n: usize) -> Result<()> {
    check_rows("ggml silu", x.len(), n)?;
    let body = n - n % LANES;
    for row in x.chunks_exact_mut(n) {
        for (i, v) in row.iter_mut().enumerate() {
            *v = if i < body { v_silu(*v) } else { silu_one(*v) };
        }
    }
    Ok(())
}

/// `ggml_vec_swiglu_f32` over rows of width `n`: `out = silu(gate)·up`, 8-lane body + scalar tail.
pub fn swiglu_rows(gate: &[f32], up: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
    check_rows("ggml swiglu", gate.len(), n)?;
    check_len("ggml swiglu up", up.len(), gate.len())?;
    check_len("ggml swiglu out", out.len(), gate.len())?;
    let body = n - n % LANES;
    for ((g, u), o) in gate
        .chunks_exact(n)
        .zip(up.chunks_exact(n))
        .zip(out.chunks_exact_mut(n))
    {
        for i in 0..n {
            o[i] = if i < body {
                v_silu(g[i]) * u[i]
            } else {
                silu_one(g[i]) * u[i]
            };
        }
    }
    Ok(())
}

/// The AVX2 horizontal sum of 8 lanes in `ggml_vec_soft_max_f32`:
/// `(a0+a4) + (a2+a6)` and `(a1+a5) + (a3+a7)`, then those two.
pub fn hsum8(a: &[f32; 8]) -> f32 {
    let t = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
    let u0 = t[0] + t[2];
    let u1 = t[1] + t[3];
    u0 + u1
}

/// `ggml_vec_soft_max_f32(n, y, x, max)`: `y = exp(x − max)` (8-lane [`v_expf`] body, libm tail)
/// and returns the f64 sum, each 8-lane group summed in f32 by [`hsum8`] first.
pub fn vec_soft_max(y: &mut [f32], x: &[f32], max: f32) -> f64 {
    let n = x.len().min(y.len());
    let body = n - n % LANES;
    let mut sum = 0.0f64;
    let mut i = 0;
    while i < body {
        let mut lanes = [0.0f32; 8];
        for (l, lane) in lanes.iter_mut().enumerate() {
            *lane = v_expf(x[i + l] - max);
            y[i + l] = *lane;
        }
        sum += f64::from(hsum8(&lanes));
        i += LANES;
    }
    while i < n {
        let v = (x[i] - max).exp();
        sum += f64::from(v);
        y[i] = v;
        i += 1;
    }
    sum
}

/// `ggml_compute_forward_soft_max_f32` without mask, ALiBi or sinks, over rows of width `n`, in
/// place: `w = x·scale`, `max`, [`vec_soft_max`], `y ·= (float)(1.0/sum)`. A row of all `−inf`
/// becomes zeros (ggml would produce NaN; no caller relies on that).
pub fn soft_max_rows(x: &mut [f32], n: usize, scale: f32) -> Result<()> {
    check_rows("ggml soft_max", x.len(), n)?;
    let mut wp = vec![0.0f32; n];
    for row in x.chunks_exact_mut(n) {
        for (w, &v) in wp.iter_mut().zip(row.iter()) {
            *w = v * scale;
        }
        let max = wp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max == f32::NEG_INFINITY {
            row.fill(0.0);
            continue;
        }
        let sum = vec_soft_max(row, &wp, max);
        let inv = (1.0 / sum) as f32;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    Ok(())
}

/// `ggml_vec_gelu_f32` with `GGML_GELU_FP16` (ggml's default): `x ≤ −10 → 0`, `x ≥ 10 → x`, else
/// `f32(table[f16(x)])` where `table[i] = f16(ggml_gelu_f32(f32(i)))`. In place.
pub fn gelu_rows(x: &mut [f32]) {
    for v in x {
        *v = if *v <= -10.0 {
            0.0
        } else if *v >= 10.0 {
            *v
        } else {
            let h = fp16(*v).to_f32();
            fp16(gelu_tanh_one(h)).to_f32()
        };
    }
}

/// `GGML_CPU_FP32_TO_FP16` (F16C, round to nearest even).
pub fn fp16(x: f32) -> f16 {
    f16::from_f32(x)
}

/// `ggml_vec_dot_f16` on AVX2+F16C+FMA: four 8-lane f32 accumulators fed by FMA over blocks of 32,
/// reduced by `GGML_F32x8_REDUCE` (`acc0+acc2`, `acc1+acc3`, then `+`, then the 128-bit halves and
/// two `hadd`s) into an f64, then the `n % 32` tail as `(ggml_float)(x·y)`; returned as f32.
pub fn vec_dot_f16(x: &[f16], y: &[f16]) -> f32 {
    let n = x.len().min(y.len());
    let np = n - n % STEP;
    let mut acc = [[0.0f32; 8]; 4];
    let mut i = 0;
    while i < np {
        for (j, a) in acc.iter_mut().enumerate() {
            for (l, lane) in a.iter_mut().enumerate() {
                let k = i + j * LANES + l;
                *lane = x[k].to_f32().mul_add(y[k].to_f32(), *lane);
            }
        }
        i += STEP;
    }
    let mut sumf = f64::from(reduce_f32x8(acc));
    for k in np..n {
        sumf += f64::from(x[k].to_f32() * y[k].to_f32());
    }
    sumf as f32
}

/// `GGML_F32x8_REDUCE` for `GGML_F32_ARR = 4` accumulators.
pub fn reduce_f32x8(acc: [[f32; 8]; 4]) -> f32 {
    let [a0, a1, a2, a3] = acc;
    let a: [f32; 8] = std::array::from_fn(|l| (a0[l] + a2[l]) + (a1[l] + a3[l]));
    let t0 = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
    let t1 = [t0[0] + t0[1], t0[2] + t0[3]];
    t1[0] + t1[1]
}

/// `ggml_vec_mad_f16(n, y, x, v)` on AVX2: `y = f16(fma(x, v, y))` for the first `n − n % 32`
/// elements, then `y = f16(y + x·v)` (unfused) for the tail.
pub fn vec_mad_f16(y: &mut [f16], x: &[f16], v: f32) {
    let n = x.len().min(y.len());
    let np = n - n % STEP;
    for (i, (yi, xi)) in y.iter_mut().zip(x).enumerate().take(n) {
        let (xf, yf) = (xi.to_f32(), yi.to_f32());
        *yi = if i < np {
            fp16(xf.mul_add(v, yf))
        } else {
            fp16(yf + xf * v)
        };
    }
}

/// `ggml_vec_scale_f16(n, y, v)`: `y = f16(y·v)` (SIMD and tail round the same way).
pub fn vec_scale_f16(y: &mut [f16], v: f32) {
    for yi in y {
        *yi = fp16(yi.to_f32() * v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v_expf_is_close_to_expf_and_handles_extremes() {
        let mut worst = 0.0f64;
        let mut x = -87.0f32;
        while x < 88.0 {
            let got = f64::from(v_expf(x));
            let want = f64::from(x).exp();
            worst = worst.max(((got - want) / want).abs());
            x += 0.0137;
        }
        assert!(worst < 2.5e-7, "worst rel err {worst}");
        assert_eq!(v_expf(0.0), 1.0);
        assert_eq!(v_expf(f32::NEG_INFINITY), 0.0);
        assert_eq!(v_expf(-200.0), 0.0);
        assert!(v_expf(100.0).is_infinite());
        assert!(v_expf(f32::NAN).is_nan());
        let s = v_expf(-88.0);
        assert!(s > 0.0 && ((f64::from(s) - (-88.0f64).exp()) / (-88.0f64).exp()).abs() < 1e-5);
    }

    #[test]
    fn silu_rows_uses_simd_body_and_scalar_tail() {
        let mut x: Vec<f32> = (0..11).map(|i| i as f32 * 0.37 - 2.0).collect();
        let orig = x.clone();
        silu_rows(&mut x, 11).unwrap();
        for i in 0..8 {
            assert_eq!(x[i], v_silu(orig[i]));
        }
        for i in 8..11 {
            assert_eq!(x[i], silu_one(orig[i]));
        }
        assert!(silu_rows(&mut x, 4).is_err());
    }

    #[test]
    fn soft_max_rows_matches_reference_closely() {
        let mut a: Vec<f32> = (0..37)
            .map(|i| ((i * 7919) % 101) as f32 * 0.05 - 2.5)
            .collect();
        let mut b = a.clone();
        soft_max_rows(&mut a, 37, 1.0).unwrap();
        crate::reference::softmax_rows(&mut b, 37).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-6 * y.abs().max(1e-3), "{x} {y}");
        }
        assert!((a.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn f16_dot_and_mad() {
        let x: Vec<f16> = (0..70).map(|i| fp16(i as f32 * 0.01 - 0.3)).collect();
        let y: Vec<f16> = (0..70).map(|i| fp16(1.0 - i as f32 * 0.02)).collect();
        let exact: f64 = x
            .iter()
            .zip(&y)
            .map(|(a, b)| f64::from(a.to_f32()) * f64::from(b.to_f32()))
            .sum();
        assert!((f64::from(vec_dot_f16(&x, &y)) - exact).abs() < 1e-5);
        let mut acc = vec![fp16(0.0); 70];
        vec_mad_f16(&mut acc, &x, 2.0);
        for (a, b) in acc.iter().zip(&x) {
            assert_eq!(a.to_f32(), b.to_f32() * 2.0);
        }
        vec_scale_f16(&mut acc, 0.5);
        assert_eq!(acc[3].to_f32(), x[3].to_f32());
    }

    #[test]
    fn gelu_table_emulation() {
        let mut x = [-11.0f32, 12.0, 0.5, 0.0];
        gelu_rows(&mut x);
        assert_eq!(x[0], 0.0);
        assert_eq!(x[1], 12.0);
        assert!((x[2] - gelu_tanh_one(0.5)).abs() < 1e-3);
        assert_eq!(x[3], 0.0);
    }
}
