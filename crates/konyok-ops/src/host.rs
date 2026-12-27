// SPDX-License-Identifier: Apache-2.0

//! Host (CPU) fast paths on plain `&[f32]` buffers: a bounds-checked f32 GEMM over the `gemm` crate
//! (the GEMM burn-flex itself multiplies with) and row-parallel fused element-wise ops.
//!
//! [`crate::tensor`] routes to these on the plain Flex device ([`konyok_backend::is_flex`]); every other
//! device — CubeCL runtimes and the autodiff wrapper — keeps the burn composition. The fused
//! element-wise ops equal their [`crate::reference`] twins (bit for bit; LayerNorm to 1e-6; tests
//! below); [`sgemm`] sums in the GEMM's blocked order (f32 rounding noise against an f64 sum).

use crate::reference;
use crate::tensor::Glu;
use konyok_core::{Error, Result};
use rayon::prelude::*;

/// A strided read-only f32 matrix view: element `(r, c)` at `data[r·rs + c·cs]`.
#[derive(Debug, Clone, Copy)]
pub struct MatRef<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub cols: usize,
    pub rs: usize,
    pub cs: usize,
}

impl<'a> MatRef<'a> {
    /// Row-major `[rows, cols]` (contiguous rows).
    pub fn row_major(data: &'a [f32], rows: usize, cols: usize) -> MatRef<'a> {
        MatRef {
            data,
            rows,
            cols,
            rs: cols,
            cs: 1,
        }
    }

    /// The transpose (no copy).
    pub fn t(self) -> MatRef<'a> {
        MatRef {
            data: self.data,
            rows: self.cols,
            cols: self.rows,
            rs: self.cs,
            cs: self.rs,
        }
    }

    /// Largest index read + 1 (0 for an empty matrix).
    fn extent(&self) -> Option<usize> {
        if self.rows == 0 || self.cols == 0 {
            return Some(0);
        }
        (self.rows - 1)
            .checked_mul(self.rs)?
            .checked_add((self.cols - 1).checked_mul(self.cs)?)?
            .checked_add(1)
    }
}

fn as_isize(v: usize) -> Result<isize> {
    isize::try_from(v).map_err(|_| Error::InvalidInput(format!("sgemm: stride {v} overflows")))
}

/// `c = beta · (a · b)` (`accumulate = false`) or `c += beta · (a · b)`, `c` row-major
/// `[a.rows, b.cols]` with row stride `c_rs`. Single-threaded: callers parallelise over
/// independent blocks. Every view is bounds-checked before the GEMM runs.
pub fn sgemm(
    a: MatRef<'_>,
    b: MatRef<'_>,
    c: &mut [f32],
    c_rs: usize,
    beta: f32,
    accumulate: bool,
) -> Result<()> {
    sgemm_with(a, b, c, c_rs, beta, accumulate, gemm::Parallelism::None)
}

fn sgemm_with(
    a: MatRef<'_>,
    b: MatRef<'_>,
    c: &mut [f32],
    c_rs: usize,
    beta: f32,
    accumulate: bool,
    parallelism: gemm::Parallelism,
) -> Result<()> {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    if b.rows != k || c_rs < n {
        return Err(Error::InvalidInput(format!(
            "sgemm: [{m}, {k}] x [{}, {n}] into rows of stride {c_rs}",
            b.rows
        )));
    }
    let c_need = if m == 0 || n == 0 {
        Some(0)
    } else {
        (m - 1).checked_mul(c_rs).and_then(|v| v.checked_add(n))
    };
    let fits = |need: Option<usize>, len: usize| need.is_some_and(|x| x <= len);
    if !fits(a.extent(), a.data.len()) || !fits(b.extent(), b.data.len()) || !fits(c_need, c.len())
    {
        return Err(Error::InvalidInput(format!(
            "sgemm: views exceed their buffers (a {} / b {} / c {})",
            a.data.len(),
            b.data.len(),
            c.len()
        )));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        if !accumulate {
            for r in 0..m {
                c[r * c_rs..r * c_rs + n].fill(0.0);
            }
        }
        return Ok(());
    }
    let (a_rs, a_cs) = (as_isize(a.rs)?, as_isize(a.cs)?);
    let (b_rs, b_cs) = (as_isize(b.rs)?, as_isize(b.cs)?);
    let c_rs = as_isize(c_rs)?;
    // SAFETY: every index the GEMM touches is inside its buffer: `a` reads (r·rs + c·cs) for
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            c.as_mut_ptr(),
            1,
            c_rs,
            accumulate,
            a.data.as_ptr(),
            a_cs,
            a_rs,
            b.data.as_ptr(),
            b_cs,
            b_rs,
            1.0,
            beta,
            false,
            false,
            false,
            parallelism,
        );
    }
    Ok(())
}

/// Rows per task of [`matmul`] at least (below `threads x MIN_ROWS` rows the GEMM's own threading
/// splits the columns instead).
const MIN_ROWS: usize = 32;

/// `x · w` for row-major `x` `[m, k]` and `w` `[k, n]`, returned row-major `[m, n]`, on every rayon
/// thread. AVX2 + FMA CPUs: [`crate::host_gemm`]. Elsewhere the `gemm` crate over blocks of `x`'s rows, one single-threaded GEMM each (each task packs `w` itself — cheap
/// next to `rows x k x n` — and no task waits on another's packing, which the GEMM's internal split
/// does: ~1.3x faster for prefill-sized `m` on 4 shared cores). Few rows: one GEMM with its own
/// column-parallel threading.
pub fn matmul(x: &[f32], m: usize, k: usize, w: &[f32], n: usize) -> Result<Vec<f32>> {
    if x.len() != m * k || w.len() != k * n {
        return Err(Error::InvalidInput(format!(
            "matmul: x has {} values for [{m}, {k}], w {} for [{k}, {n}]",
            x.len(),
            w.len()
        )));
    }
    let mut out = vec![0.0f32; m * n];
    if m == 0 || n == 0 {
        return Ok(out);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::host_gemm::available() {
        crate::host_gemm::matmul_into(x, m, k, w, n, &mut out)?;
        return Ok(out);
    }
    let wm = MatRef::row_major(w, k, n);
    let threads = rayon::current_num_threads().max(1);
    if threads == 1 || m < threads * MIN_ROWS {
        let par = if threads == 1 {
            gemm::Parallelism::None
        } else {
            gemm::Parallelism::Rayon(threads)
        };
        sgemm_with(MatRef::row_major(x, m, k), wm, &mut out, n, 1.0, false, par)?;
        return Ok(out);
    }
    let rows = m.div_ceil(threads * 2).max(MIN_ROWS);
    out.par_chunks_mut(rows * n)
        .enumerate()
        .try_for_each(|(i, c)| {
            let (r0, mr) = (i * rows, c.len() / n);
            sgemm(
                MatRef::row_major(&x[r0 * k..(r0 + mr) * k], mr, k),
                wm,
                c,
                n,
                1.0,
                false,
            )
        })?;
    Ok(out)
}

/// `exp(x)` for f32 in the Cephes `expf` form — `x = n·ln2 + r` (n rounded to nearest, Cody–Waite
/// split of ln2),
/// a degree-7 polynomial for `e^r`, `2^n` by exponent bits — written lane-parallel so it vectorises:
/// within 2 ulp of the correctly rounded value on `[-87, 88]` (test below), `0` below, `inf` above.
#[inline(always)]
fn exp_lane(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const C1: f32 = 0.693_359_4;
    const C2: f32 = -2.121_944_4e-4;
    const MAGIC: f32 = 12_582_912.0;
    let xc = x.clamp(-87.0, 88.0);
    let t = xc * LOG2E + MAGIC;
    let fx = t - MAGIC;
    let n = (t.to_bits() as i32).wrapping_sub(MAGIC.to_bits() as i32);
    let r = xc - fx * C1 - fx * C2;
    let r2 = r * r;
    let mut y = 1.987_569_1e-4_f32;
    y = y * r + 1.398_199_9e-3;
    y = y * r + 8.333_452e-3;
    y = y * r + 4.166_579_6e-2;
    y = y * r + 1.666_666_5e-1;
    y = y * r + 0.5;
    y = y * r2 + r + 1.0;
    let pow2 = f32::from_bits((n.wrapping_add(127) as u32) << 23);
    let v = y * pow2;
    let v = if x < -87.0 { 0.0 } else { v };
    if x > 88.0 { f32::INFINITY } else { v }
}

#[inline(always)]
fn exp_sub_sum_impl(x: &mut [f32], max: f32) -> f64 {
    const L: usize = 8;
    let mut acc = [0.0f64; L];
    for v in x.iter_mut() {
        *v = exp_lane(*v - max);
    }
    let (chunks, rest) = x.as_chunks::<L>();
    for c in chunks {
        for (&v, a) in c.iter().zip(acc.iter_mut()) {
            *a += f64::from(v);
        }
    }
    let tail: f64 = rest.iter().map(|&v| f64::from(v)).sum();
    acc.iter().sum::<f64>() + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn exp_sub_sum_avx2(x: &mut [f32], max: f32) -> f64 {
    exp_sub_sum_impl(x, max)
}

/// `x[i] = exp(x[i] − max)` in place (see [`exp_lane`]); returns `Σ x[i]` summed in f64 over 8
/// interleaved lanes. AVX2 code where the CPU has it (the same operations, no FMA contraction:
/// bit-equal to the portable path).
pub fn exp_sub_sum(x: &mut [f32], max: f32) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the CPU supports avx2 and fma (checked on the line above), the only
            return unsafe { exp_sub_sum_avx2(x, max) };
        }
    }
    exp_sub_sum_impl(x, max)
}

/// Elements per rayon task of the element-wise ops (~64 KiB of f32).
const CHUNK: usize = 16 * 1024;

/// Exact-erf GELU `0.5·x·(1 + erf(x/√2))`, lane-parallel (vectorises): with `z = |x|/√2`,
/// `erfc(z) = t·exp(−z² + P(t))`, `t = 1/(1 + z/2)` (Numerical Recipes' Chebyshev fit, relative
/// error < 1.2e-7 for every `z`), then `1 + erf(x/√2)` = `erfc(z)` for `x < 0` (no cancellation in
/// the negative tail) and `2 − erfc(z)` otherwise. Within 2e-6 relative + 1e-7 absolute of the
/// libm form [`reference::gelu_erf_one`] (test below).
#[inline(always)]
fn gelu_erf_lane(x: f32) -> f32 {
    let z = x.abs() * reference::SQRT_2_INV;
    let t = 1.0 / (1.0 + 0.5 * z);
    let mut p = 0.170_872_77_f32;
    p = p * t - 0.822_152_23;
    p = p * t + 1.488_515_9;
    p = p * t - 1.135_204;
    p = p * t + 0.278_868_07;
    p = p * t - 0.186_288_06;
    p = p * t + 0.096_784_18;
    p = p * t + 0.374_091_96;
    p = p * t + 1.000_023_7;
    p = p * t - 1.265_512_2;
    let erfc = t * exp_lane(p - z * z);
    let one_plus_erf = if x < 0.0 { erfc } else { 2.0 - erfc };
    0.5 * x * one_plus_erf
}

#[inline(always)]
fn glu_chunk(kind: Glu, a: &mut [f32], b: &[f32]) {
    match kind {
        Glu::Silu => a
            .iter_mut()
            .zip(b)
            .for_each(|(x, &y)| *x = reference::silu_one(*x) * y),
        Glu::GeluErf => a
            .iter_mut()
            .zip(b)
            .for_each(|(x, &y)| *x = gelu_erf_lane(*x) * y),
        Glu::GeluTanh => a
            .iter_mut()
            .zip(b)
            .for_each(|(x, &y)| *x = reference::gelu_tanh_one(*x) * y),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn glu_chunk_avx2(kind: Glu, a: &mut [f32], b: &[f32]) {
    glu_chunk(kind, a, b)
}

/// `a[i] = act(a[i]) · b[i]` in place, parallel over chunks (AVX2 code where the CPU has it; the
/// same operations, so the same values). SiLU and tanh-GELU are the [`reference`] scalar formulas
/// (bit-equal); exact GELU is [`gelu_erf_lane`] (2e-6 relative of the libm form).
pub fn glu_in_place(kind: Glu, a: &mut [f32], b: &[f32]) -> Result<()> {
    if a.len() != b.len() {
        return Err(Error::InvalidInput(format!(
            "glu: {} vs {} elements",
            a.len(),
            b.len()
        )));
    }
    #[cfg(target_arch = "x86_64")]
    let avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    a.par_chunks_mut(CHUNK)
        .zip(b.par_chunks(CHUNK))
        .for_each(|(a, b)| {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2 and fma were detected above, the only requirement of the call.
                unsafe { glu_chunk_avx2(kind, a, b) };
                return;
            }
            glu_chunk(kind, a, b);
        });
    Ok(())
}

/// Sum of `f(v)` over `row` in f64, eight interleaved lanes (vectorises; deterministic).
#[inline(always)]
fn lane_sum(row: &[f32], f: impl Fn(f32) -> f64) -> f64 {
    let mut acc = [0.0f64; 8];
    let (chunks, rest) = row.as_chunks::<8>();
    for c in chunks {
        for (&v, a) in c.iter().zip(acc.iter_mut()) {
            *a += f(v);
        }
    }
    acc.iter().sum::<f64>() + rest.iter().map(|&v| f(v)).sum::<f64>()
}

/// torch LayerNorm over rows of `n`, `x` → `out`, parallel over rows: the [`reference::layer_norm`]
/// arithmetic — f64 moments (summed over eight lanes instead of one: equal to the reference's
/// statistics after their rounding to f32 but for ~1-ulp ties), `(x − mean) · rstd · w (+ b)`.
pub fn layer_norm_rows(
    x: &[f32],
    out: &mut [f32],
    n: usize,
    w: &[f32],
    b: Option<&[f32]>,
    eps: f32,
) -> Result<()> {
    if n == 0
        || !x.len().is_multiple_of(n)
        || out.len() != x.len()
        || w.len() != n
        || b.is_some_and(|b| b.len() != n)
    {
        return Err(Error::InvalidInput(format!(
            "layer_norm: {} values in rows of {n} into {}, weight {}",
            x.len(),
            out.len(),
            w.len()
        )));
    }
    let rows_per_task = (CHUNK / n).max(1);
    out.par_chunks_mut(rows_per_task * n)
        .zip(x.par_chunks(rows_per_task * n))
        .for_each(|(oblk, xblk)| {
            for (orow, row) in oblk.chunks_exact_mut(n).zip(xblk.chunks_exact(n)) {
                let mean = lane_sum(row, f64::from) / n as f64;
                let var = lane_sum(row, |v| {
                    let c = f64::from(v) - mean;
                    c * c
                }) / n as f64;
                let (mean, rstd) = (mean as f32, (1.0 / (var + f64::from(eps)).sqrt()) as f32);
                match b {
                    Some(b) => {
                        for (((o, &v), &wi), &bi) in orow.iter_mut().zip(row).zip(w).zip(b) {
                            *o = (v - mean) * rstd * wi + bi;
                        }
                    }
                    None => {
                        for ((o, &v), &wi) in orow.iter_mut().zip(row).zip(w) {
                            *o = (v - mean) * rstd * wi;
                        }
                    }
                }
            }
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 22) as f32 - 2.0
            })
            .collect()
    }

    #[test]
    fn sgemm_matches_naive_with_strides_and_accumulate() {
        let (m, k, n) = (37, 19, 53);
        let a = data(m * k, 1);
        let bt = data(n * k, 2);
        let b = MatRef::row_major(&bt, n, k).t();
        let c_rs = n + 3;
        let mut c = vec![1.5f32; m * c_rs];
        sgemm(MatRef::row_major(&a, m, k), b, &mut c, c_rs, 0.5, true).unwrap();
        for r in 0..m {
            for j in 0..n {
                let want: f64 = (0..k)
                    .map(|t| f64::from(a[r * k + t]) * f64::from(bt[j * k + t]))
                    .sum::<f64>()
                    * 0.5
                    + 1.5;
                let got = c[r * c_rs + j];
                assert!(
                    (f64::from(got) - want).abs() < 1e-4,
                    "{r},{j}: {got} vs {want}"
                );
            }
            assert!(c[r * c_rs + n..r * c_rs + c_rs].iter().all(|&v| v == 1.5));
        }
    }

    #[test]
    fn parallel_matmul_matches_naive_for_every_split() {
        for (m, k, n) in [
            (1, 5, 7),
            (40, 17, 9),
            (300, 33, 65),
            (1000, 8, 3),
            (77, 300, 40),
            (150, 520, 33),
            (13, 1, 17),
        ] {
            let x = data(m * k, 11);
            let w = data(k * n, 12);
            let got = matmul(&x, m, k, &w, n).unwrap();
            for r in 0..m {
                for j in 0..n {
                    let want: f64 = (0..k)
                        .map(|t| f64::from(x[r * k + t]) * f64::from(w[t * n + j]))
                        .sum();
                    let g = f64::from(got[r * n + j]);
                    assert!(
                        (g - want).abs() < 1e-4 * want.abs().max(1.0),
                        "{m}x{k}x{n} {r},{j}"
                    );
                }
            }
        }
        assert!(matmul(&[0.0; 5], 2, 3, &[0.0; 6], 2).is_err());
    }

    #[test]
    fn sgemm_rejects_views_outside_their_buffers() {
        let a = data(6, 1);
        let b = data(6, 2);
        let mut c = vec![0.0; 3];
        let am = MatRef::row_major(&a, 2, 3);
        let bm = MatRef::row_major(&b, 3, 2);
        assert!(sgemm(am, bm, &mut c, 2, 1.0, false).is_err());
        let mut c = vec![0.0; 4];
        assert!(sgemm(am, bm, &mut c, 2, 1.0, false).is_ok());
        let bad = MatRef { rows: 3, ..am };
        assert!(sgemm(bad, bm, &mut c, 2, 1.0, false).is_err());
        assert!(sgemm(am, MatRef::row_major(&b, 2, 3), &mut c, 3, 1.0, false).is_err());
    }

    #[test]
    fn vector_exp_is_within_two_ulp_and_sums() {
        let mut xs: Vec<f32> = (0..200_001)
            .map(|i| -87.0 + i as f32 * (175.0 / 200_000.0))
            .collect();
        xs.extend([0.0, -0.0, 1e-30, -1e-30, -100.0, 100.0, f32::NEG_INFINITY]);
        let mut y = xs.clone();
        let sum = exp_sub_sum(&mut y, 0.0);
        let mut want_sum = 0.0f64;
        for (&x, &g) in xs.iter().zip(&y) {
            let w = f64::from(x).exp();
            want_sum += f64::from(g);
            if x < -87.0 {
                assert_eq!(g, 0.0);
            } else if x > 88.0 {
                assert_eq!(g, f32::INFINITY);
            } else {
                let w32 = w as f32;
                let ulp =
                    (f64::from(w32.next_up()) - f64::from(w32)).max(f64::from(f32::MIN_POSITIVE));
                assert!(
                    (f64::from(g) - w).abs() <= 2.0 * ulp,
                    "exp({x}) = {g}, want {w}"
                );
            }
        }
        assert!(sum.is_infinite() && want_sum.is_infinite());
        let mut p = xs.clone();
        exp_sub_sum_impl(&mut p, 0.0);
        assert_eq!(
            p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let mut z = vec![1.0f32, 2.0, 3.0];
        let s = exp_sub_sum(&mut z, 3.0);
        assert!((s - (1.0 + (-1f64).exp() + (-2f64).exp())).abs() < 1e-6);
    }

    /// The vector GELU against the libm form over |x| <= 12, both tails: within 2e-6 relative +
    /// 1e-7 absolute. (The libm form `0.5·x·(1 + erf)` itself loses the negative tail to
    /// cancellation — it returns 0 below x ≈ −5.9, where the true value is ~1e-9 — and around
    /// `erf ≈ −0.98` one ulp of `erf` is ~3e-6 of `1 + erf`: torch's f32 GELU has the same error.)
    #[test]
    fn vector_gelu_matches_libm() {
        let mut worst = 0.0f64;
        for i in 0..=480_000 {
            let x = -12.0 + i as f32 * (24.0 / 480_000.0);
            let g = f64::from(gelu_erf_lane(x));
            let w = f64::from(reference::gelu_erf_one(x));
            assert!(
                (g - w).abs() <= 2e-6 * w.abs() + 1e-7,
                "gelu({x}) = {g}, want {w}"
            );
            if x >= -1.5 && w.abs() > 1e-3 {
                worst = worst.max((g - w).abs() / w.abs());
            }
        }
        assert_eq!(gelu_erf_lane(0.0), 0.0);
        assert_eq!(gelu_erf_lane(30.0), 30.0);
        assert_eq!(gelu_erf_lane(-30.0), -0.0);
        assert!(worst < 2e-6, "{worst}");
    }

    #[test]
    fn glu_and_layer_norm_match_the_references() {
        let n = 96;
        let rows = 300;
        let a0 = data(rows * n, 3);
        let b = data(rows * n, 4);
        for kind in [Glu::Silu, Glu::GeluErf, Glu::GeluTanh] {
            let mut a = a0.clone();
            glu_in_place(kind, &mut a, &b).unwrap();
            let mut want = vec![0.0; a0.len()];
            match kind {
                Glu::Silu => reference::swiglu(&a0, &b, &mut want),
                Glu::GeluErf => reference::geglu_erf(&a0, &b, &mut want),
                Glu::GeluTanh => reference::geglu_tanh(&a0, &b, &mut want),
            }
            .unwrap();
            if kind == Glu::GeluErf {
                for (g, w) in a.iter().zip(&want) {
                    assert!((g - w).abs() <= 2e-6 * w.abs() + 1e-7, "{g} vs {w}");
                }
            } else {
                assert_eq!(a, want, "{kind:?}");
            }
        }
        let w = data(n, 5);
        let bias = data(n, 6);
        for bias in [None, Some(bias.as_slice())] {
            let mut x = vec![0.0; a0.len()];
            layer_norm_rows(&a0, &mut x, n, &w, bias, 1e-5).unwrap();
            let mut want = vec![0.0; a0.len()];
            reference::layer_norm(&a0, &w, bias, 1e-5, &mut want).unwrap();
            for (g, w) in x.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{g} vs {w}");
            }
        }
        assert!(glu_in_place(Glu::Silu, &mut [0.0; 3], &[0.0; 2]).is_err());
        assert!(layer_norm_rows(&[0.0; 5], &mut [0.0; 5], 2, &[1.0; 2], None, 1e-5).is_err());
        assert!(layer_norm_rows(&[0.0; 4], &mut [0.0; 3], 2, &[1.0; 2], None, 1e-5).is_err());
    }
}
