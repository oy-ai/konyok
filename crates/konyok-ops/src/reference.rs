// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust reference implementations on host `f32` slices.
//!
//! Rules: written for clarity with the *same operation order as the oracle* named in each doc
//! comment (ggml CPU for the ops bonsai uses, torch fp32 for Laya's); input-size errors are `Err`,
//! never panics. Every op here has a test against hand-computed values and a golden test against
//! its oracle (`golden/ops/`, conformance `kernels`), and every tensor/CubeCL implementation is
//! compared against these.
//!
//! Row-wise ops take rows of width `n` packed back to back (`x.len()` a multiple of `n`).
//! Where ggml uses its SIMD exponential (`ggml_v_expf`) the bit-exact emulation lives in
//! [`crate::ggml`]; the functions here use the scalar libm `expf` (ggml's scalar tails, torch).

use konyok_core::{Error, Result};

pub(crate) fn check_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        return Err(Error::InvalidInput(format!(
            "{what}: length {got}, expected {want}"
        )));
    }
    Ok(())
}

pub(crate) fn check_rows(what: &str, len: usize, n: usize) -> Result<()> {
    if n == 0 || !len.is_multiple_of(n) {
        return Err(Error::InvalidInput(format!(
            "{what}: input length {len} is not a multiple of the row width {n}"
        )));
    }
    Ok(())
}

/// RMSNorm over rows of width `w.len()`: `y = x · (1/sqrt(mean(x²) + eps)) · w`.
///
/// Oracle: ggml `ggml_compute_forward_rms_norm_f32` (+ the fused / following `ggml_mul` by the
/// weight): `sum += (ggml_float)(x·x)` — the square is rounded to f32 *before* the f64 accumulation
/// — `mean = (float)(sum/n)`, `scale = 1.0f/sqrtf(mean + eps)`, `y = x·scale·w` left to right.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    let n = w.len();
    check_rows("rms_norm", x.len(), n)?;
    check_len("rms_norm out", out.len(), x.len())?;
    for (row, orow) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let scale = rms_scale(row, eps);
        for ((o, &v), &g) in orow.iter_mut().zip(row).zip(w) {
            *o = v * scale * g;
        }
    }
    Ok(())
}

/// The ggml rms_norm row scale `1/sqrt(mean(x²) + eps)` (see [`rms_norm`]).
pub fn rms_scale(row: &[f32], eps: f32) -> f32 {
    let sum: f64 = row.iter().map(|&v| f64::from(v * v)).sum();
    let mean = (sum / row.len() as f64) as f32;
    1.0 / (mean + eps).sqrt()
}

/// LayerNorm over rows of width `w.len()` (biased variance, torch `nn.LayerNorm` semantics):
/// `y = (x − mean) / sqrt(var + eps) · w (+ b)`.
///
/// Oracle: torch fp32 CPU. torch's row moments are a vectorised Welford in f32; the reference uses
/// f64 moments rounded once, i.e. the exactly-rounded statistics torch approximates (golden test
/// `golden/ops/torch_layer_norm`: within 1e-6).
pub fn layer_norm(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    let n = w.len();
    check_rows("layer_norm", x.len(), n)?;
    if let Some(b) = b {
        check_len("layer_norm bias", b.len(), n)?;
    }
    check_len("layer_norm out", out.len(), x.len())?;
    for (row, orow) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let (mean, rstd) = layer_norm_stats(row, eps);
        for (i, (o, &v)) in orow.iter_mut().zip(row).enumerate() {
            let y = (v - mean) * rstd * w[i];
            *o = match b {
                Some(b) => y + b[i],
                None => y,
            };
        }
    }
    Ok(())
}

/// `(mean, 1/sqrt(var + eps))` of one row, f64 moments rounded once (see [`layer_norm`]).
pub fn layer_norm_stats(row: &[f32], eps: f32) -> (f32, f32) {
    let n = row.len().max(1) as f64;
    let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = row
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    (mean as f32, (1.0 / (var + f64::from(eps)).sqrt()) as f32)
}

/// `sqrt(2/pi)` as ggml spells it (`SQRT_2_OVER_PI`).
pub const SQRT_2_OVER_PI: f32 = 0.797_884_6;
/// `1/sqrt(2)` as ggml spells it (`SQRT_2_INV`).
pub const SQRT_2_INV: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// ggml `GELU_COEF_A`.
pub const GELU_COEF_A: f32 = 0.044_715;

/// GELU, exact (erf) form, in place: `0.5·x·(1 + erf(x/√2))` — torch `nn.GELU()` / HF
/// `GELUActivation` (ModernBERT, Laya's head) and ggml `ggml_vec_gelu_erf_f32` (same formula,
/// `erff`). `libm::erff` is bit-stable across platforms (golden test against torch: 1e-6).
pub fn gelu_erf(x: &mut [f32]) -> Result<()> {
    for v in x {
        *v = gelu_erf_one(*v);
    }
    Ok(())
}

/// One element of [`gelu_erf`].
pub fn gelu_erf_one(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * SQRT_2_INV))
}

/// GELU, tanh approximation, in place, in ggml's formula `ggml_gelu_f32`:
/// `0.5·x·(1 + tanh(√(2/π)·x·(1 + 0.044715·x²)))`. (ggml's CPU backend actually serves f32 GELU
/// from an f16 table — [`crate::ggml::gelu_rows`] emulates that.)
pub fn gelu_tanh(x: &mut [f32]) {
    for v in x {
        *v = gelu_tanh_one(*v);
    }
}

/// One element of [`gelu_tanh`].
pub fn gelu_tanh_one(x: f32) -> f32 {
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// One element of the squared-relu activation: `max(x, 0) * max(x, 0)`.
pub fn relu_squared_one(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

/// SiLU in place: `x / (1 + expf(−x))` (ggml `ggml_silu_f32`, the scalar form; the SIMD body of
/// `ggml_vec_silu_f32` is [`crate::ggml::silu_rows`]).
pub fn silu(x: &mut [f32]) {
    for v in x {
        *v = silu_one(*v);
    }
}

/// One element of [`silu`].
pub fn silu_one(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Sigmoid in place: `1 / (1 + expf(−x))` (ggml `op_sigmoid`; torch `sigmoid` agrees within 1 ulp).
pub fn sigmoid(x: &mut [f32]) {
    for v in x {
        *v = sigmoid_one(*v);
    }
}

/// One element of [`sigmoid`].
pub fn sigmoid_one(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Softplus in place, ggml `op_softplus`: `x > 20 ? x : logf(1 + expf(x))` (GDN's `dt` path).
pub fn softplus(x: &mut [f32]) {
    for v in x {
        *v = softplus_one(*v);
    }
}

/// One element of [`softplus`].
pub fn softplus_one(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// `out = silu(gate) · up` (SwiGLU, ggml `ggml_swiglu_split` scalar form).
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
    check_len("swiglu up", up.len(), gate.len())?;
    check_len("swiglu out", out.len(), gate.len())?;
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = silu_one(g) * u;
    }
    Ok(())
}

/// `out = gelu_erf(act) · gate` (GeGLU, HF ModernBERT MLP: `act(input) * gate` with exact GELU).
pub fn geglu_erf(act: &[f32], gate: &[f32], out: &mut [f32]) -> Result<()> {
    check_len("geglu gate", gate.len(), act.len())?;
    check_len("geglu out", out.len(), act.len())?;
    for ((o, &a), &g) in out.iter_mut().zip(act).zip(gate) {
        *o = gelu_erf_one(a) * g;
    }
    Ok(())
}

/// `out = gelu_tanh(act) · gate` (ggml `ggml_geglu` scalar formula).
pub fn geglu_tanh(act: &[f32], gate: &[f32], out: &mut [f32]) -> Result<()> {
    check_len("geglu gate", gate.len(), act.len())?;
    check_len("geglu out", out.len(), act.len())?;
    for ((o, &a), &g) in out.iter_mut().zip(act).zip(gate) {
        *o = gelu_tanh_one(a) * g;
    }
    Ok(())
}

/// Softmax over rows of width `n`, in place, in ggml's scalar order
/// (`ggml_compute_forward_soft_max_f32` without mask: `max`, `y = expf(x − max)`, `sum` in f64,
/// `y ·= (float)(1/sum)`). A row of all `−inf` becomes all zeros (no NaN).
pub fn softmax_rows(x: &mut [f32], n: usize) -> Result<()> {
    check_rows("softmax", x.len(), n)?;
    for row in x.chunks_exact_mut(n) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max == f32::NEG_INFINITY {
            row.fill(0.0);
            continue;
        }
        let mut sum = 0.0f64;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += f64::from(*v);
        }
        let inv = (1.0 / sum) as f32;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    Ok(())
}

/// L2-normalise rows of width `n`, in place, ggml `ggml_compute_forward_l2_norm_f32`:
/// `sum += (ggml_float)(x·x)`, `scale = 1.0f/fmaxf(sqrtf((float)sum), eps)`, `y = x·scale`.
pub fn l2_norm_rows(x: &mut [f32], n: usize, eps: f32) -> Result<()> {
    check_rows("l2_norm", x.len(), n)?;
    for row in x.chunks_exact_mut(n) {
        let scale = l2_scale(row, eps);
        for v in row.iter_mut() {
            *v *= scale;
        }
    }
    Ok(())
}

/// The ggml l2_norm row scale (see [`l2_norm_rows`]).
pub fn l2_scale(row: &[f32], eps: f32) -> f32 {
    let sum: f64 = row.iter().map(|&v| f64::from(v * v)).sum();
    1.0 / (sum as f32).sqrt().max(eps)
}

/// Embedding gather: `out[i] = table[ids[i]]` for a row-major `[vocab, n]` table (ggml
/// `ggml_get_rows`, torch `nn.Embedding`). An id outside the table is `Err` (never a panic).
pub fn embedding(table: &[f32], n: usize, ids: &[u32], out: &mut [f32]) -> Result<()> {
    check_rows("embedding table", table.len(), n)?;
    let vocab = table.len() / n;
    let want = ids
        .len()
        .checked_mul(n)
        .ok_or_else(|| Error::InvalidInput("embedding: output size overflows".into()))?;
    check_len("embedding out", out.len(), want)?;
    for (&id, orow) in ids.iter().zip(out.chunks_exact_mut(n)) {
        let id = id as usize;
        if id >= vocab {
            return Err(Error::InvalidInput(format!(
                "embedding: token id {id} outside the vocabulary of {vocab}"
            )));
        }
        orow.copy_from_slice(&table[id * n..(id + 1) * n]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_matches_hand_value() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32, 1.0, 1.0, 2.0];
        let mut out = [0.0f32; 4];
        rms_norm(&x, &w, 0.0, &mut out).unwrap();
        let s = (30.0f32 / 4.0).sqrt();
        assert!((out[0] - 1.0 / s).abs() < 1e-6);
        assert!((out[3] - 8.0 / s).abs() < 1e-6);
        assert!(rms_norm(&x, &[1.0; 3], 0.0, &mut out).is_err());
        assert!(rms_norm(&x, &w, 0.0, &mut [0.0; 3]).is_err());
    }

    #[test]
    fn rms_norm_rounds_the_square_before_the_f64_sum() {
        let x = [1.000_000_1f32; 2];
        let rounded = f64::from(x[0] * x[0]);
        let exact = f64::from(x[0]) * f64::from(x[0]);
        assert_ne!(rounded, exact);
        let want = 1.0 / (((rounded * 2.0) / 2.0) as f32).sqrt();
        assert_eq!(rms_scale(&x, 0.0), want);
    }

    #[test]
    fn softmax_sums_to_one_and_masks() {
        let mut x = [1.0f32, 2.0, 3.0, 0.0, 0.0, 0.0];
        softmax_rows(&mut x, 3).unwrap();
        assert!((x[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((x[3] - 1.0 / 3.0).abs() < 1e-6);
        let mut m = [f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY];
        softmax_rows(&mut m, 2).unwrap();
        assert_eq!(m, [0.0, 1.0, 0.0, 0.0]);
        assert!(softmax_rows(&mut x, 4).is_err());
        assert!(softmax_rows(&mut x, 0).is_err());
    }

    #[test]
    fn layer_norm_zero_mean() {
        let x = [1.0f32, 3.0];
        let mut out = [0.0f32; 2];
        layer_norm(&x, &[1.0, 1.0], Some(&[0.5, 0.5]), 0.0, &mut out).unwrap();
        assert!((out[0] + 0.5).abs() < 1e-6 && (out[1] - 1.5).abs() < 1e-6);
        assert!(layer_norm(&x, &[1.0, 1.0], Some(&[0.5]), 0.0, &mut out).is_err());
    }

    #[test]
    fn activations_hand_values() {
        let mut g = [1.0f32, 0.0, -3.0];
        gelu_erf(&mut g).unwrap();
        assert!((g[0] - 0.841_344_7).abs() < 1e-7, "{}", g[0]);
        assert_eq!(g[1], 0.0);
        assert!((g[2] + 0.004_049_67).abs() < 1e-7, "{}", g[2]);
        let mut t = [1.0f32];
        gelu_tanh(&mut t);
        assert!((t[0] - 0.841_192).abs() < 1e-6, "{}", t[0]);
        let mut s = [0.0f32, 2.0];
        silu(&mut s);
        assert_eq!(s[0], 0.0);
        assert!((s[1] - 1.761_594_2).abs() < 1e-6);
        let mut sg = [0.0f32];
        sigmoid(&mut sg);
        assert_eq!(sg[0], 0.5);
        let mut sp = [0.0f32, 30.0];
        softplus(&mut sp);
        assert!((sp[0] - std::f32::consts::LN_2).abs() < 1e-7);
        assert_eq!(sp[1], 30.0);
        let mut o = [0.0f32; 2];
        swiglu(&[2.0, 0.0], &[3.0, 5.0], &mut o).unwrap();
        assert!((o[0] - 3.0 * 1.761_594_2).abs() < 1e-5 && o[1] == 0.0);
        assert!(swiglu(&[2.0], &[3.0, 5.0], &mut o).is_err());
        geglu_erf(&[1.0, 0.0], &[2.0, 2.0], &mut o).unwrap();
        assert!((o[0] - 2.0 * 0.841_344_7).abs() < 1e-6);
        geglu_tanh(&[1.0, 0.0], &[2.0, 2.0], &mut o).unwrap();
        assert!((o[0] - 2.0 * 0.841_192).abs() < 1e-5);
    }

    #[test]
    fn l2_norm_unit_rows_and_eps() {
        let mut x = [3.0f32, 4.0, 0.0, 0.0];
        l2_norm_rows(&mut x, 2, 1e-6).unwrap();
        assert!((x[0] - 0.6).abs() < 1e-7 && (x[1] - 0.8).abs() < 1e-7);
        assert_eq!(&x[2..], &[0.0, 0.0]);
        assert!(l2_norm_rows(&mut x, 3, 1e-6).is_err());
    }

    #[test]
    fn embedding_gathers_and_rejects_bad_ids() {
        let table = [0.0f32, 1.0, 10.0, 11.0, 20.0, 21.0];
        let mut out = [0.0f32; 4];
        embedding(&table, 2, &[2, 0], &mut out).unwrap();
        assert_eq!(out, [20.0, 21.0, 0.0, 1.0]);
        assert!(embedding(&table, 2, &[3, 0], &mut out).is_err());
        assert!(embedding(&table, 2, &[1], &mut out).is_err());
        assert!(embedding(&table, 4, &[0], &mut out).is_err());
    }
}
