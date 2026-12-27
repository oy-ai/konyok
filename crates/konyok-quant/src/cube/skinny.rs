// SPDX-License-Identifier: Apache-2.0

//! Prefill GEMM of a plain (F32 / F16 / BF16) weight with FEW rows (bonsai's `ssm_alpha` /
//! `ssm_beta`: 48 × 5120 BF16) on 32-lane planes, for `qmatmul_plain_cube`'s CubeK mode.
//!
//! CubeK's autotuned matmul launched 16 cubes for `[256, 5120] × [5120, 48]` and took ~215 µs
//! per call on the RTX 3090: 96 calls per 256-token ubatch, ~9 % of a bonsai pp512.
//! [`skinny_gemm`]: a warp owns `TT` tokens × `RW` rows; lane `l` walks the column pairs
//! `2l + 64i` of the weight words in place (coalesced, the whole weight is L2-resident), widened
//! exactly ([`super::plain::plain_at`]), one f32 FMA per product, then an xor butterfly per
//! output. Full f32 products (CubeK read the widened f32 weight as tf32). `KONYOK_SKINNY=0` keeps
//! CubeK. With `round` (`GgmlCuda`, [`launch_act`]; BF16 / F16 weights) each activation is first
//! rounded to the weight's type on load ([`super::plain::act_at`], as `plain_gemm_reg` does), so
//! every product is exact in f32, and the sum is compensated: each lane and each butterfly step
//! keeps the rounding error of its additions (`TwoSum`, [`two_sum_err`]) in a second f32, added
//! once at the end. The result is the exact sum up to ~2⁻⁴⁸ relative, rounded once: the f64
//! path's value except where the exact sum lies that close to an f32 rounding boundary. Without
//! `round` the activation is read as is and the sum is plain f32 FMAs.

use super::plain::{act_at, plain_at};
use super::u32_of;
use burn::tensor::DType;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::Result;

/// Rows per warp.
const RW: usize = 16;
/// Tokens per warp.
const TT: usize = 2;
/// Warps per cube.
const WPC: usize = 4;
/// Most rows this path takes.
pub const MAX_ROWS: usize = 256;

/// `out[t·rows + r] = Σ_kk x[t·k + kk]·w[r·k + kk]` (with `round`: `x` rounded to the weight's
/// type, the sum compensated); warp `cube·WPC + y` = (token block, row
/// group). Launched unchecked: `k` even; rows past `rows` read row `rows − 1`, tokens past
/// `tokens` read token `tokens − 1`, neither is written; warps past the last (token block, row
/// group) return (uniform per warp).
#[allow(clippy::manual_div_ceil)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn skinny_gemm(
    x: &Tensor<f32>,
    w: &Tensor<i32>,
    out: &mut Tensor<f32>,
    tokens: u32,
    k: u32,
    rows: u32,
    #[comptime] rw: usize,
    #[comptime] tt: usize,
    #[comptime] elem: u32,
    #[comptime] round: bool,
) {
    let lane = UNIT_POS_X as usize;
    let gw = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let rows = rows as usize;
    let tokens = tokens as usize;
    let k = k as usize;
    let groups = (rows + rw - 1) / rw;
    let tblocks = (tokens + tt - 1) / tt;
    if gw < tblocks * groups {
        let t0 = (gw / groups) * tt;
        let r0 = (gw % groups) * rw;
        let mut wrow = Array::<usize>::new(rw);
        #[unroll]
        for r in 0..rw {
            let mut c = r0 + r;
            if c >= rows {
                c = rows - 1;
            }
            wrow[r] = c * k;
        }
        let mut xrow = Array::<usize>::new(tt);
        #[unroll]
        for j in 0..tt {
            let mut t = t0 + j;
            if t >= tokens {
                t = tokens - 1;
            }
            xrow[j] = t * k;
        }
        let mut acc = Array::<f32>::new(comptime![rw * tt]);
        let mut low = Array::<f32>::new(comptime![rw * tt]);
        #[unroll]
        for e in 0..comptime![rw * tt] {
            acc[e] = 0.0f32;
            low[e] = 0.0f32;
        }
        let mut kk = 2 * lane;
        while kk < k {
            let mut x0 = Array::<f32>::new(tt);
            let mut x1 = Array::<f32>::new(tt);
            #[unroll]
            for j in 0..tt {
                x0[j] = act_at(x, xrow[j] + kk, elem, round);
                x1[j] = act_at(x, xrow[j] + kk + 1, elem, round);
            }
            #[unroll]
            for r in 0..rw {
                let w0 = plain_at(w, wrow[r] + kk, elem);
                let w1 = plain_at(w, wrow[r] + kk + 1, elem);
                #[unroll]
                for j in 0..tt {
                    let e = r * tt + j;
                    add_pair(&mut acc, &mut low, e, w0, x0[j], w1, x1[j], round);
                }
            }
            kk += 64;
        }
        #[unroll]
        for e in 0..comptime![rw * tt] {
            acc[e] = plane_total(acc[e], low[e], round);
        }
        if lane == 0 {
            #[unroll]
            for r in 0..rw {
                #[unroll]
                for j in 0..tt {
                    if r0 + r < rows && t0 + j < tokens {
                        out[(t0 + j) * rows + r0 + r] = acc[r * tt + j];
                    }
                }
            }
        }
    }
}

/// Adds `weight * input + next_weight * next_input` to element `e` of `total`: two FMAs, or with `round` the compensated
/// sum, whose `error` collects what the two additions lost.
#[cube]
#[allow(clippy::too_many_arguments)]
fn add_pair(
    total: &mut Array<f32>,
    error: &mut Array<f32>,
    e: usize,
    weight: f32,
    input: f32,
    next_weight: f32,
    next_input: f32,
    #[comptime] round: bool,
) {
    if comptime![round] {
        let first = weight * input;
        let first_sum = total[e] + first;
        let second = next_weight * next_input;
        let second_sum = first_sum + second;
        error[e] +=
            two_sum_err(total[e], first, first_sum) + two_sum_err(first_sum, second, second_sum);
        total[e] = second_sum;
    } else {
        total[e] = fma(next_weight, next_input, fma(weight, input, total[e]));
    }
}

/// The sum of `part` over the 32 lanes of the plane (xor butterfly). With `round` every step keeps
/// its rounding error next to the lanes' `error`, added once at the end.
#[cube]
fn plane_total(part: f32, error: f32, #[comptime] round: bool) -> f32 {
    let mut total = part;
    if comptime![round] {
        let mut lost = error;
        #[unroll]
        for step in 0..5u32 {
            let mask = 16u32 >> step;
            let other = plane_shuffle_xor(total, mask);
            let sum = total + other;
            lost = lost + plane_shuffle_xor(lost, mask) + two_sum_err(total, other, sum);
            total = sum;
        }
        total += lost;
    } else {
        total += plane_shuffle_xor(total, 16u32);
        total += plane_shuffle_xor(total, 8u32);
        total += plane_shuffle_xor(total, 4u32);
        total += plane_shuffle_xor(total, 2u32);
        total += plane_shuffle_xor(total, 1u32);
    }
    total
}

/// The rounding error of the f32 sum `sum = a + b` (Knuth's `TwoSum`: `a + b = sum + err`
/// exactly, any order of `a` and `b`).
#[cube]
pub fn two_sum_err(a: f32, b: f32, sum: f32) -> f32 {
    let back = sum - a;
    (a - (sum - back)) + (b - back)
}

/// Whether the path is on (`quant.plain.skinny`, `KONYOK_SKINNY=0` = off).
fn on() -> bool {
    crate::knobs::plain::get().skinny
}

/// [`skinny_gemm`] of the plain weight words `w` (`[rows, k]` of `elem`, read in place) and the
/// f32 `x` (`[tokens, k]`) where it applies: 32-lane planes, more than
/// [`super::kernels::GEMV_MAX_TOKENS`] tokens, at most [`MAX_ROWS`] rows, `k` even. `None`
/// elsewhere (the caller runs CubeK).
pub fn launch(
    elem: u32,
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
) -> Option<Result<CubeTensor>> {
    launch_act(elem, false, w, x, rows, k)
}

/// [`launch`] with, when `round` (the `GgmlCuda` prefill of `qmatmul_plain_cube`), the activation
/// rounded to the weight's type on load and the compensated sum; the same applicability, `None`
/// elsewhere.
pub fn launch_act(
    elem: u32,
    round: bool,
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
) -> Option<Result<CubeTensor>> {
    let xs = x.meta.shape();
    if xs.len() != 2 || xs[1] != k {
        return None;
    }
    let tokens = xs[0];
    if !on()
        || rows == 0
        || rows > MAX_ROWS
        || !k.is_multiple_of(2)
        || tokens <= super::kernels::GEMV_MAX_TOKENS
        || x.dtype != DType::F32
        || !super::plane32(&x.client)
    {
        return None;
    }
    Some((|| {
        let xt = into_contiguous(x.clone());
        let client = xt.client.clone();
        let out = kernel_output(
            client.clone(),
            xt.device.clone(),
            [tokens, rows].into(),
            DType::F32,
        );
        skinny_into([w, &xt], [&out], elem, round, [rows, k])?;
        Ok(out)
    })())
}

/// M4-S8f, `q.skinny`, a = `[elem, rows, k]` (`tokens` = `ins[1]`'s first dim; O note: the
/// header's list lacks `tokens`, which sets the grid); moved from [`launch`] (
/// `crates/konyok-quant/src/cube/skinny.rs:137–179`: the closure body `:151–177`, launch `:162`;
/// `warps` and the grid inside). `ins = [w, x]` (the plain weight words `[rows, k]` of `elem`,
/// contiguous f32 `x` `[tokens, k]`), `outs = [out]` (`[tokens, rows]` f32). [`launch`] keeps its
/// `None` checks, `into_contiguous`, the `kernel_output`, calls this, and returns
/// `Some(Ok(out))` (or the error).
pub(crate) fn skinny_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    elem: u32,
    round: bool,
    [rows, k]: [usize; 2],
) -> Result<()> {
    let [w, x] = ins;
    let [out] = outs;
    let tokens = x.meta.shape()[0];
    let client = x.client.clone();
    let warps = tokens.div_ceil(TT) * rows.div_ceil(RW);
    // SAFETY: warp (token block, row group) reads x[t·k + kk], kk < k, for t ≤ tokens − 1
    unsafe {
        skinny_gemm::launch_unchecked(
            &client,
            super::grid(warps.div_ceil(WPC))?,
            CubeDim::new_2d(32, WPC as u32),
            x.clone().into_tensor_arg(),
            w.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32_of(tokens, "tokens")?,
            u32_of(k, "k")?,
            u32_of(rows, "rows")?,
            RW,
            TT,
            elem,
            round,
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "skinny_s8_tests.rs"]
mod s8_tests;
