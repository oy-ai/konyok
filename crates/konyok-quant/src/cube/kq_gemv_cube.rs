// SPDX-License-Identifier: Apache-2.0

//! Q8_0 and Q6_K decode GEMVs written in `#[cube]` Rust: the ports of the hand-written MSL GEMVs
//! `mv_q8_ks` / `mv_q6k` of `dsk-kernels` ([`super::kq_gemv_hand`], llama.cpp's
//! `kernel_mul_mv_{q8_0,q6_K}_f32` structure) to one portable CubeCL source, with the hand
//! kernels' fixed choices turned into comptime parameters picked per device by CubeCL autotune
//! ([`gemv`]):
//!
//! * `nr` — rows per plane (the hand Q8_0 kernel: 2, Q6_K: 1);
//! * `lpb` — lanes per block, i.e. the load width: a lane reads `32 / lpb` Q8_0 codes (the hand
//!   kernel: 2 lanes, 16 codes as four 4-byte loads) or, for Q6_K, `32 / (lpb / 2)` values per
//!   quarter-block stream (the hand kernel: 8 lanes, 8 values = two 4-byte loads per stream);
//! * `pr × ks` — planes per cube: `pr` row groups, each of `nr` rows, served by `ks` planes that
//!   split the row's blocks (split-K; the hand Q8_0 kernel: 1 × 4, Q6_K: 2 × 1). The `ks` plane
//!   sums of a row meet in shared memory and are added in plane order.
//!
//! A cube owns `pr·nr` consecutive rows and one token (grid z). Lane `l` of plane `s` of a row
//! group takes the blocks `s·B + l / lpb, + ks·B, …` (`B = PLANE_DIM / lpb` blocks per plane step),
//! reads its activations once as 128-bit loads and shares them over the `nr` rows, accumulates in
//! f32 (`Σ_block d · Σ q·x` for Q8_0, `Σ_block d · Σ_quarter sc · Σ q·x` for Q6_K: the hand
//! kernels' expressions) and the plane sums the lanes (`plane_sum`). Nothing assumes Apple's 32
//! lanes except that the plane width is fixed (`plane_size_min == plane_size_max`) and a multiple
//! of `lpb`.
//!
//! Numerics: the `F32` class — exact weights (`d·q`, `d·sc·(q − 32)` as f32 products of exact
//! values) times f32 activations, f32 sums in a blocked order; within `k·2⁻²⁴·Σ|w·x|` of the f64
//! dot, like the hand kernels (tests at the end).
//!
//! Selection: `kq::run`'s decode GEMV comes here for Q8_0, Q4_K and Q5_K weights by default
//! ([`GemvFmt::cube_default`]); `KONYOK_KQ_CUBE=1` routes every format here (and the Q4_K prefill GEMM
//! to [`super::kq_cube`]), `KONYOK_KQ_CUBE=0` none ([`super::kq_cube::gemv_on`]).
//! `KONYOK_KQ_GEMV=nr,lpb,pr,ks` fixes the shape (no tuning); `KONYOK_UNI_TUNE=0` takes the hand
//! kernels' shape ([`GemvCfg::hand`]) instead of autotuning. `lpb` and `ks` change a row's
//! summation order, `nr` and `pr` do not: under exact numerics the tuner keeps the hand kernel's
//! `lpb` and `ks` and ranks `nr` × `pr` only ([`GemvCfg::order`], [`konyok_kernel::tune::order_pinned`]).

#![allow(clippy::manual_is_multiple_of)]

use super::kernels::F4;
use super::u32_of;
use super::universal::tune_on;
use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use half::f16;
use konyok_backend::kernel_output;
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Result};
use konyok_kernel::{Case, Config, Knob, Problem, Reference, Rng, Work, konyok_kernel};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// The formats this module runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GemvFmt {
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    /// OCP MXFP8 (`crate::mxfp8`): 33-byte blocks `u8 e; u8 q[32]` (E8M0 scale, FP8 E4M3 codes).
    Mxfp8,
}

impl GemvFmt {
    /// Whether `kq::run` takes this format's decode GEMV here by default (`KONYOK_KQ_CUBE` unset):
    /// where the cold-tuned `#[cube]` GEMV beats the hand MSL one on every `gemv-kq` bench shape
    /// on the M6 (kernel-macro bench 3). Q4_K, Q5_K: 4-11 % faster everywhere.
    /// Q8_0: 0.4-2.4 % faster on all seven shapes in two of three runs (attn_q 4096x4096 is a tie:
    /// +0.2 % in the third). Q6_K: since round 10's aligned-word loads (its 210-byte blocks start
    /// mid-word every other block) 3.8-10.2 % faster than the hand kernel on all five shapes
    /// (kernel-macro bench 6): every format is cube now.
    pub fn cube_default(self) -> bool {
        matches!(
            self,
            GemvFmt::Q8_0 | GemvFmt::Q4K | GemvFmt::Q5K | GemvFmt::Q6K | GemvFmt::Mxfp8
        )
    }

    /// Values per block.
    pub const fn qk(self) -> usize {
        match self {
            GemvFmt::Q8_0 | GemvFmt::Mxfp8 => 32,
            GemvFmt::Q4K | GemvFmt::Q5K | GemvFmt::Q6K => 256,
        }
    }
    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            GemvFmt::Q8_0 => 34,
            GemvFmt::Q4K => 144,
            GemvFmt::Q5K => 176,
            GemvFmt::Q6K => 210,
            GemvFmt::Mxfp8 => 33,
        }
    }
    /// Bytes per row of `k` values.
    pub const fn row_bytes(self, k: usize) -> usize {
        k / self.qk() * self.block_bytes()
    }
    /// The hand kernel's format ([`super::kq_gemv_hand`]); `None` for MXFP8, whose hand MSL
    /// body is `cube::kq`'s `mv_mxfp8`.
    pub const fn hand(self) -> Option<super::kq_gemv_hand::HandFmt> {
        Some(match self {
            GemvFmt::Q8_0 => super::kq_gemv_hand::HandFmt::Q8_0,
            GemvFmt::Q4K => super::kq_gemv_hand::HandFmt::Q4K,
            GemvFmt::Q5K => super::kq_gemv_hand::HandFmt::Q5K,
            GemvFmt::Q6K => super::kq_gemv_hand::HandFmt::Q6K,
            GemvFmt::Mxfp8 => return None,
        })
    }
}

/// The 32-bit little-endian word starting at byte `off` (`off` even).
#[cube]
fn word2(w: &Tensor<i32>, off: usize) -> u32 {
    let lo = u32::reinterpret(w[off / 4]);
    let mut out = lo;
    if off % 4 != 0 {
        let hi = u32::reinterpret(w[off / 4 + 1]);
        out = (lo >> 16) | (hi << 16);
    }
    out
}

/// The f16 at byte `off` (`off` even), as f32.
#[cube]
fn half_at(w: &Tensor<i32>, off: usize) -> f32 {
    let word = u32::reinterpret(w[off / 4]);
    let bits = (word >> (((off % 4) * 8) as u32)) & 0xFFFF;
    f32::cast_from(Vector::<f16, Const<2>>::reinterpret(bits).extract(0usize))
}

/// The signed byte at byte `off`, as f32.
#[cube]
fn i8_at(w: &Tensor<i32>, off: usize) -> f32 {
    let word = u32::reinterpret(w[off / 4]);
    let b = (word >> (((off % 4) * 8) as u32)) & 0xFF;
    f32::cast_from(i32::cast_from(b) - i32::cast_from((b & 0x80) << 1))
}

/// The unsigned byte at byte `off`.
#[cube]
fn u8_at(w: &Tensor<i32>, off: usize) -> u32 {
    let word = u32::reinterpret(w[off / 4]);
    (word >> (((off % 4) * 8) as u32)) & 0xFF
}

/// ggml `get_scale_min_k4` of sub-block `j` of the k-quant header at byte `hdr` (`scales[12]`
/// at `hdr + 4`), packed as `sc | m << 8`.
#[cube]
fn k4_scale_min(w: &Tensor<i32>, hdr: usize, j: usize) -> u32 {
    let q = hdr + 4;
    let mut sc = u8_at(w, q + j) & 63;
    let mut m = u8_at(w, q + j + 4) & 63;
    if j >= 4 {
        sc = (u8_at(w, q + j + 4) & 0xF) | ((u8_at(w, q + j - 4) >> 6) << 4);
        m = (u8_at(w, q + j + 4) >> 4) | ((u8_at(w, q + j) >> 6) << 4);
    }
    sc | (m << 8)
}

/// The horizontal sum of `a`.
#[cube]
fn hsum4(a: F4) -> f32 {
    a.extract(0usize) + a.extract(1usize) + a.extract(2usize) + a.extract(3usize)
}

/// Four signed bytes (a little-endian word) as f32.
#[cube]
fn i8x4(q: u32) -> F4 {
    let u = Vector::<u8, Const<4>>::reinterpret(q ^ 0x8080_8080u32);
    F4::cast_from(u) - F4::new(128.0f32)
}

/// Four unsigned bytes (a little-endian word) as f32, minus `bias`.
#[cube]
fn u8x4(q: u32, bias: f32) -> F4 {
    F4::cast_from(Vector::<u8, Const<4>>::reinterpret(q)) - F4::new(bias)
}

/// The horizontal sum of `a·b`.
#[cube]
fn dot4(a: F4, b: F4) -> f32 {
    let p = a * b;
    p.extract(0usize) + p.extract(1usize) + p.extract(2usize) + p.extract(3usize)
}

/// The first rows of a plane: `base[rr]` = the byte offset `r·rb + off` of row `r = first_row + rr`
/// (rows past `rows` read the last row: they compute and write nothing), `sums[rr] = 0`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rows_init(
    base: &mut Array<usize>,
    sums: &mut Array<f32>,
    first_row: usize,
    rows: usize,
    rb: usize,
    off: usize,
    #[comptime] nr: usize,
) {
    #[unroll]
    for rr in 0..nr {
        let mut r = first_row + rr;
        if r >= rows {
            r = rows - 1;
        }
        base[rr] = r * rb + off;
        sums[rr] = 0.0f32;
    }
}

/// The plane-sum + shared-memory reduction shared by both GEMVs: plane `(rg, s)` holds `acc`
/// (its `nr` row partials); the cube's first `pr·nr` units add the `ks` slices in order and
/// write rows `< rows` of token `tok`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_store(
    acc: &Array<f32>,
    out: &mut Tensor<f32>,
    cube: usize,
    rg: usize,
    s: usize,
    tok: usize,
    rows: usize,
    #[comptime] nr: usize,
    #[comptime] pr: usize,
    #[comptime] ks: usize,
) {
    let mut part = Shared::<[f32]>::new_slice(comptime![pr * ks * nr]);
    #[unroll]
    for rr in 0..nr {
        let v = plane_sum(acc[rr]);
        if UNIT_POS_PLANE == 0 {
            part[(rg * ks + s) * nr + rr] = v;
        }
    }
    sync_cube();
    let tid = UNIT_POS as usize;
    if tid < comptime![pr * nr] {
        let g = tid / nr;
        let rr = tid % nr;
        let mut t = 0.0f32;
        #[unroll]
        for q in 0..ks {
            t += part[(g * ks + q) * nr + rr];
        }
        let r = (cube * pr + g) * nr + rr;
        if r < rows {
            out[tok * rows + r] = t;
        }
    }
}

/// Shared GEMV bodies, by `quant_gemv_kernel!` id.
const BODY_Q8: u32 = 0;
const BODY_MXFP8: u32 = 1;
const BODY_FOUR_BIT: u32 = 2;
const BODY_FIVE_BIT: u32 = 3;
const BODY_SIX_BIT: u32 = 4;

/// The body of kernel `body` (a `BODY_*` id), the format choice made at compile time.
#[cube]
#[allow(clippy::too_many_arguments)]
fn quant_gemv_body(
    w: &Tensor<i32>,
    input: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    #[comptime] body: u32,
    #[comptime] nr: usize,
    #[comptime] lpb: usize,
    #[comptime] pr: usize,
    #[comptime] ks: usize,
) {
    if comptime![body == BODY_Q8] {
        quant_gemv_byte_codes(w, input, out, rows, k, false, nr, lpb, pr, ks);
    } else if comptime![body == BODY_MXFP8] {
        quant_gemv_byte_codes(w, input, out, rows, k, true, nr, lpb, pr, ks);
    } else if comptime![body == BODY_FOUR_BIT] {
        qgemv_k45(w, input, out, rows, k, false, nr, lpb, pr, ks);
    } else if comptime![body == BODY_FIVE_BIT] {
        qgemv_k45(w, input, out, rows, k, true, nr, lpb, pr, ks);
    } else {
        quant_gemv_q6k_at(w, input, out, rows as usize, k as usize, nr, lpb, pr, ks);
    }
}

/// A decode GEMV kernel `$name` (its docs and `#[konyok_kernel]` attributes passed in): the
/// parameters every kernel of this file shares, running [`quant_gemv_body`] `$body`.
macro_rules! quant_gemv_kernel {
    ($(#[$m:meta])* $name:ident => $body:ident) => {
        $(#[$m])*
        #[cube(launch_unchecked)]
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            w: &Tensor<i32>,
            input: &Tensor<F4>,
            out: &mut Tensor<f32>,
            rows: u32,
            k: u32,
            #[comptime] nr: usize,
            #[comptime] lpb: usize,
            #[comptime] pr: usize,
            #[comptime] ks: usize,
        ) {
            quant_gemv_body(w, input, out, rows, k, $body, nr, lpb, pr, ks);
        }
    };
}

/// The body of the 32-value block GEMVs ([`qgemv_q8_0`], `mx = false`: `f16 d; i8 q[32]`, 34
/// bytes; [`qgemv_mxfp8`], `mx = true`: `u8 e; u8 q[32]`, 33 bytes). Lane `il` of a block's `lpb`
/// takes the `nq = 32 / lpb` codes from `il·nq` as `nq / 4` words: its aligned words plus the
/// next one where they start mid-word, funnel-shifted (Q8_0 blocks are 2 bytes off every other
/// block, MXFP8 blocks at any byte). Only the scale and the code decode differ per format.
#[cube]
#[allow(clippy::too_many_arguments)]
fn quant_gemv_byte_codes(
    w: &Tensor<i32>,
    input: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    #[comptime] mx: bool,
    #[comptime] nr: usize,
    #[comptime] lpb: usize,
    #[comptime] pr: usize,
    #[comptime] ks: usize,
) {
    let bb = comptime![if mx { 33usize } else { 34usize }];
    let head = comptime![if mx { 1usize } else { 2usize }];
    let nq = comptime![32 / lpb];
    let nw = comptime![32 / lpb / 4];
    let nw1 = comptime![32 / lpb / 4 + 1];
    let pdim = PLANE_DIM as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane = UNIT_POS as usize / pdim;
    let rg = plane / ks;
    let s = plane % ks;
    let cube = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tok = CUBE_POS_Z as usize;
    let rows = rows as usize;
    let k = k as usize;
    let nb = k / 32;
    let rb = nb * bb;
    let bps = pdim / lpb;
    let ix = lane / lpb;
    let il = lane % lpb;
    let xb = tok * (k / 4) + (il * nq) / 4;
    let mut base = Array::<usize>::new(nr);
    let mut acc = Array::<f32>::new(nr);
    rows_init(&mut base, &mut acc, (cube * pr + rg) * nr, rows, rb, head + il * nq, nr);
    let mut ib = s * bps + ix;
    let step = ks * bps;
    let mut yl = Array::<F4>::new(nw);
    let mut aw = Array::<u32>::new(nw1);
    while ib < nb {
        #[unroll]
        for j in 0..nw {
            yl[j] = input[xb + ib * 8 + j];
        }
        #[unroll]
        for rr in 0..nr {
            let off = base[rr] + ib * bb;
            let block_start = off - head - il * nq;
            let d = if comptime![mx] {
                f32::reinterpret((u8_at(w, block_start) + 8) << 23)
            } else {
                half_at(w, block_start)
            };
            let wb = off / 4;
            let sh = ((off % 4) * 8) as u32;
            #[unroll]
            for j in 0..nw {
                aw[j] = u32::reinterpret(w[wb + j]);
            }
            aw[nw] = 0u32;
            if sh != 0 {
                aw[nw] = u32::reinterpret(w[wb + nw]);
            }
            let mut sq = 0.0f32;
            #[unroll]
            for j in 0..nw {
                let q = (aw[j] >> sh) | ((aw[j + 1] << 1) << (31 - sh));
                if comptime![mx] {
                    sq += e4m3_dot_four(q, yl[j]);
                } else {
                    sq += dot4(yl[j], i8x4(q));
                }
            }
            acc[rr] += sq * d;
        }
        ib += step;
    }
    reduce_store(&acc, out, cube, rg, s, tok, rows, nr, pr, ks);
}

quant_gemv_kernel! {
/// Q8_0 decode GEMV, see the module docs. `out[t·rows + r] = Σ_k w[r, k]·x[t, k]`; block =
/// `f16 d; i8 q[32]` (34 bytes), weight `d·q`.
///
/// Launched unchecked: `k % 32 == 0`, `32 % lpb == 0` and `32 / lpb % 4 == 0`, `PLANE_DIM` a
/// multiple of `lpb`, `pr·ks·PLANE_DIM` units per cube; rows past `rows` read the last row and
/// write nothing.
#[konyok_kernel(
    problem = GemvProblem,
    reference = gemv_reference,
    tol = order(1.0),
    formats = [q8_0],
    shapes = [(1, 32, 1), (7, 96, 1), (64, 4096, 1), (130, 2048, 3), (33, 7168, 8), (1024, 2816, 1), (37, 2112, 8)],
    knobs(nr = [1, 2, 4], lpb = [2, 4, 8], pr = [1, 2, 4, 8], ks = [1, 2, 4, 8]),
    bench = "gemv-kq/q8_0",
    bench_shapes = [
        ("qwen3-8b.ffn_up", 12288, 4096, 1),
        ("qwen3-8b.ffn_down", 4096, 12288, 1),
        ("qwen3-8b.attn_q", 4096, 4096, 1),
        ("qwen3-8b.attn_k", 1024, 4096, 1),
        ("deepseek.expert_up", 2048, 7168, 1),
        ("deepseek.expert_down", 7168, 2048, 1),
        ("deepseek.dense_up", 18432, 7168, 1),
    ],
    ggml = "mul_mv q8_0",
)]
    qgemv_q8_0 => BODY_Q8
}

quant_gemv_kernel! {
/// Q6_K decode GEMV, see the module docs. Block = `u8 ql[128]; u8 qh[64]; i8 sc[16]; f16 d` (210
/// bytes); value `l` of half `ip` (l < 128, quarter `q = l / 32`) is `d·sc[8·ip + (l % 32) / 16 +
/// 2q]·(q6 − 32)`, `q6` = 4 bits of `ql` and 2 of `qh` (ggml `dequantize_row_q6_K`).
///
/// A block is served by `lpb` lanes (`lpb ∈ {4, 8, 16}`): lane `t` takes half `t / (lpb/2)`, and
/// in each of its four quarters the `nv = 64 / lpb` values from `nv·(t % (lpb/2))` (one scale
/// each: `nv ≤ 16`). The `−32` offset is taken out of the dot as in the Q4_K/Q5_K kernel's `dmin`
/// term: `Σ y·(q − 32) = Σ y·q − 32·Σ y`, the activation sums once per block for all `nr` rows.
///
/// Launched unchecked: `k % 256 == 0`, `PLANE_DIM` a multiple of `lpb`, `pr·ks·PLANE_DIM` units
/// per cube; rows past `rows` read the last row and write nothing.
#[konyok_kernel(
    problem = GemvProblem,
    reference = gemv_reference,
    tol = order(1.0),
    formats = [q6_K],
    shapes = [(1, 256, 1), (5, 512, 1), (64, 4096, 1), (130, 2048, 3), (33, 7168, 8)],
    knobs(nr = [1, 2, 4], lpb = [4, 8, 16], pr = [1, 2, 4, 8], ks = [1, 2, 4, 8]),
    bench = "gemv-kq/q6_K",
    bench_shapes = [
        ("qwen3-8b.ffn_down", 4096, 12288, 1),
        ("qwen3-8b.attn_v", 1024, 4096, 1),
        ("deepseek.expert_up", 2048, 7168, 1),
        ("deepseek.expert_down", 7168, 2048, 1),
        ("deepseek.dense_up", 18432, 7168, 1),
    ],
    ggml = "mul_mv q6_K",
)]
    qgemv_q6k => BODY_SIX_BIT
}

/// The [`qgemv_q6k`] body (sizes as `usize`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn quant_gemv_q6k_at(
    w: &Tensor<i32>,
    x4: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: usize,
    k: usize,
    #[comptime] nr: usize,
    #[comptime] lpb: usize,
    #[comptime] pr: usize,
    #[comptime] ks: usize,
) {
    let half = comptime![lpb / 2];
    let nv = comptime![64 / lpb];
    let nwq = comptime![64 / lpb / 4];
    let nwq1 = comptime![64 / lpb / 4 + 1];
    let pdim = PLANE_DIM as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane = UNIT_POS as usize / pdim;
    let rg = plane / ks;
    let s = plane % ks;
    let cube = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tok = CUBE_POS_Z as usize;
    let nb = k / 256;
    let rb = nb * 210;
    let bpp = pdim / lpb;
    let ix = lane / lpb;
    let t = lane % lpb;
    let ip = t / half;
    let il = t % half;
    let l0 = nv * il;
    let is = 8 * ip + l0 / 16;
    let ql = 64 * ip + l0;
    let qh = 128 + 32 * ip + l0;
    let xb = tok * (k / 4) + (128 * ip + l0) / 4;
    let r0 = (cube * pr + rg) * nr;
    let mut base = Array::<usize>::new(nr);
    let mut acc = Array::<f32>::new(nr);
    #[unroll]
    for rr in 0..nr {
        let mut r = r0 + rr;
        if r >= rows {
            r = rows - 1;
        }
        base[rr] = r * rb;
        acc[rr] = 0.0f32;
    }
    let mut ib = s * bpp + ix;
    let step = ks * bpp;
    let mut ya = Array::<F4>::new(nwq);
    let mut yb = Array::<F4>::new(nwq);
    let mut yc = Array::<F4>::new(nwq);
    let mut yd = Array::<F4>::new(nwq);
    while ib < nb {
        let xi = xb + ib * 64;
        let mut sy0 = 0.0f32;
        let mut sy1 = 0.0f32;
        let mut sy2 = 0.0f32;
        let mut sy3 = 0.0f32;
        #[unroll]
        for j in 0..nwq {
            ya[j] = x4[xi + j];
            yb[j] = x4[xi + 8 + j];
            yc[j] = x4[xi + 16 + j];
            yd[j] = x4[xi + 24 + j];
            sy0 += hsum4(ya[j]);
            sy1 += hsum4(yb[j]);
            sy2 += hsum4(yc[j]);
            sy3 += hsum4(yd[j]);
        }
        sy0 *= 32.0f32;
        sy1 *= 32.0f32;
        sy2 *= 32.0f32;
        sy3 *= 32.0f32;
        #[unroll]
        for rr in 0..nr {
            let blk = base[rr] + ib * 210;
            let d = half_at(w, blk + 208);
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let wb = blk / 4;
            let sh = ((blk % 4) * 8) as u32;
            let mut a1 = Array::<u32>::new(nwq1);
            let mut a2 = Array::<u32>::new(nwq1);
            let mut ah = Array::<u32>::new(nwq1);
            #[unroll]
            for j in 0..nwq1 {
                a1[j] = u32::reinterpret(w[wb + ql / 4 + j]);
                a2[j] = u32::reinterpret(w[wb + ql / 4 + 8 + j]);
                ah[j] = u32::reinterpret(w[wb + qh / 4 + j]);
            }
            #[unroll]
            for j in 0..nwq {
                let mut q1 = a1[j];
                let mut q2 = a2[j];
                let mut h = ah[j];
                if sh != 0 {
                    q1 = (a1[j] >> 16) | (a1[j + 1] << 16);
                    q2 = (a2[j] >> 16) | (a2[j + 1] << 16);
                    h = (ah[j] >> 16) | (ah[j + 1] << 16);
                }
                let v0 = (q1 & 0x0F0F_0F0Fu32) | ((h & 0x0303_0303u32) << 4);
                let v1 = (q2 & 0x0F0F_0F0Fu32) | ((h & 0x0C0C_0C0Cu32) << 2);
                let v2 = ((q1 >> 4) & 0x0F0F_0F0Fu32) | (h & 0x3030_3030u32);
                let v3 = ((q2 >> 4) & 0x0F0F_0F0Fu32) | ((h & 0xC0C0_C0C0u32) >> 2);
                s0 += dot4(ya[j], u8x4(v0, 0.0f32));
                s1 += dot4(yb[j], u8x4(v1, 0.0f32));
                s2 += dot4(yc[j], u8x4(v2, 0.0f32));
                s3 += dot4(yd[j], u8x4(v3, 0.0f32));
            }
            let sc = blk + 192 + is;
            acc[rr] += d
                * ((s0 - sy0) * i8_at(w, sc)
                    + (s1 - sy1) * i8_at(w, sc + 2)
                    + (s2 - sy2) * i8_at(w, sc + 4)
                    + (s3 - sy3) * i8_at(w, sc + 6));
        }
        ib += step;
    }
    reduce_store(&acc, out, cube, rg, s, tok, rows, nr, pr, ks);
}

/// Q4_K / Q5_K decode GEMV, see the module docs (`llama.cpp`'s `kernel_mul_mv_q{4,5}_K_f32`
/// arithmetic). Block = `f16 d; f16 dmin; u8 scales[12]; [u8 qh[32];] u8 qs[128]` (144 / 176
/// bytes); value `p` (sub-block `j = p / 32`, chunk `c = j / 2`) is
/// `d·sc_j·q − dmin·m_j`, `q` the low (even `j`) or high (odd `j`) nibble of `qs[32c + p % 32]`
/// plus, for Q5_K, bit `j` of `qh[p % 32]` as 16.
///
/// A block is served by `lpb` lanes (`lpb ∈ {4, 8, 16}`): lane `t` takes half `iq = t / (lpb/2)`
/// and the `nv = 64 / lpb` values from `nv·(t % (lpb/2))` of each of the sub-blocks `2iq`,
/// `2iq + 1`, `2iq + 4`, `2iq + 5`.
///
/// Launched unchecked: `k % 256 == 0`, `PLANE_DIM` a multiple of `lpb`, `pr·ks·PLANE_DIM` units
/// per cube; rows past `rows` read the last row and write nothing.
#[cube]
#[allow(clippy::too_many_arguments)]
fn qgemv_k45(
    w: &Tensor<i32>,
    x4: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    #[comptime] q5: bool,
    #[comptime] nr: usize,
    #[comptime] lpb: usize,
    #[comptime] pr: usize,
    #[comptime] ks: usize,
) {
    let bb = comptime![if q5 { 176usize } else { 144usize }];
    let codes_start = comptime![if q5 { 48usize } else { 16usize }];
    let half = comptime![lpb / 2];
    let nv = comptime![64 / lpb];
    let nwq = comptime![64 / lpb / 4];
    let pdim = PLANE_DIM as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane = UNIT_POS as usize / pdim;
    let rg = plane / ks;
    let s = plane % ks;
    let cube = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tok = CUBE_POS_Z as usize;
    let rows = rows as usize;
    let k = k as usize;
    let nb = k / 256;
    let rb = nb * bb;
    let bpp = pdim / lpb;
    let ix = lane / lpb;
    let t = lane % lpb;
    let iq = t / half;
    let il = t % half;
    let l0 = nv * il;
    let codes_low = codes_start + 32 * iq + l0;
    let codes_high = codes_start + 32 * (iq + 2) + l0;
    let qh0 = 16 + l0;
    let xb = tok * (k / 4) + (64 * iq + l0) / 4;
    let r0 = (cube * pr + rg) * nr;
    let mut base = Array::<usize>::new(nr);
    let mut acc = Array::<f32>::new(nr);
    #[unroll]
    for rr in 0..nr {
        let mut r = r0 + rr;
        if r >= rows {
            r = rows - 1;
        }
        base[rr] = r * rb;
        acc[rr] = 0.0f32;
    }
    let mut ib = s * bpp + ix;
    let step = ks * bpp;
    let mut ya = Array::<F4>::new(nwq);
    let mut yb = Array::<F4>::new(nwq);
    let mut yc = Array::<F4>::new(nwq);
    let mut yd = Array::<F4>::new(nwq);
    let j0 = 2 * iq;
    let hs = (2 * iq) as u32;
    while ib < nb {
        let xi = xb + ib * 64;
        let mut sy0 = 0.0f32;
        let mut sy1 = 0.0f32;
        let mut sy2 = 0.0f32;
        let mut sy3 = 0.0f32;
        #[unroll]
        for j in 0..nwq {
            ya[j] = x4[xi + j];
            yb[j] = x4[xi + 8 + j];
            yc[j] = x4[xi + 32 + j];
            yd[j] = x4[xi + 40 + j];
            sy0 += hsum4(ya[j]);
            sy1 += hsum4(yb[j]);
            sy2 += hsum4(yc[j]);
            sy3 += hsum4(yd[j]);
        }
        #[unroll]
        for rr in 0..nr {
            let blk = base[rr] + ib * bb;
            let d = half_at(w, blk);
            let dmin = half_at(w, blk + 2);
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            #[unroll]
            for j in 0..nwq {
                let qa = word2(w, blk + codes_low + 4 * j);
                let qc = word2(w, blk + codes_high + 4 * j);
                let mut v0 = qa & 0x0F0F_0F0Fu32;
                let mut v1 = (qa >> 4) & 0x0F0F_0F0Fu32;
                let mut v2 = qc & 0x0F0F_0F0Fu32;
                let mut v3 = (qc >> 4) & 0x0F0F_0F0Fu32;
                if comptime![q5] {
                    let h = word2(w, blk + qh0 + 4 * j);
                    v0 |= ((h >> hs) & 0x0101_0101u32) << 4;
                    v1 |= ((h >> (hs + 1)) & 0x0101_0101u32) << 4;
                    v2 |= ((h >> (hs + 4)) & 0x0101_0101u32) << 4;
                    v3 |= ((h >> (hs + 5)) & 0x0101_0101u32) << 4;
                }
                s0 += dot4(ya[j], u8x4(v0, 0.0f32));
                s1 += dot4(yb[j], u8x4(v1, 0.0f32));
                s2 += dot4(yc[j], u8x4(v2, 0.0f32));
                s3 += dot4(yd[j], u8x4(v3, 0.0f32));
            }
            let p0 = k4_scale_min(w, blk, j0);
            let p1 = k4_scale_min(w, blk, j0 + 1);
            let p2 = k4_scale_min(w, blk, j0 + 4);
            let p3 = k4_scale_min(w, blk, j0 + 5);
            let c0 = f32::cast_from(p0 & 0xFF);
            let c1 = f32::cast_from(p1 & 0xFF);
            let c2 = f32::cast_from(p2 & 0xFF);
            let c3 = f32::cast_from(p3 & 0xFF);
            let m0 = f32::cast_from(p0 >> 8);
            let m1 = f32::cast_from(p1 >> 8);
            let m2 = f32::cast_from(p2 >> 8);
            let m3 = f32::cast_from(p3 >> 8);
            acc[rr] += d * (c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3)
                - dmin * (m0 * sy0 + m1 * sy1 + m2 * sy2 + m3 * sy3);
        }
        ib += step;
    }
    reduce_store(&acc, out, cube, rg, s, tok, rows, nr, pr, ks);
}

quant_gemv_kernel! {
/// Q4_K decode GEMV ([`qgemv_k45`] without the fifth bit).
#[konyok_kernel(
    problem = GemvProblem,
    reference = gemv_reference,
    tol = order(1.0),
    formats = [q4_K],
    shapes = [(1, 256, 1), (5, 512, 1), (64, 4096, 1), (130, 2048, 3), (33, 7168, 8)],
    knobs(nr = [1, 2, 4], lpb = [4, 8, 16], pr = [1, 2, 4, 8], ks = [1, 2, 4, 8]),
    bench = "gemv-kq/q4_K",
    bench_shapes = [
        ("qwen3-8b.ffn_up", 12288, 4096, 1),
        ("qwen3-8b.attn_q", 4096, 4096, 1),
        ("qwen3-8b.attn_k", 1024, 4096, 1),
        ("deepseek.expert_up", 2048, 7168, 1),
        ("deepseek.expert_down", 7168, 2048, 1),
    ],
    ggml = "mul_mv q4_K",
)]
    qgemv_q4k => BODY_FOUR_BIT
}

quant_gemv_kernel! {
/// Q5_K decode GEMV ([`qgemv_k45`] with the fifth bit from `qh`). No ggml column: `konyok-bench`'s
/// formats have no Q5_K layout yet.
#[konyok_kernel(
    problem = GemvProblem,
    reference = gemv_reference,
    tol = order(1.0),
    formats = [q5_K],
    shapes = [(1, 256, 1), (5, 512, 1), (64, 4096, 1), (130, 2048, 3), (33, 7168, 8)],
    knobs(nr = [1, 2, 4], lpb = [4, 8, 16], pr = [1, 2, 4, 8], ks = [1, 2, 4, 8]),
    bench = "gemv-kq/q5_K",
    bench_shapes = [
        ("qwen3-8b.ffn_down", 4096, 12288, 1),
        ("qwen3-8b.attn_v", 1024, 4096, 1),
        ("deepseek.expert_up", 2048, 7168, 1),
        ("deepseek.expert_down", 7168, 2048, 1),
    ],
)]
    qgemv_q5k => BODY_FIVE_BIT
}

/// The four FP8 E4M3 codes of the little-endian word `q`, dotted with `y` (`y.i` · code `i`).
/// Each code becomes an fp16 by bit placement (its 7 magnitude bits at bits 13..7, its sign at
/// bit 15): the E4M3 value times 2⁻⁸, exact for normal and subnormal codes; the 2⁸ is folded
/// into the block scale ([`qgemv_mxfp8`]).
#[cube]
fn e4m3_dot_four(q: u32, y: F4) -> f32 {
    let a = q & 0x00FF_00FFu32;
    let b = (q >> 8) & 0x00FF_00FFu32;
    let even_half = Vector::<f16, Const<2>>::reinterpret(((a & 0x007F_007Fu32) << 7) | ((a & 0x0080_0080u32) << 8));
    let odd_half = Vector::<f16, Const<2>>::reinterpret(((b & 0x007F_007Fu32) << 7) | ((b & 0x0080_0080u32) << 8));
    (y.extract(0usize) * f32::cast_from(even_half.extract(0usize))
        + y.extract(2usize) * f32::cast_from(even_half.extract(1usize)))
        + (y.extract(1usize) * f32::cast_from(odd_half.extract(0usize))
            + y.extract(3usize) * f32::cast_from(odd_half.extract(1usize)))
}

quant_gemv_kernel! {
/// MXFP8 decode GEMV, see the module docs. Block = `u8 e; u8 q[32]` (33 bytes, OCP MX: E8M0
/// scale, FP8 E4M3 codes); weight `e4m3(q)·2^(e − 127)`, computed as the fp16 bit placement of
/// [`e4m3_dot_four`] times the f32 `2^(e − 119)` (exact: the converter emits `e ≤ 246`).
///
/// A block is served by `lpb` lanes (`lpb ∈ {1, 2, 4, 8}`): lane `il` takes the `nq = 32 / lpb`
/// codes from `il·nq` as `nq / 4` words. The 33-byte blocks start at any byte, so each lane loads
/// its `nq / 4` aligned words plus the next one where it is misaligned and funnel-shifts the
/// pairs (as the Q8_0 kernel's mid-word blocks).
///
/// Launched unchecked: `k % 32 == 0`, `32 / lpb % 4 == 0`, `PLANE_DIM` a multiple of `lpb`,
/// `pr·ks·PLANE_DIM` units per cube; rows past `rows` read the last row and write nothing.
#[konyok_kernel(
    problem = GemvProblem,
    reference = gemv_reference,
    tol = order(1.0),
    formats = [mxfp8],
    shapes = [
        (1, 32, 1),
        (7, 96, 1),
        (64, 4096, 1),
        (130, 2048, 3),
        (33, 7168, 8),
        (256, 3072, 1),
        (768, 3072, 1),
        (3072, 768, 2),
        (4096, 3072, 1),
        (3072, 4096, 4),
        (3072, 12288, 1)
    ],
    knobs(nr = [1, 2, 4], lpb = [1, 2, 4, 8], pr = [1, 2, 4, 8], ks = [1, 2, 4, 8]),
    bench = "gemv-kq/mxfp8",
    bench_shapes = [
        ("nano.attn_q", 4096, 3072, 1),
        ("nano.attn_kv", 256, 3072, 1),
        ("nano.attn_o", 3072, 4096, 1),
        ("nano.shexp_up", 4096, 3072, 1),
        ("nano.dense_up", 12288, 3072, 1),
        ("nano.dense_down", 3072, 12288, 1),
        ("nano.mtp_linear", 3072, 6144, 1),
    ],
)]
    qgemv_mxfp8 => BODY_MXFP8
}

/// GEMV launch shape: `nr` rows per plane, `lpb` lanes per block, `pr` row groups × `ks` K-split
/// planes per cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemvCfg {
    pub nr: usize,
    pub lpb: usize,
    pub pr: usize,
    pub ks: usize,
}

impl std::fmt::Display for GemvCfg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "nr{}_lpb{}_p{}x{}", self.nr, self.lpb, self.pr, self.ks)
    }
}

impl GemvCfg {
    /// The hand kernels' shapes ([`super::kq_gemv_hand`]).
    pub const fn hand(fmt: GemvFmt) -> GemvCfg {
        match fmt {
            GemvFmt::Q8_0 => GemvCfg {
                nr: 2,
                lpb: 2,
                pr: 1,
                ks: 4,
            },
            GemvFmt::Q4K => GemvCfg {
                nr: 2,
                lpb: 8,
                pr: 2,
                ks: 1,
            },
            GemvFmt::Q5K | GemvFmt::Q6K => GemvCfg {
                nr: 1,
                lpb: 8,
                pr: 2,
                ks: 1,
            },
            GemvFmt::Mxfp8 => GemvCfg {
                nr: 2,
                lpb: 4,
                pr: 2,
                ks: 1,
            },
        }
    }

    /// The knobs that change a row's summation order: `lpb` (which lane sums which values) and
    /// `ks` (the split-K planes); `nr` and `pr` only place rows.
    pub fn order(&self) -> (usize, usize) {
        (self.lpb, self.ks)
    }

    /// `nr,lpb,pr,ks`.
    pub fn parse(v: &str) -> Option<GemvCfg> {
        let n: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        Some(GemvCfg {
            nr: *n.first()?,
            lpb: *n.get(1)?,
            pr: *n.get(2)?,
            ks: *n.get(3)?,
        })
    }

    /// Whether the shape is valid for `fmt` on `pdim`-wide planes with `max_units` per cube.
    pub fn valid(self, fmt: GemvFmt, pdim: usize, max_units: usize) -> bool {
        let lpb_ok = match fmt {
            GemvFmt::Q8_0 => matches!(self.lpb, 1 | 2 | 4 | 8),
            GemvFmt::Q4K | GemvFmt::Q5K => matches!(self.lpb, 4 | 8 | 16),
            GemvFmt::Q6K => matches!(self.lpb, 4 | 8 | 16),
            GemvFmt::Mxfp8 => matches!(self.lpb, 1 | 2 | 4 | 8),
        };
        lpb_ok
            && (1..=8).contains(&self.nr)
            && self.pr >= 1
            && self.ks >= 1
            && pdim > 0
            && pdim.is_multiple_of(self.lpb)
            && self.pr * self.ks * pdim <= max_units
            && self.pr * self.ks <= 16
    }

    /// The tuning candidates for `fmt`: the knob product declared in the kernel's `#[konyok_kernel]`
    /// ([`QGEMV_Q8_0_KNOBS`], [`QGEMV_Q6K_KNOBS`]) with at most 8 planes per cube, valid here.
    pub fn candidates(fmt: GemvFmt, pdim: usize, max_units: usize) -> Vec<GemvCfg> {
        let knobs = GemvCfg::knobs(fmt);
        let mut v: Vec<GemvCfg> = konyok_kernel::product(knobs)
            .iter()
            .filter_map(|c| GemvCfg::from_config(knobs, c))
            .filter(|c| c.pr * c.ks <= 8 && c.valid(fmt, pdim, max_units))
            .collect();
        let h = GemvCfg::hand(fmt);
        if h.valid(fmt, pdim, max_units) && !v.contains(&h) {
            v.push(h);
        }
        v
    }

    /// The knobs of `fmt`'s kernel.
    pub fn knobs(fmt: GemvFmt) -> &'static [Knob] {
        match fmt {
            GemvFmt::Q8_0 => QGEMV_Q8_0_KNOBS,
            GemvFmt::Q4K => QGEMV_Q4K_KNOBS,
            GemvFmt::Q5K => QGEMV_Q5K_KNOBS,
            GemvFmt::Q6K => QGEMV_Q6K_KNOBS,
            GemvFmt::Mxfp8 => QGEMV_MXFP8_KNOBS,
        }
    }

    /// The shape of knob configuration `c`.
    pub fn from_config(knobs: &[Knob], c: &Config) -> Option<GemvCfg> {
        Some(GemvCfg {
            nr: c.get(knobs, "nr")?,
            lpb: c.get(knobs, "lpb")?,
            pr: c.get(knobs, "pr")?,
            ks: c.get(knobs, "ks")?,
        })
    }
}

static LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// GEMV launches so far in this process (tests, benches).
pub fn launches() -> u64 {
    LAUNCHES.load(Ordering::Relaxed)
}

/// The client's fixed plane width, if it has one.
pub fn plane_width(client: &cubecl::client::Client) -> Option<usize> {
    let hw = &client.properties().hardware;
    (hw.plane_size_min == hw.plane_size_max && hw.plane_size_min > 0)
        .then_some(hw.plane_size_min as usize)
}

fn max_units(client: &cubecl::client::Client) -> usize {
    let hw = &client.properties().hardware;
    hw.max_units_per_cube.min(hw.max_cube_dim.0) as usize
}

/// One launch of the `fmt` GEMV with `cfg` into `out` (`[tokens, rows]` f32): `w` the weight
/// words (row r at byte `r·row_bytes(k)`, from [`super::upload_words`]), `x` contiguous
/// `[tokens, k]` f32.
#[allow(clippy::too_many_arguments)]
pub fn gemv_with(
    cfg: GemvCfg,
    fmt: GemvFmt,
    w: &CubeTensor,
    x: &CubeTensor,
    out: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<()> {
    gemv_kq_cube_into([w, x], [out], fmt, [rows, k, tokens], cfg)
}

/// M4-S8m, `q.gemv_kq_cube`, a = `[fmt as u32, rows, k, tokens, cfg.nr, cfg.lpb, cfg.pr,
/// cfg.ks]`; moved from [`gemv_with`] (
/// `crates/konyok-quant/src/cube/kq_gemv_cube.rs:829–921`, the four `qgemv_{q8_0,q4k,q5k,q6k}::
/// launch_unchecked` at :890 / :898 / :906 / :914). `ins = [w, x]` (weight words from
/// [`super::upload_words`], contiguous `[tokens, k]` f32), `outs = [out]` (`[tokens, rows]` f32).
pub(crate) fn gemv_kq_cube_into(
    ins: [&CubeTensor; 2],
    outs: [&CubeTensor; 1],
    fmt: GemvFmt,
    [rows, k, tokens]: [usize; 3],
    cfg: GemvCfg,
) -> Result<()> {
    let a = vec![
        fmt as u32,
        rows as u32,
        k as u32,
        tokens as u32,
        cfg.nr as u32,
        cfg.lpb as u32,
        cfg.pr as u32,
        cfg.ks as u32,
    ];
    let _t = konyok_backend::ltrace::scope("q.gemv_kq_cube", &a);
    let [w, x] = ins;
    let [out] = outs;
    let client = &x.client;
    let pdim = plane_width(client).ok_or_else(|| {
        Error::Unsupported("kq cube GEMV: the device's plane width is not fixed".into())
    })?;
    if !cfg.valid(fmt, pdim, max_units(client)) {
        return Err(Error::InvalidInput(format!(
            "kq cube GEMV {fmt:?}: {cfg} does not fit this device"
        )));
    }
    if k == 0 || !k.is_multiple_of(fmt.qk()) || rows == 0 || tokens == 0 {
        return Err(Error::InvalidInput(format!(
            "kq cube GEMV {fmt:?}: {rows} x {k}, {tokens} tokens"
        )));
    }
    let need = rows * fmt.row_bytes(k);
    if w.meta.shape().num_elements() * 4 < need {
        return Err(Error::InvalidInput(format!(
            "kq cube GEMV {fmt:?}: weight {rows} x {k} needs {need} bytes, have {} words",
            w.meta.shape().num_elements()
        )));
    }
    let cubes = rows.div_ceil(cfg.pr * cfg.nr);
    let gx = cubes.clamp(1, 65_535);
    let count = CubeCount::Static(
        u32_of(gx, "row tiles")?,
        u32_of(cubes.div_ceil(gx), "row tiles")?,
        u32_of(tokens, "tokens")?,
    );
    let dim = CubeDim::new_1d(u32_of(cfg.pr * cfg.ks * pdim, "units")?);
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
    let (wa, xa, oa) = (
        w.clone().into_tensor_arg(),
        x.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
    );
    let (r32, k32) = (u32_of(rows, "rows")?, u32_of(k, "k")?);
    macro_rules! launch {
        ($kernel:ident) => {
            // SAFETY: the checks above: `k` is whole blocks of `fmt` and `w` holds `rows` rows.
            unsafe {
                $kernel::launch_unchecked(
                    client, count, dim, wa, xa, oa, r32, k32, cfg.nr, cfg.lpb, cfg.pr, cfg.ks,
                )
            }
        };
    }
    match fmt {
        GemvFmt::Q8_0 => launch!(qgemv_q8_0),
        GemvFmt::Q4K => launch!(qgemv_q4k),
        GemvFmt::Q5K => launch!(qgemv_q5k),
        GemvFmt::Q6K => launch!(qgemv_q6k),
        GemvFmt::Mxfp8 => launch!(qgemv_mxfp8),
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemvKey {
    fmt: GemvFmt,
    rows: usize,
    k: usize,
    tokens: usize,
}

impl std::fmt::Display for GemvKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "kq-cube-gemv-{:?}-{}x{}-t{}",
            self.fmt, self.rows, self.k, self.tokens
        )
    }
}

impl cubecl::tune::AutotuneKey for GemvKey {}

type GemvIn = (
    CubeTensor,
    CubeTensor,
    CubeTensor,
    GemvFmt,
    usize,
    usize,
    usize,
);

thread_local! {
    /// Tests and benches: this thread's shape in place of the tuner's.
    static FORCED: std::cell::Cell<Option<GemvCfg>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with this thread's GEMV shape forced to `cfg` (`None`: autotune).
pub fn with_cfg<R>(cfg: Option<GemvCfg>, f: impl FnOnce() -> R) -> R {
    let b = FORCED.with(|v| v.replace(cfg));
    let r = f();
    FORCED.with(|v| v.set(b));
    r
}

/// `KONYOK_COLD_TUNE=0`: CubeCL's own autotuner (warm, same buffers) instead of [`konyok_kernel::tune`],
/// except under exact numerics (CubeCL's tuner would rank every summation order).
pub fn cold_tune_on() -> bool {
    konyok_config::section::<konyok_config::fixed::Tune>().cold || konyok_kernel::tune::exact()
}

fn env_cfg() -> Option<GemvCfg> {
    static V: std::sync::OnceLock<Option<GemvCfg>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        crate::knobs::kq::get()
            .gemv
            .as_deref()
            .and_then(GemvCfg::parse)
    })
}

thread_local! {
    /// [`gemv`]'s cold-tuned picks per (device, shape).
    static PICKS: std::cell::RefCell<std::collections::HashMap<(burn_cubecl::CubeDevice, GemvKey), GemvCfg>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// The `fmt` GEMV `[tokens, rows] = x · Wᵀ`, see [`gemv_with`]. Shape: this thread's forced one
/// ([`with_cfg`]), `KONYOK_KQ_GEMV`, the hand kernel's (`KONYOK_UNI_TUNE=0`), else autotune over
/// [`GemvCfg::candidates`] (keyed by format, rows, k and tokens).
pub fn gemv(
    fmt: GemvFmt,
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
) -> Result<CubeTensor> {
    let client = x.client.clone();
    let out = kernel_output(
        client.clone(),
        x.device.clone(),
        [tokens, rows].into(),
        DType::F32,
    );
    if let Some(c) = FORCED
        .with(|v| v.get())
        .or_else(env_cfg)
        .or((!tune_on()).then(|| GemvCfg::hand(fmt)))
    {
        gemv_with(c, fmt, w, x, &out, rows, k, tokens)?;
        return Ok(out);
    }
    let gkey = GemvKey {
        fmt,
        rows,
        k,
        tokens,
    };
    let pkey = (x.device.clone(), gkey.clone());
    if cold_tune_on()
        && let Some(c) = PICKS.with(|m| m.borrow().get(&pkey).copied())
    {
        gemv_with(c, fmt, w, x, &out, rows, k, tokens)?;
        return Ok(out);
    }
    let pdim = plane_width(&client).ok_or_else(|| {
        Error::Unsupported("kq cube GEMV: the device's plane width is not fixed".into())
    })?;
    let mu = max_units(&client);
    let cands = konyok_kernel::tune::order_pinned(
        GemvCfg::candidates(fmt, pdim, mu),
        &GemvCfg::hand(fmt),
        GemvCfg::order,
    );
    if cold_tune_on() {
        static TUNER: konyok_kernel::tune::ColdTuner =
            konyok_kernel::tune::ColdTuner::new("konyok-kq-cube-gemv");
        let key = gkey.to_string();
        let i = TUNER.pick(
            w,
            rows * fmt.row_bytes(k),
            tune_version(),
            &key,
            &cands,
            &|c: &GemvCfg, wc| gemv_with(*c, fmt, wc, x, &out, rows, k, tokens),
        )?;
        PICKS.with(|m| m.borrow_mut().insert(pkey, cands[i]));
        gemv_with(cands[i], fmt, w, x, &out, rows, k, tokens)?;
        return Ok(out);
    }
    use cubecl::tune::{LocalTuner, Tunable, TunableSet, TuneGroup, local_tuner};
    static TUNER: LocalTuner<GemvKey, cubecl::CubeTuneId> = local_tuner!("konyok-kq-cube-gemv");
    let id = cubecl::CubeTuneId::new(&client, &x.device);
    let set = TUNER.init(&id, move || {
        let group_all = TuneGroup::<GemvKey>::new("all", |_| 1);
        let key_of = |i: &GemvIn| GemvKey {
            fmt: i.3,
            rows: i.4,
            k: i.5,
            tokens: i.6,
        };
        let mut set: TunableSet<GemvKey, GemvIn, ()> = TunableSet::new_cloning_inputs(key_of);
        let mut seen: Vec<GemvCfg> = Vec::new();
        for f in [
            GemvFmt::Q8_0,
            GemvFmt::Q4K,
            GemvFmt::Q5K,
            GemvFmt::Q6K,
            GemvFmt::Mxfp8,
        ] {
            for c in GemvCfg::candidates(f, pdim, mu) {
                if seen.contains(&c) {
                    continue;
                }
                seen.push(c);
                let t = Tunable::new(
                    &c.to_string(),
                    move |(w, x, out, fmt, rows, k, tokens): GemvIn| {
                        gemv_with(c, fmt, &w, &x, &out, rows, k, tokens).map_err(|e| e.to_string())
                    },
                )
                .group(
                    &group_all,
                    move |key: &GemvKey| if c.valid(key.fmt, pdim, mu) { 1 } else { -1 },
                );
                set = set.with(t);
            }
        }
        set
    });
    TUNER.execute(
        &id,
        &client,
        set,
        (w.clone(), x.clone(), out.clone(), fmt, rows, k, tokens),
    );
    Ok(out)
}

/// Random well-formed blocks of `fmt`: random codes (and Q6_K scales), small positive `d`.
pub fn random_weight(rng: &mut Rng, fmt: GemvFmt, rows: usize, k: usize) -> Vec<u8> {
    let mut b = rng.bytes(rows * fmt.row_bytes(k));
    for blk in b.chunks_exact_mut(fmt.block_bytes()) {
        let d = f16::from_f32(0.0005 + 0.01 * rng.unit().abs()).to_le_bytes();
        match fmt {
            GemvFmt::Q8_0 => blk[0..2].copy_from_slice(&d),
            GemvFmt::Q4K | GemvFmt::Q5K => {
                blk[0..2].copy_from_slice(&d);
                let dmin = f16::from_f32(0.0005 + 0.005 * rng.unit().abs()).to_le_bytes();
                blk[2..4].copy_from_slice(&dmin);
            }
            GemvFmt::Q6K => blk[208..210].copy_from_slice(&d),
            GemvFmt::Mxfp8 => {
                blk[0] = 112 + (rng.next_u64() % 9) as u8;
                for q in &mut blk[1..] {
                    if *q & 0x7F == 0x7F {
                        *q ^= 1;
                    }
                }
            }
        }
    }
    b
}

/// The exact weights of a row (ggml `dequantize_row_q8_0` / `dequantize_row_q6_K`), in f64.
pub fn dequant_row(fmt: GemvFmt, row: &[u8]) -> Vec<f64> {
    let mut out = Vec::with_capacity(row.len() / fmt.block_bytes() * fmt.qk());
    for b in row.chunks_exact(fmt.block_bytes()) {
        match fmt {
            GemvFmt::Q8_0 => {
                let d = f64::from(f16::from_le_bytes([b[0], b[1]]).to_f32());
                out.extend(b[2..34].iter().map(|&q| d * f64::from(q as i8)));
            }
            GemvFmt::Q4K | GemvFmt::Q5K => {
                let q5 = fmt == GemvFmt::Q5K;
                let d = f64::from(f16::from_le_bytes([b[0], b[1]]).to_f32());
                let dmin = f64::from(f16::from_le_bytes([b[2], b[3]]).to_f32());
                let sc = &b[4..16];
                let (qh, qs) = if q5 {
                    (&b[16..48], &b[48..176])
                } else {
                    (&b[0..0], &b[16..144])
                };
                for p in 0..256 {
                    let j = p / 32;
                    let (s, m) = if j < 4 {
                        (sc[j] & 63, sc[j + 4] & 63)
                    } else {
                        (
                            (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
                            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                        )
                    };
                    let byte = qs[32 * (j / 2) + p % 32];
                    let mut q = if j % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    if q5 && (qh[p % 32] >> j) & 1 == 1 {
                        q += 16;
                    }
                    out.push(d * f64::from(s) * f64::from(q) - dmin * f64::from(m));
                }
            }
            GemvFmt::Mxfp8 => {
                let mut v = [0f32; 32];
                crate::mxfp8::decode_block(b, &mut v);
                out.extend(v.iter().map(|&x| f64::from(x)));
            }
            GemvFmt::Q6K => {
                let d = f64::from(f16::from_le_bytes([b[208], b[209]]).to_f32());
                let mut y = [0f64; 256];
                for n in 0..2 {
                    let (ql, qh, sc) = (&b[64 * n..], &b[128 + 32 * n..], &b[192 + 8 * n..]);
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = i32::from((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32;
                        let q2 = i32::from((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        let s = |i: usize| d * f64::from(sc[i] as i8);
                        y[128 * n + l] = s(is) * f64::from(q1);
                        y[128 * n + l + 32] = s(is + 2) * f64::from(q2);
                        y[128 * n + l + 64] = s(is + 4) * f64::from(q3);
                        y[128 * n + l + 96] = s(is + 6) * f64::from(q4);
                    }
                }
                out.extend(y);
            }
        }
    }
    out
}

/// A Q8_0 / Q6_K GEMV case on a device: random weights (cycled over cold copies in benches) and
/// activations; the production path is [`gemv`], a knob configuration forces [`gemv_with`]'s
/// shape, the baseline `konyok-msl` is the hand-written MSL GEMV ([`super::kq_gemv_hand`]).
#[derive(Debug)]
pub struct GemvProblem {
    fmt: GemvFmt,
    rows: usize,
    k: usize,
    tokens: usize,
    bytes: Vec<u8>,
    x: Vec<f32>,
    w: Vec<CubeTensor>,
    xt: CubeTensor,
    msl: bool,
}

impl Problem for GemvProblem {
    fn new(dev: &konyok_kernel::Device, case: &Case, rng: &mut Rng) -> Result<Self> {
        let fmt = match case.fmt {
            "q8_0" => GemvFmt::Q8_0,
            "q4_K" => GemvFmt::Q4K,
            "q5_K" => GemvFmt::Q5K,
            "q6_K" => GemvFmt::Q6K,
            "mxfp8" => GemvFmt::Mxfp8,
            f => return Err(Error::Unsupported(format!("kq cube GEMV: format {f}"))),
        };
        let (rows, k, tokens) = (case.rows, case.cols, case.tokens);
        let bytes = random_weight(rng, fmt, rows, k);
        let x = rng.activations(tokens * k);
        let xt = konyok_kernel::upload_f32(dev, x.clone(), tokens, k)?;
        if plane_width(&xt.client).is_none() {
            return Err(Error::Unsupported(
                "kq cube GEMV: the device's plane width is not fixed".into(),
            ));
        }
        let copies = konyok_kernel::copies(bytes.len(), case.cold_mb, 1024);
        let w = (0..copies)
            .map(|_| {
                super::upload_words(&bytes, dev)
                    .try_into_primitive::<burn_cubecl::CubeBackend>()
                    .map_err(|_| Error::Unsupported("kq cube GEMV: not a cube device".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let msl = super::tensor_ops::runs_msl(&xt.client);
        Ok(GemvProblem {
            fmt,
            rows,
            k,
            tokens,
            bytes,
            x,
            w,
            xt,
            msl,
        })
    }

    fn launch(&self, config: Option<&Config>, i: u64) -> Result<CubeTensor> {
        let w = &self.w[i as usize % self.w.len()];
        let cfg = match config {
            Some(c) => Some(
                GemvCfg::from_config(GemvCfg::knobs(self.fmt), c)
                    .ok_or_else(|| Error::InvalidInput(format!("kq cube GEMV: {}", c.label)))?,
            ),
            None => None,
        };
        let run = || gemv(self.fmt, w, &self.xt, self.rows, self.k, self.tokens);
        match cfg {
            Some(c) => with_cfg(Some(c), run),
            None => run(),
        }
    }

    fn baselines(&self) -> Vec<&'static str> {
        if self.msl && self.fmt.hand().is_some() {
            vec!["konyok-msl"]
        } else {
            Vec::new()
        }
    }

    fn launch_baseline(&self, name: &str, i: u64) -> Result<CubeTensor> {
        if name != "konyok-msl" || !self.msl {
            return Err(Error::Unsupported(format!("kq GEMV baseline {name}")));
        }
        let w = &self.w[i as usize % self.w.len()];
        let out = kernel_output(
            self.xt.client.clone(),
            self.xt.device.clone(),
            [self.tokens, self.rows].into(),
            DType::F32,
        );
        match self.fmt.hand() {
            Some(h) => super::kq_gemv_hand::gemv(
                &self.xt.client,
                h,
                &w.handle,
                &self.xt.handle,
                &out.handle,
                self.rows,
                self.k,
                self.tokens,
            )?,
            None => {
                return Err(Error::Unsupported(format!(
                    "kq GEMV baseline {name}: no hand kernel for {:?}",
                    self.fmt
                )));
            }
        }
        Ok(out)
    }

    fn work(&self) -> Work {
        Work {
            bytes: self.bytes.len() as f64,
            flops: 0.0,
        }
    }

    fn ggml_inputs(&self, i: u64) -> Option<(cubecl::server::Handle, cubecl::server::Handle)> {
        Some((
            self.w[i as usize % self.w.len()].handle.clone(),
            self.xt.handle.clone(),
        ))
    }
}

/// The f64 dot of the exact weights ([`dequant_row`]) and the activations, and `Σ|w·x|`.
pub fn gemv_reference(p: &GemvProblem) -> Reference {
    let (rows, k, tokens) = (p.rows, p.k, p.tokens);
    let rb = p.fmt.row_bytes(k);
    let mut r = Reference {
        exact: vec![0f64; tokens * rows],
        mag: vec![0f64; tokens * rows],
    };
    for row in 0..rows {
        let wd = dequant_row(p.fmt, &p.bytes[row * rb..(row + 1) * rb]);
        for t in 0..tokens {
            let (mut e, mut m) = (0f64, 0f64);
            for (c, &wv) in wd.iter().enumerate() {
                let v = wv * f64::from(p.x[t * k + c]);
                e += v;
                m += v.abs();
            }
            r.exact[t * rows + row] = e;
            r.mag[t * rows + row] = m;
        }
    }
    r
}

/// FNV-1a of this source file, computed at compile time: the bytes are hashed, not linked into
/// the binary (`konyok_kernel::tune::src_version_hashed`; release leak gate).
const SRC_FNV1A: u64 = konyok_kernel::tune::fnv1a(include_bytes!("kq_gemv_cube.rs"));

/// The on-disk tuning version of these kernels (`konyok_kernel::tune`, `KONYOK_TUNE_CACHE`): crate
/// version + a hash of this source file.
fn tune_version() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| konyok_kernel::tune::src_version_hashed(env!("CARGO_PKG_VERSION"), SRC_FNV1A))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cube::kq_gemv_hand;
    use crate::cube::tensor_ops;
    use burn::tensor::{Int, Tensor as BTensor, TensorData};
    use burn_cubecl::CubeBackend;
    use konyok_kernel::tune::{Ranking, with_ranking};

    /// A Metal device that runs MSL and reports its plane width (`metal()`).
    pub(crate) struct Dev {
        pub(crate) dev: burn::tensor::Device,
        pub(crate) client: cubecl::client::Client,
    }

    /// The Metal device, `None` (the test returns early) without one.
    pub(crate) fn metal() -> Option<Dev> {
        let dev = konyok_backend::open(&"metal:0".parse().ok()?).ok()?;
        let probe = BTensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
        let pc: CubeTensor = probe.try_into_primitive::<CubeBackend>().ok()?;
        if !tensor_ops::runs_msl(&pc.client) || plane_width(&pc.client).is_none() {
            return None;
        }
        Some(Dev {
            dev,
            client: pc.client,
        })
    }

    /// The knob table drives the tuner: 90 candidates per format (Q6_K: 60 before `lpb = 4`).
    #[test]
    fn candidates_come_from_the_declared_knobs() {
        for (fmt, n) in [
            (GemvFmt::Q8_0, 90),
            (GemvFmt::Q4K, 90),
            (GemvFmt::Q5K, 90),
            (GemvFmt::Q6K, 90),
        ] {
            let c = GemvCfg::candidates(fmt, 32, 1024);
            assert_eq!(c.len(), n, "{fmt:?}");
            assert!(c.contains(&GemvCfg::hand(fmt)));
        }
        assert_eq!(QGEMV_Q8_0_KERNEL.formats, &["q8_0"]);
        assert!(
            konyok_kernel::kernels()
                .iter()
                .any(|k| k.name == "qgemv_q6k" && k.bench == Some("gemv-kq/q6_K"))
        );
    }

    /// The default route: every format here (Q6_K since round 10); `KONYOK_KQ_CUBE` (the
    /// thread override here) wins over the default both ways.
    #[test]
    fn cube_gemv_default_route() {
        use super::super::kq_cube::{gemv_on, selected, with_selected};
        let on: Vec<bool> = [GemvFmt::Q8_0, GemvFmt::Q4K, GemvFmt::Q5K, GemvFmt::Q6K]
            .map(GemvFmt::cube_default)
            .to_vec();
        assert_eq!(on, [true, true, true, true]);
        if selected().is_none() {
            assert!(gemv_on(true) && !gemv_on(false));
        }
        assert!(with_selected(true, || gemv_on(false)));
        assert!(!with_selected(false, || gemv_on(true)));
    }

    /// Through the kernel plugin: `KONYOK_KQ_CUBE` routes `kq::run`'s Q8_0 / Q6_K decode here.
    #[test]
    fn kq_run_takes_the_cube_gemv_when_selected() {
        use crate::{QWeight, QuantRegistry};
        use konyok_core::SharedBytes;
        use konyok_ops::{KernelCtx, NumericsProfile};
        let Some(d) = metal() else { return };
        let mut rng = Rng(3);
        for (fmt, id) in [(GemvFmt::Q8_0, "q8_0"), (GemvFmt::Q6K, "q6_K")] {
            let Some(qf) = QuantRegistry::get(id) else {
                eprintln!("{id}: format plugin not linked into this test: skipped");
                continue;
            };
            let (rows, k, tokens) = (96usize, 1024usize, 2usize);
            let bytes = random_weight(&mut rng, fmt, rows, k);
            let w = QWeight {
                name: id.into(),
                format: qf,
                rows,
                cols: k,
                host: SharedBytes::from_vec(bytes.clone()),
                device: None,
                ternary: false,
            };
            let x: Vec<f32> = (0..tokens * k).map(|_| rng.unit()).collect();
            let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, k]), &d.dev);
            let ctx = KernelCtx {
                caps: konyok_backend::BackendCaps::default(),
                numerics: NumericsProfile::F32,
            };
            let before = launches();
            let got = super::super::kq_cube::with_selected(true, || {
                with_ranking(Ranking::First, || {
                    super::super::kq::run(&[&w], xt.clone(), &ctx)
                        .unwrap()
                        .remove(0)
                })
            });
            assert!(launches() > before, "{id}: the cube GEMV did not run");
            let got = got.into_data().try_into_vec_as::<f32>().unwrap();
            let wt: CubeTensor = super::super::upload_words(&bytes, &d.dev)
                .try_into_primitive::<CubeBackend>()
                .unwrap();
            let xc = konyok_kernel::upload_f32(&d.dev, x, tokens, k).unwrap();
            let out = kernel_output(
                d.client.clone(),
                xc.device.clone(),
                [tokens, rows].into(),
                DType::F32,
            );
            kq_gemv_hand::gemv(
                &d.client,
                fmt.hand().unwrap(),
                &wt.handle,
                &xc.handle,
                &out.handle,
                rows,
                k,
                tokens,
            )
            .unwrap();
            let want = konyok_kernel::read_f32(out).unwrap();
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-3, "{id}: {worst}");
        }
    }
}

#[cfg(test)]
#[path = "kq_gemv_cube_g4_tests.rs"]
mod gemma_tests;

#[cfg(test)]
#[path = "kq_gemv_cube_s8_tests.rs"]
mod s8_tests;

#[cfg(test)]
mod tune_version_tests {
    /// The compile-time hash gives the version string `src_version` gave over the source text,
    /// so tuner caches keyed by it stay valid.
    #[test]
    fn noleak_tune_version_equals_src_version() {
        let text = konyok_kernel::tune::src_version(
            env!("CARGO_PKG_VERSION"),
            include_str!("kq_gemv_cube.rs"),
        );
        assert_eq!(super::tune_version(), text);
    }
}
