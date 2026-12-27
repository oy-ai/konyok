// SPDX-License-Identifier: Apache-2.0

//! Portable mixture-of-experts kernels: ONE `#[cube]` source per kernel for Vulkan (SPIR-V), Metal
//! (MSL), CUDA and ROCm — the structure of [`super::moe`]'s hand-written MSL (llama.cpp's
//! `build_moe_ffn`: `soft_max` + `argsort` top-k, `mul_mv_id`, `mul_mm_id`), for runtimes where
//! that MSL does not run (Vulkan on RDNA: Strix Halo).
//!
//! * [`moe_route`]: softmax over the router logits → top-k (largest first, lowest id on ties) →
//!   the selected probabilities renormalised (sum clamped at 6.1e-5) and scaled. One cube per
//!   token, reductions through shared memory (no plane width assumed).
//! * [`moe_gemv`]: the decode GEMV over an expert bank (one `[n_expert·rows, cols]` buffer,
//!   expert-major), one grid layer per (token, slot). Modes: plain; fused up + gate + SwiGLU
//!   (two banks, `silu(G·x)·(U·x)`); down + combine (every slot of a token: `Σ_s w_s·D[e_s]·mid_s`,
//!   plus the gated shared expert's down GEMV `sigmoid(g)·Ds·smid`).
//!   A 32-lane group owns `rpc` rows and walks K in 16-value units (lane l: units l, l + 32, …);
//!   the lanes are summed by an xor butterfly over offsets 16..1, which stays inside an aligned
//!   32-lane segment of any plane of ≥ 32 lanes (RDNA wave32 / wave64, Apple 32, NVIDIA 32).
//! * [`moe_map`]: the expert grouping on the device (counts, starts, the grouped row order and its
//!   inverse), one cube per expert, scans through shared memory.
//! * [`moe_gemm_id`]: the prefill GEMM over the rows grouped by expert: the half `cmma` tile of
//!   [`super::universal::qgemm_cmma_h`] (Vulkan `KHR_cooperative_matrix` 16×16×16 on RDNA3,
//!   Metal `simdgroup_matrix`), one grid layer per expert (empty ones exit), the k-quant weight
//!   units dequantised to half in shared memory, activations read through the grouped row order
//!   (no gathered copy) and rounded to half; the fragments go through shared memory so the store
//!   is guarded by the expert's count.
//! * [`moe_swiglu`], [`moe_combine`]: elementwise SwiGLU on the grouped rows, and
//!   `out[t] = Σ_s w[t,s]·y[row(t,s)] (+ sigmoid(g[t])·sh[t])` in llama.cpp's order.
//!
//! Weights: Q4_K, Q5_K, Q6_K and Q8_0 (the `dq16` decoders below: the 16 values of one unit with
//! ggml's float expressions, `d1·q − m1` / `(d·sc)·q`), read as 32-bit words (Q6_K / Q8_0 blocks
//! are only 2-byte aligned: [`word_at_even`]).
//!
//! Numerics (`F32` / `TorchF32`): the GEMVs are f32 dots of the decoded weights and the f32
//! activations in a blocked order; the GEMM is the half class (operands in half, f32
//! accumulation), as the Metal GEMM-id and llama.cpp's `mul_mm_id`.

#![allow(clippy::manual_is_multiple_of)]

use super::kernels::{F4, f16_bits_to_f32, roundf_i32, word_at_even};
use crate::sk::moe_aux::moe_route;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::cmma::MatrixIdent;
use cubecl::prelude::*;
use half::f16;
use konyok_backend::{burn_cubecl, cubecl};

/// Weight format ids (comptime), equal to `KqFmt::id`.
pub const FMT_Q8: u32 = 0;
pub const FMT_Q4K: u32 = 1;
pub const FMT_Q5K: u32 = 2;
pub const FMT_Q6K: u32 = 3;
/// No weight (an unused comptime format slot).
pub const FMT_NONE: u32 = 255;

/// GEMV modes (comptime).
pub const MODE_PLAIN: u32 = 0;
pub const MODE_SWIGLU: u32 = 1;
pub const MODE_DOWN: u32 = 2;

/// Values per block of a format.
pub const fn qk_of(fmt: u32) -> usize {
    if fmt == FMT_Q8 { 32 } else { 256 }
}

/// Bytes per block of a format.
pub const fn bb_of(fmt: u32) -> usize {
    match fmt {
        FMT_Q8 => 34,
        FMT_Q4K => 144,
        FMT_Q5K => 176,
        FMT_Q6K => 210,
        _ => 0,
    }
}

/// Byte `i` (0..4) of `word`.
#[cube]
fn byte_of(word: u32, i: u32) -> u32 {
    (word >> (8 * i)) & 0xFF
}

/// Sign-extended byte.
#[cube]
fn sext8(b: u32) -> i32 {
    let v = b as i32;
    let mut out = v;
    if v > 127 {
        out = v - 256;
    }
    out
}

/// Raw words per 16-value unit of a format ([`ld16`] → [`dc16`]).
pub const RAW: usize = 12;

/// Loads the raw words of the 16 values `kb .. kb + 16` (`kb` a multiple of 16 inside the block)
/// of the block at byte `b` into `raw[o .. o + RAW]` (the global reads of [`dq16`], issued before
/// any arithmetic so a GEMM stage can prefetch them).
#[cube]
pub fn ld16(
    w: &Tensor<i32>,
    b: usize,
    kb: usize,
    raw: &mut Array<u32>,
    o: usize,
    #[comptime] fmt: u32,
) {
    if comptime![fmt == FMT_Q4K || fmt == FMT_Q5K] {
        raw[o] = u32::reinterpret(w[b / 4]);
        raw[o + 1] = u32::reinterpret(w[b / 4 + 1]);
        raw[o + 2] = u32::reinterpret(w[b / 4 + 2]);
        raw[o + 3] = u32::reinterpret(w[b / 4 + 3]);
        let qbase = comptime![if fmt == FMT_Q4K { 16usize } else { 48usize }];
        let qo = (b + qbase + 32 * (kb / 64) + (kb % 32)) / 4;
        #[unroll]
        for q in 0..4usize {
            raw[o + 4 + q] = u32::reinterpret(w[qo + q]);
        }
        if comptime![fmt == FMT_Q5K] {
            let ho = (b + 16 + (kb % 32)) / 4;
            #[unroll]
            for q in 0..4usize {
                raw[o + 8 + q] = u32::reinterpret(w[ho + q]);
            }
        }
    } else if comptime![fmt == FMT_Q6K] {
        let n = kb / 128;
        let qt = (kb % 128) / 32;
        let l = kb % 32;
        let qlo = b + 64 * n + l + (qt % 2) * 32;
        let qho = b + 128 + 32 * n + l;
        #[unroll]
        for q in 0..4usize {
            raw[o + q] = word_at_even(w, qlo + 4 * q);
            raw[o + 4 + q] = word_at_even(w, qho + 4 * q);
        }
        let so = b + 192 + 8 * n + l / 16 + 2 * qt;
        raw[o + 8] = byte_of(u32::reinterpret(w[so / 4]), (so % 4) as u32);
        let dw = u32::reinterpret(w[(b + 208) / 4]);
        raw[o + 9] = (dw >> (((b + 208) % 4) * 8) as u32) & 0xFFFF;
    } else {
        let dw = u32::reinterpret(w[b / 4]);
        raw[o] = (dw >> ((b % 4) * 8) as u32) & 0xFFFF;
        let qo = b + 2 + (kb % 32);
        #[unroll]
        for q in 0..4usize {
            raw[o + 1 + q] = word_at_even(w, qo + 4 * q);
        }
    }
}

/// Decodes [`ld16`]'s raw words (unit at `kb` of its block) into `v`, with ggml's
/// dequantisation expressions (`dequantize_row_q{4,5,6}_K`, `dequantize_row_q8_0`).
#[cube]
pub fn dc16(raw: &Array<u32>, o: usize, kb: usize, v: &mut Array<f32>, #[comptime] fmt: u32) {
    if comptime![fmt == FMT_Q4K || fmt == FMT_Q5K] {
        let w0 = raw[o];
        let d = f16_bits_to_f32(w0 & 0xFFFF);
        let dmin = f16_bits_to_f32(w0 >> 16);
        let j = (kb / 32) as u32;
        let jj = j % 4;
        let s0 = raw[o + 1];
        let s1 = raw[o + 2];
        let s2 = raw[o + 3];
        let mut sc = byte_of(s0, jj) & 63;
        let mut m = byte_of(s1, jj) & 63;
        if j >= 4 {
            let a = byte_of(s2, jj);
            sc = (a & 0xF) | ((byte_of(s0, jj) >> 6) << 4);
            m = (a >> 4) | ((byte_of(s1, jj) >> 6) << 4);
        }
        let d1 = d * f32::cast_from(sc);
        let m1 = dmin * f32::cast_from(m);
        let sh = (j % 2) * 4;
        #[unroll]
        for q in 0..4usize {
            let word = raw[o + 4 + q];
            if comptime![fmt == FMT_Q4K] {
                #[unroll]
                for e in 0..4u32 {
                    v[4 * q + e as usize] = d1 * f32::cast_from((word >> (8 * e + sh)) & 0xF) - m1;
                }
            } else {
                let hw = raw[o + 8 + q];
                #[unroll]
                for e in 0..4u32 {
                    let nib = (word >> (8 * e + sh)) & 0xF;
                    let hb = ((hw >> (8 * e + j)) & 1) << 4;
                    v[4 * q + e as usize] = d1 * f32::cast_from(nib | hb) - m1;
                }
            }
        }
    } else if comptime![fmt == FMT_Q6K] {
        let qt = (kb % 128) / 32;
        let shl = ((qt / 2) * 4) as u32;
        let shh = (2 * qt) as u32;
        let ds = f16_bits_to_f32(raw[o + 9]) * f32::cast_from(sext8(raw[o + 8]));
        #[unroll]
        for q in 0..4usize {
            let lw = raw[o + q];
            let hw = raw[o + 4 + q];
            #[unroll]
            for e in 0..4u32 {
                let lo = (lw >> (8 * e + shl)) & 0xF;
                let hi = ((hw >> (8 * e + shh)) & 3) << 4;
                v[4 * q + e as usize] = ds * f32::cast_from((lo | hi) as i32 - 32);
            }
        }
    } else {
        let d = f16_bits_to_f32(raw[o]);
        #[unroll]
        for q in 0..4usize {
            let word = raw[o + 1 + q];
            #[unroll]
            for e in 0..4u32 {
                v[4 * q + e as usize] = f32::cast_from(sext8(byte_of(word, e))) * d;
            }
        }
    }
}

/// The 16 values `kb .. kb + 16` (`kb` a multiple of 16 inside the block) of the block at byte
/// `b` into `v`: [`ld16`] then [`dc16`].
#[cube]
pub fn dq16(w: &Tensor<i32>, b: usize, kb: usize, v: &mut Array<f32>, #[comptime] fmt: u32) {
    let mut raw = Array::<u32>::new(RAW);
    ld16(w, b, kb, &mut raw, 0, fmt);
    dc16(&raw, 0, kb, v, fmt);
}

/// `Σ_i v_i·x_i` of one 16-value unit against the activations `x4[xo .. xo + 4]` (fma in order).
#[cube]
fn dot16x(v: &Array<f32>, x4: &Tensor<F4>, xo: usize) -> f32 {
    let mut s = 0.0f32;
    #[unroll]
    for q in 0..4usize {
        let xv = x4[xo + q];
        #[unroll]
        for e in 0..4usize {
            s = fma(v[4 * q + e], xv.extract(e), s);
        }
    }
    s
}

/// Sum over the 32 lanes of an aligned 32-lane segment of the plane (xor butterfly).
#[cube]
fn sum32(v: f32) -> f32 {
    let mut a = v;
    a += plane_shuffle_xor(a, 16u32);
    a += plane_shuffle_xor(a, 8u32);
    a += plane_shuffle_xor(a, 4u32);
    a += plane_shuffle_xor(a, 2u32);
    a += plane_shuffle_xor(a, 1u32);
    a
}

/// One lane's partial dot of row `row_byte` (`k` values of format `fmt`) with the activations at
/// `x4[xrow·k/4 ..]`: units `lane, lane + 32, …`.
#[cube]
fn lane_dot(
    w: &Tensor<i32>,
    row_byte: usize,
    x4: &Tensor<F4>,
    xrow: usize,
    k: usize,
    lane: usize,
    #[comptime] fmt: u32,
) -> f32 {
    let qk = comptime![qk_of(fmt)];
    let bb = comptime![bb_of(fmt)];
    let nu = k / 16;
    let k4 = k / 4;
    let mut v = Array::<f32>::new(16usize);
    let mut acc = 0.0f32;
    let mut u = lane;
    while u < nu {
        let k0 = 16 * u;
        dq16(w, row_byte + (k0 / qk) * bb, k0 % qk, &mut v, fmt);
        acc += dot16x(&v, x4, xrow * k4 + 4 * u);
        u += 32;
    }
    acc
}

/// Decode GEMV over expert banks (see the module docs). Cube: `groups` 32-lane groups, group g
/// owning rows `(CUBE_POS_X·groups + g)·rpc ..`; `CUBE_POS_Z` is the slot row z (plain, SwiGLU)
/// or the token t (down). Rows past `rows` read row `rows − 1` (every lane reaches the butterfly)
/// and write nothing.
///
/// * plain: `out[z·rows + r] = W[ids[z]]_r · x[z / xdiv]`;
/// * SwiGLU: `out[z·rows + r] = silu(G[ids[z]]_r · x) · (W[ids[z]]_r · x)`, x = `x[z / xdiv]`;
/// * down: `out[t·rows + r] = Σ_{s < nslot} wts[t·nslot + s]·(W[ids[..]]_r · x[t·nslot + s])
///   (+ sigmoid(gl[t])·(Ws_r · sx[t]))`.
#[konyok_kernel::konyok_kernel(
    problem = MoeGemvProblem,
    reference = moe_gemv_reference,
    tol = order(1.0),
    formats = [q8_0, q4_K, q5_K, q6_K],
    shapes = [(1, 256, 1), (5, 512, 1), (64, 1024, 2), (33, 2048, 3)],
    knobs(groups = [1, 2, 4, 8], rpc = [1, 2, 4]),
    bench = "moe-gemv",
    bench_shapes = [
        ("qwen36-a3b.expert_up", 512, 2048, 1),
        ("qwen36-a3b.expert_down", 2048, 512, 1),
    ],
)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemv(
    w: &Tensor<i32>,
    wg: &Tensor<i32>,
    ws: &Tensor<i32>,
    x4: &Tensor<F4>,
    sx4: &Tensor<F4>,
    ids: &Tensor<i32>,
    wts: &Tensor<f32>,
    gl: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    rb: u32,
    stride: u32,
    rbg: u32,
    strideg: u32,
    xdiv: u32,
    nslot: u32,
    ks: u32,
    rbs: u32,
    #[comptime] fmt: u32,
    #[comptime] fmtg: u32,
    #[comptime] fmts: u32,
    #[comptime] mode: u32,
    #[comptime] rpc: usize,
    #[comptime] groups: usize,
    #[comptime] su: usize,
) {
    let tid = UNIT_POS as usize;
    let lane = tid % 32;
    let g = tid / 32;
    let rows = rows as usize;
    let k = k as usize;
    let r0 = (CUBE_POS_X as usize * groups + g) * rpc;
    let z = CUBE_POS_Z as usize;
    let mut acc = Array::<f32>::new(rpc);
    let mut accg = Array::<f32>::new(rpc);
    #[unroll]
    for rr in 0..rpc {
        acc[rr] = 0.0f32;
        accg[rr] = 0.0f32;
    }
    if comptime![mode == MODE_DOWN && su > 1] {
        let ns = nslot as usize;
        let qk = comptime![qk_of(fmt)];
        let bb = comptime![bb_of(fmt)];
        let k0 = 16 * lane;
        let mut raws = Array::<u32>::new(comptime![su * rpc * RAW]);
        let mut wv = Array::<f32>::new(su);
        let mut zv = Array::<usize>::new(su);
        let mut v = Array::<f32>::new(16usize);
        let mut s0 = 0usize;
        while s0 < ns {
            #[unroll]
            for u in 0..su {
                let zs = z * ns + s0 + u;
                let e = ids[zs] as usize;
                wv[u] = wts[zs];
                zv[u] = zs;
                #[unroll]
                for rr in 0..rpc {
                    let mut r = r0 + rr;
                    if r >= rows {
                        r = rows - 1;
                    }
                    ld16(
                        w,
                        e * stride as usize + r * rb as usize + (k0 / qk) * bb,
                        k0 % qk,
                        &mut raws,
                        comptime![(u * rpc + rr) * RAW],
                        fmt,
                    );
                }
            }
            #[unroll]
            for u in 0..su {
                #[unroll]
                for rr in 0..rpc {
                    dc16(&raws, comptime![(u * rpc + rr) * RAW], k0 % qk, &mut v, fmt);
                    let d = 0.0f32 + dot16x(&v, x4, zv[u] * (k / 4) + 4 * lane);
                    acc[rr] = fma(wv[u], d, acc[rr]);
                }
            }
            s0 += su;
        }
        if comptime![fmts != FMT_NONE] {
            let gv = gl[z];
            let gs = 1.0f32 / (1.0f32 + (-gv).exp());
            #[unroll]
            for rr in 0..rpc {
                let mut r = r0 + rr;
                if r >= rows {
                    r = rows - 1;
                }
                let d = lane_dot(ws, r * rbs as usize, sx4, z, ks as usize, lane, fmts);
                accg[rr] = fma(gs, d, accg[rr]);
            }
        }
    } else if comptime![mode == MODE_DOWN] {
        let ns = nslot as usize;
        for s in 0..ns {
            let zs = z * ns + s;
            let e = ids[zs] as usize;
            let ww = wts[zs];
            #[unroll]
            for rr in 0..rpc {
                let mut r = r0 + rr;
                if r >= rows {
                    r = rows - 1;
                }
                let d = lane_dot(
                    w,
                    e * stride as usize + r * rb as usize,
                    x4,
                    zs,
                    k,
                    lane,
                    fmt,
                );
                acc[rr] = fma(ww, d, acc[rr]);
            }
        }
        if comptime![fmts != FMT_NONE] {
            let gv = gl[z];
            let gs = 1.0f32 / (1.0f32 + (-gv).exp());
            #[unroll]
            for rr in 0..rpc {
                let mut r = r0 + rr;
                if r >= rows {
                    r = rows - 1;
                }
                let d = lane_dot(ws, r * rbs as usize, sx4, z, ks as usize, lane, fmts);
                accg[rr] = fma(gs, d, accg[rr]);
            }
        }
    } else {
        let e = ids[z] as usize;
        let xrow = z / xdiv as usize;
        #[unroll]
        for rr in 0..rpc {
            let mut r = r0 + rr;
            if r >= rows {
                r = rows - 1;
            }
            acc[rr] = lane_dot(
                w,
                e * stride as usize + r * rb as usize,
                x4,
                xrow,
                k,
                lane,
                fmt,
            );
            if comptime![mode == MODE_SWIGLU] {
                accg[rr] = lane_dot(
                    wg,
                    e * strideg as usize + r * rbg as usize,
                    x4,
                    xrow,
                    k,
                    lane,
                    fmtg,
                );
            }
        }
    }
    #[unroll]
    for rr in 0..rpc {
        let a = sum32(acc[rr]);
        let mut o = a;
        if comptime![mode == MODE_SWIGLU] {
            let gv = sum32(accg[rr]);
            o = gv / (1.0f32 + (-gv).exp()) * a;
        }
        if comptime![mode == MODE_DOWN && fmts != FMT_NONE] {
            o = a + sum32(accg[rr]);
        }
        let r = r0 + rr;
        if lane == 0 && r < rows {
            out[z * rows + r] = o;
        }
    }
}

/// [`moe_gemv`]'s down + combine mode with the slots in parallel: one cube of `ns` 32-lane groups
/// per (`rpc` rows, token), group `s` computes slot `s`'s lane partials ([`lane_dot`]) of the rows
/// (group 1 also the shared expert's), parked in shared memory; group 0 then folds them in slot
/// order exactly as [`moe_gemv`] does (`acc = fma(w_s, d_s, acc)` per lane, the butterfly, `+` the
/// gated shared row), so the outputs are bit-identical while every slot's weight loads are in
/// flight at once (the serial walk over the slots was latency-bound).
#[allow(clippy::assign_op_pattern, clippy::collapsible_if)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemv_down_ps(
    w: &Tensor<i32>,
    ws: &Tensor<i32>,
    x4: &Tensor<F4>,
    sx4: &Tensor<F4>,
    ids: &Tensor<i32>,
    wts: &Tensor<f32>,
    gl: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    rb: u32,
    stride: u32,
    ks: u32,
    rbs: u32,
    #[comptime] fmt: u32,
    #[comptime] fmts: u32,
    #[comptime] rpc: usize,
    #[comptime] ns: usize,
) {
    let tid = UNIT_POS as usize;
    let lane = tid % 32;
    let s = tid / 32;
    let rows = rows as usize;
    let r0 = CUBE_POS_X as usize * rpc;
    let z = CUBE_POS_Z as usize;
    let mut part = Shared::<[f32]>::new_slice(comptime![ns * rpc * 32]);
    let mut spart = Shared::<[f32]>::new_slice(comptime![rpc * 32]);
    let zs = z * ns + s;
    let e = ids[zs] as usize;
    #[unroll]
    for rr in 0..rpc {
        let mut r = r0 + rr;
        if r >= rows {
            r = rows - 1;
        }
        part[(s * rpc + rr) * 32 + lane] = lane_dot(
            w,
            e * stride as usize + r * rb as usize,
            x4,
            zs,
            k as usize,
            lane,
            fmt,
        );
    }
    if comptime![fmts != FMT_NONE] {
        if s == comptime![if ns > 1 { 1usize } else { 0usize }] {
            #[unroll]
            for rr in 0..rpc {
                let mut r = r0 + rr;
                if r >= rows {
                    r = rows - 1;
                }
                spart[rr * 32 + lane] =
                    lane_dot(ws, r * rbs as usize, sx4, z, ks as usize, lane, fmts);
            }
        }
    }
    sync_cube();
    if s == 0 {
        #[unroll]
        for rr in 0..rpc {
            let mut acc = 0.0f32;
            #[unroll]
            for s2 in 0..ns {
                acc = fma(wts[z * ns + s2], part[(s2 * rpc + rr) * 32 + lane], acc);
            }
            let mut o = sum32(acc);
            if comptime![fmts != FMT_NONE] {
                let gv = gl[z];
                let gs = 1.0f32 / (1.0f32 + (-gv).exp());
                let accg = fma(gs, spart[rr * 32 + lane], 0.0f32);
                o = o + sum32(accg);
            }
            let r = r0 + rr;
            if lane == 0 && r < rows {
                out[z * rows + r] = o;
            }
        }
    }
}

/// Expert grouping (see the module docs): cube e (of `units` threads, a power of two) counts the
/// slot rows routed to experts below e and to e, then writes e's rows in z order:
/// `tab[3e..3e+3] = (e, start, count)`, `xrows[p] = z / k`, `inv[z] = p`.
#[cube(launch_unchecked)]
pub fn moe_map(
    ids: &Tensor<i32>,
    xrows: &mut Tensor<i32>,
    inv: &mut Tensor<i32>,
    tab: &mut Tensor<i32>,
    nz: u32,
    k: u32,
    #[comptime] units: usize,
) {
    let e = CUBE_POS as i32;
    let tid = UNIT_POS as usize;
    let nz = nz as usize;
    let per = nz.div_ceil(units);
    let mut z0 = tid * per;
    if z0 > nz {
        z0 = nz;
    }
    let mut z1 = z0 + per;
    if z1 > nz {
        z1 = nz;
    }
    let mut less = 0u32;
    let mut eq = 0u32;
    for z in z0..z1 {
        let v = ids[z];
        if v < e {
            less += 1;
        }
        if v == e {
            eq += 1;
        }
    }
    let mut sl = Shared::<[u32]>::new_slice(units);
    let mut se = Shared::<[u32]>::new_slice(units);
    sl[tid] = less;
    se[tid] = eq;
    sync_cube();
    #[unroll]
    for lv in 0..comptime![units.trailing_zeros() as usize] {
        let off = comptime![1usize << lv];
        let mut a = se[tid];
        if tid >= off {
            a += se[tid - off];
        }
        let mut b = 0u32;
        if tid % (2 * off) == 0 && tid + off < units {
            b = sl[tid + off];
        }
        sync_cube();
        se[tid] = a;
        let c = sl[tid] + b;
        sl[tid] = c;
        sync_cube();
    }
    let start = sl[0];
    let cnt = se[units - 1];
    let before = se[tid] - eq;
    if tid == 0 {
        let b = 3 * e as usize;
        tab[b] = e;
        tab[b + 1] = start as i32;
        tab[b + 2] = cnt as i32;
    }
    let mut p = (start + before) as usize;
    for z in z0..z1 {
        if ids[z] == e {
            xrows[p] = (z / k as usize) as i32;
            inv[z] = p as i32;
            p += 1;
        }
    }
}

/// `out[i] = silu(g[i])·u[i]` (`n` values).
#[cube(launch_unchecked)]
pub fn moe_swiglu(g: &Tensor<f32>, u: &Tensor<f32>, out: &mut Tensor<f32>, n: u32) {
    let i =
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM as usize + UNIT_POS as usize;
    if i < n as usize {
        let gv = g[i];
        out[i] = gv / (1.0f32 + (-gv).exp()) * u[i];
    }
}

/// `out[t·E + i] = Σ_s w[t·k + s]·y[row(t, s)·E + i] (+ sigmoid(g[t])·sh[t·E + i])`, `row(t, s)`
/// = `inv[t·k + s]` (`gathered`) or `t·k + s`; the slots summed in order, then the shared expert
/// added. Grid: (⌈E / units⌉, T).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_combine(
    y: &Tensor<f32>,
    inv: &Tensor<i32>,
    w: &Tensor<f32>,
    sh: &Tensor<f32>,
    g: &Tensor<f32>,
    out: &mut Tensor<f32>,
    width: u32,
    k: u32,
    #[comptime] gathered: bool,
    #[comptime] shared: bool,
) {
    let t = CUBE_POS_Y as usize;
    let i = CUBE_POS_X as usize * CUBE_DIM as usize + UNIT_POS as usize;
    let ew = width as usize;
    let kk = k as usize;
    if i < ew {
        let mut acc = 0.0f32;
        for s in 0..kk {
            let z = t * kk + s;
            let mut row = z;
            if comptime![gathered] {
                row = inv[z] as usize;
            }
            let v = y[row * ew + i] * w[z];
            if s == 0 {
                acc = v;
            } else {
                acc += v;
            }
        }
        if comptime![shared] {
            let gs = 1.0f32 / (1.0f32 + (-g[t]).exp());
            acc += sh[t * ew + i] * gs;
        }
        out[t * ew + i] = acc;
    }
}

/// `tstart[0] = 0`, `tstart[i + 1] = Σ_{j ≤ i} ⌈tab[3j + 2] / tile⌉` for `i < n` (one cube of
/// `units` ≥ n threads, a power of two).
#[cube(launch_unchecked)]
pub fn moe_tiles(
    tab: &Tensor<i32>,
    tstart: &mut Tensor<i32>,
    tmap: &mut Tensor<i32>,
    n: u32,
    tile: u32,
    #[comptime] units: usize,
) {
    let tid = UNIT_POS as usize;
    let mut sc = Shared::<[u32]>::new_slice(units);
    let mut c = 0u32;
    if tid < n as usize {
        c = (tab[3 * tid + 2] as u32).div_ceil(tile);
    }
    sc[tid] = c;
    sync_cube();
    #[unroll]
    for lv in 0..comptime![units.trailing_zeros() as usize] {
        let off = comptime![1usize << lv];
        let mut a = sc[tid];
        if tid >= off {
            a += sc[tid - off];
        }
        sync_cube();
        sc[tid] = a;
        sync_cube();
    }
    if tid < n as usize {
        tstart[tid + 1] = sc[tid] as i32;
        let end = sc[tid] as usize;
        for j in (end - c as usize)..end {
            tmap[j] = tid as i32;
        }
    }
    if tid == 0 {
        tstart[0] = 0;
    }
}

/// [`moe_gemm_id`]'s global reads of K stage `c` into registers: the raw words of the thread's
/// weight units ([`ld16`]; rows past `rows` skipped) and its activation vectors (zeros past the
/// expert's count).
#[cube]
#[allow(clippy::too_many_arguments)]
fn gemm_ld(
    w: &Tensor<i32>,
    x4: &Tensor<F4>,
    xrows: &Tensor<i32>,
    raw: &mut Array<u32>,
    areg: &mut Array<F4>,
    wbase: usize,
    rb: usize,
    r0: usize,
    rows: usize,
    start: usize,
    t0: usize,
    cnt: usize,
    k4: usize,
    c: usize,
    tid: usize,
    #[comptime] fmt: u32,
    #[comptime] gather: bool,
    #[comptime] ks: usize,
    #[comptime] units: usize,
    #[comptime] wu: usize,
    #[comptime] av: usize,
) {
    let upr = comptime![ks / 16];
    let vpr = comptime![ks / 4];
    let qk = comptime![qk_of(fmt)];
    let bb = comptime![bb_of(fmt)];
    #[unroll]
    for i in 0..wu {
        let uu = tid + units * i;
        let r = r0 + uu / upr;
        let kpos = c * ks + 16 * (uu % upr);
        if r < rows {
            ld16(
                w,
                wbase + r * rb + (kpos / qk) * bb,
                kpos % qk,
                raw,
                i * RAW,
                fmt,
            );
        }
    }
    #[unroll]
    for i in 0..av {
        let vv = tid + units * i;
        let tt = t0 + vv / vpr;
        let mut xv = F4::new(0.0f32);
        if tt < cnt {
            let mut src = start + tt;
            if comptime![gather] {
                src = xrows[start + tt] as usize;
            }
            xv = x4[src * k4 + c * vpr + vv % vpr];
        }
        areg[i] = xv;
    }
}

/// Prefill GEMM over grouped rows (see the module docs). Grid: (token tiles, row tiles) over the
/// experts' token tiles back to back (`tstart`: [`moe_tiles`]'s exclusive scan of ⌈count / T⌉, so
/// no cube is spent on an empty expert); cube (X, Y) computes one tile of T tokens × rows
/// `Y·R .. Y·R + R`: `out[(start + t)·rows + r] = W[e]_r · x[src(start + t)]` with `src(i)` =
/// `xrows[i]` (`gather`) or `i`. Tile geometry as [`super::universal::qgemm_cmma_h`]: `pt × pr`
/// virtual planes of `bt × br` fragments, `vpp` per real plane.
///
/// Launched unchecked: `k % ks == 0`, `rows % n == 0`, `R·ks/16` and `T·ks/4` multiples of
/// `units`; the weight units dequantised by [`dq16`] lie inside a block (`ks % 16 == 0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_id(
    w: &Tensor<i32>,
    x4: &Tensor<F4>,
    xrows: &Tensor<i32>,
    tab: &Tensor<i32>,
    tstart: &Tensor<i32>,
    tmap: &Tensor<i32>,
    out: &mut Tensor<f32>,
    n_active: u32,
    rows: u32,
    k: u32,
    rb: u32,
    stride: u32,
    #[comptime] fmt: u32,
    #[comptime] gather: bool,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] kf: usize,
    #[comptime] bt: usize,
    #[comptime] br: usize,
    #[comptime] pt: usize,
    #[comptime] pr: usize,
    #[comptime] ks: usize,
    #[comptime] units: usize,
    #[comptime] vpp: usize,
    #[comptime] direct: bool,
) {
    let tile_t = comptime![m * bt * pt];
    let tile_r = comptime![n * br * pr];
    let np = comptime![pt * pr];
    let sk = comptime![ks + 8];
    let wu = comptime![tile_r * ks / 16 / units];
    let av = comptime![tile_t * ks / 4 / units];
    let upr = comptime![ks / 16];
    let vpr = comptime![ks / 4];
    let nacc = comptime![vpp * bt * br];
    let qk = comptime![qk_of(fmt)];
    let tile = (CUBE_POS_Z * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tile >= tstart[n_active as usize] as usize {
        terminate!();
    }
    let zz = tmap[tile] as usize;
    let ex = tab[3 * zz] as usize;
    let start = tab[3 * zz + 1] as usize;
    let cnt = tab[3 * zz + 2] as usize;
    let tid = UNIT_POS as usize;
    let pdim = PLANE_DIM as usize;
    let pid = tid / pdim;
    let npl = units / pdim;
    let r0 = CUBE_POS_Y as usize * tile_r;
    let rows = rows as usize;
    let k = k as usize;
    let rb = rb as usize;
    let wbase = ex * stride as usize;
    let k4 = k / 4;
    let nk = k / ks;
    let mut wsm = Shared::<[f16]>::new_slice(comptime![tile_r * (ks + 8)]);
    let mut asm = Shared::<[f16]>::new_slice(comptime![tile_t * (ks + 8)]);
    let mut osm = Shared::<[f32]>::new_slice(comptime![if direct { 4 } else { tile_t * tile_r }]);
    let mut v = Array::<f32>::new(16usize);
    let mut raw = Array::<u32>::new(comptime![wu * RAW]);
    let mut areg = Array::<F4>::new(av);
    let mut t0 = (tile - tstart[zz] as usize) * tile_t;
    while t0 < cnt {
        let mut acc = Sequence::<cmma::Matrix<f32>>::new();
        #[unroll]
        for _q in 0..nacc {
            acc.push(cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                m,
                n,
                kf,
                cmma::MatrixLayout::Undefined,
                0.0f32,
            ));
        }
        gemm_ld(
            w, x4, xrows, &mut raw, &mut areg, wbase, rb, r0, rows, start, t0, cnt, k4, 0, tid,
            fmt, gather, ks, units, wu, av,
        );
        for c in 0..nk {
            #[unroll]
            for i in 0..wu {
                let uu = tid + units * i;
                let r = r0 + uu / upr;
                let kpos = c * ks + 16 * (uu % upr);
                let off = (uu / upr) * sk + 16 * (uu % upr);
                if r < rows {
                    dc16(&raw, i * RAW, kpos % qk, &mut v, fmt);
                    #[unroll]
                    for e in 0..16usize {
                        wsm[off + e] = f16::cast_from(v[e]);
                    }
                } else {
                    #[unroll]
                    for e in 0..16usize {
                        wsm[off + e] = f16::cast_from(0.0f32);
                    }
                }
            }
            #[unroll]
            for i in 0..av {
                let vv = tid + units * i;
                let off = (vv / vpr) * sk + 4 * (vv % vpr);
                let xv = areg[i];
                #[unroll]
                for e in 0..4usize {
                    asm[off + e] = f16::cast_from(xv.extract(e));
                }
            }
            sync_cube();
            if c + 1 < nk {
                gemm_ld(
                    w,
                    x4,
                    xrows,
                    &mut raw,
                    &mut areg,
                    wbase,
                    rb,
                    r0,
                    rows,
                    start,
                    t0,
                    cnt,
                    k4,
                    c + 1,
                    tid,
                    fmt,
                    gather,
                    ks,
                    units,
                    wu,
                    av,
                );
            }
            #[unroll]
            for kk in 0..comptime![ks / kf] {
                #[unroll]
                for vq in 0..vpp {
                    let vp = pid + npl * vq;
                    if vp < np {
                        let pbt = vp / pr;
                        let pbr = vp % pr;
                        let mut fb = Sequence::<cmma::Matrix<f16>>::new();
                        #[unroll]
                        for j in 0..br {
                            // SAFETY: loaded from shared memory right below, before any use.
                            let mut b = unsafe {
                                cmma::Matrix::<f16>::uninitialized(
                                    MatrixIdent::B,
                                    m,
                                    n,
                                    kf,
                                    cmma::MatrixLayout::ColMajor,
                                )
                            };
                            let offb = (pbr * br + j) * n * sk + kk * kf;
                            cmma::load(
                                &mut b,
                                wsm.slice(offb, offb + (n - 1) * sk + kf),
                                sk as u32,
                            );
                            fb.push(b);
                        }
                        #[unroll]
                        for i in 0..bt {
                            // SAFETY: loaded from shared memory right below, before any use.
                            let mut a = unsafe {
                                cmma::Matrix::<f16>::uninitialized(
                                    MatrixIdent::A,
                                    m,
                                    n,
                                    kf,
                                    cmma::MatrixLayout::RowMajor,
                                )
                            };
                            let offa = (pbt * bt + i) * m * sk + kk * kf;
                            cmma::load(
                                &mut a,
                                asm.slice(offa, offa + (m - 1) * sk + kf),
                                sk as u32,
                            );
                            #[unroll]
                            for j in 0..br {
                                let q = comptime![vq * bt * br + i * br + j];
                                cmma::execute::<f16, f16, f32, f32, cmma::Plane>(
                                    &a,
                                    fb.index(j),
                                    acc.index(q),
                                    acc.index(q),
                                );
                            }
                        }
                    }
                }
            }
            sync_cube();
        }
        if comptime![direct] {
            #[unroll]
            for vq in 0..vpp {
                let vp = pid + npl * vq;
                if vp < np {
                    let pbt = vp / pr;
                    let pbr = vp % pr;
                    #[unroll]
                    for i in 0..bt {
                        #[unroll]
                        for j in 0..br {
                            let q = comptime![vq * bt * br + i * br + j];
                            let tt = start + t0 + (pbt * bt + i) * m;
                            let r = r0 + (pbr * br + j) * n;
                            if r < rows {
                                let off = tt * rows + r;
                                cmma::store(
                                    out.slice_mut(off, off + (m - 1) * rows + n),
                                    acc.index(q),
                                    rows as u32,
                                    cmma::MatrixLayout::RowMajor,
                                );
                            }
                        }
                    }
                }
            }
        } else {
            #[unroll]
            for vq in 0..vpp {
                let vp = pid + npl * vq;
                if vp < np {
                    let pbt = vp / pr;
                    let pbr = vp % pr;
                    #[unroll]
                    for i in 0..bt {
                        #[unroll]
                        for j in 0..br {
                            let q = comptime![vq * bt * br + i * br + j];
                            let off = (pbt * bt + i) * m * tile_r + (pbr * br + j) * n;
                            cmma::store(
                                osm.slice_mut(off, off + (m - 1) * tile_r + n),
                                acc.index(q),
                                tile_r as u32,
                                cmma::MatrixLayout::RowMajor,
                            );
                        }
                    }
                }
            }
            sync_cube();
            let mut idx = tid;
            while idx < tile_t * tile_r {
                let tt = t0 + idx / tile_r;
                let r = r0 + idx % tile_r;
                if tt < cnt && r < rows {
                    out[(start + tt) * rows + r] = osm[idx];
                }
                idx += units;
            }
            sync_cube();
        }
        t0 = cnt;
    }
}

/// Four packed int8×4 words (one 16-value unit) per 128-bit load / shared-memory access.
pub type I4 = Vector<i32, Const<4>>;

/// Q8_1 activations (llama.cpp's `quantize_q8_1`): per 32-value block `d = amax / 127`,
/// `q = roundf(x / d)`, `s = d·Σq`; `xq[8i + w]` holds values `4w .. 4w + 4` of block i as int8
/// (value 4w + e in byte e), `xs[2i] = d`, `xs[2i + 1] = s`. With `swiglu` the values are
/// `silu(g)·u` ([`moe_swiglu`]'s expression) of `g4` and `x4` = u. One unit per block.
#[allow(clippy::assign_op_pattern)]
#[cube(launch_unchecked)]
pub fn moe_q8_act(
    x4: &Tensor<F4>,
    g4: &Tensor<F4>,
    xq: &mut Tensor<i32>,
    xs: &mut Tensor<f32>,
    nblk: u32,
    #[comptime] swiglu: bool,
) {
    let i =
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM as usize + UNIT_POS as usize;
    if i < nblk as usize {
        let mut v = Array::<f32>::new(32usize);
        let mut amax = 0.0f32;
        #[unroll]
        for q in 0..8usize {
            let xv = x4[8 * i + q];
            let mut gv = F4::new(0.0f32);
            if comptime![swiglu] {
                gv = g4[8 * i + q];
            }
            #[unroll]
            for e in 0..4usize {
                let mut a = xv.extract(e);
                if comptime![swiglu] {
                    let g = gv.extract(e);
                    a = g / (1.0f32 + (-g).exp()) * a;
                }
                v[4 * q + e] = a;
                let m = f32::abs(a);
                if m > amax {
                    amax = m;
                }
            }
        }
        let d = amax / 127.0f32;
        let mut sum = 0i32;
        #[unroll]
        for q in 0..8usize {
            let mut word = 0u32;
            #[unroll]
            for e in 0..4usize {
                let mut qi = 0i32;
                if amax != 0.0 {
                    qi = roundf_i32(v[4 * q + e] / d);
                }
                sum += qi;
                word |= (u32::reinterpret(qi) & 0xFF) << (8 * e as u32);
            }
            xq[8 * i + q] = i32::reinterpret(word);
        }
        xs[2 * i] = d;
        xs[2 * i + 1] = d * f32::cast_from(sum);
    }
}

/// [`ld16`]'s raw words of one 16-value unit (at `kb` of its block) as four words of int8 codes
/// (value 4q + e in byte e of `qv[q]`) and the unit's scale `sm[0]` and min `sm[1]`, so that
/// value = `sm[0]·code − sm[1]` with ggml's scale expressions (Q4_K / Q5_K: codes 0..15 / 0..31,
/// `d·sc`, `dmin·m`; Q6_K: code − 32 as a signed byte, `d·sc`; Q8_0: the bytes, `d`).
#[cube]
fn ci16(
    raw: &Array<u32>,
    kb: usize,
    qv: &mut Array<u32>,
    sm: &mut Array<f32>,
    #[comptime] fmt: u32,
) {
    if comptime![fmt == FMT_Q4K || fmt == FMT_Q5K] {
        let w0 = raw[0];
        let d = f16_bits_to_f32(w0 & 0xFFFF);
        let dmin = f16_bits_to_f32(w0 >> 16);
        let j = (kb / 32) as u32;
        let jj = j % 4;
        let s0 = raw[1];
        let s1 = raw[2];
        let s2 = raw[3];
        let mut sc = byte_of(s0, jj) & 63;
        let mut m = byte_of(s1, jj) & 63;
        if j >= 4 {
            let a = byte_of(s2, jj);
            sc = (a & 0xF) | ((byte_of(s0, jj) >> 6) << 4);
            m = (a >> 4) | ((byte_of(s1, jj) >> 6) << 4);
        }
        sm[0] = d * f32::cast_from(sc);
        sm[1] = dmin * f32::cast_from(m);
        let sh = (j % 2) * 4;
        #[unroll]
        for q in 0..4usize {
            let mut b = (raw[4 + q] >> sh) & 0x0F0F0F0F;
            if comptime![fmt == FMT_Q5K] {
                b |= ((raw[8 + q] >> j) & 0x01010101) << 4;
            }
            qv[q] = b;
        }
    } else if comptime![fmt == FMT_Q6K] {
        let qt = (kb % 128) / 32;
        let shl = ((qt / 2) * 4) as u32;
        let shh = (2 * qt) as u32;
        sm[0] = f16_bits_to_f32(raw[9]) * f32::cast_from(sext8(raw[8]));
        sm[1] = 0.0f32;
        #[unroll]
        for q in 0..4usize {
            let lo = (raw[q] >> shl) & 0x0F0F0F0F;
            let hi = ((raw[4 + q] >> shh) & 0x03030303) << 4;
            let v = lo | hi;
            let m = 0x20202020 ^ (v & 0x20202020);
            qv[q] = (v ^ 0x20202020) | (m << 1) | (m << 2);
        }
    } else {
        sm[0] = f16_bits_to_f32(raw[0]);
        sm[1] = 0.0f32;
        #[unroll]
        for q in 0..4usize {
            qv[q] = raw[1 + q];
        }
    }
}

/// [`moe_gemm_q8`]'s global reads of K stage `c` into registers: the raw words of the unit's
/// weight units ([`ld16`], rows past `rows` skipped) and its activation code vectors (zeros past
/// the expert's count).
#[cube]
#[allow(clippy::too_many_arguments)]
fn q8_ld(
    w: &Tensor<i32>,
    xq: &Tensor<I4>,
    xrows: &Tensor<i32>,
    raw: &mut Array<u32>,
    areg: &mut Array<I4>,
    wbase: usize,
    rb: usize,
    r0: usize,
    rows: usize,
    start: usize,
    t0: usize,
    cnt: usize,
    kua: usize,
    c: usize,
    tid: usize,
    #[comptime] fmt: u32,
    #[comptime] gather: bool,
    #[comptime] ks: usize,
    #[comptime] units: usize,
    #[comptime] wtot: usize,
    #[comptime] atot: usize,
) {
    let nu = comptime![ks / 16];
    let qk = comptime![qk_of(fmt)];
    let bb = comptime![bb_of(fmt)];
    #[unroll]
    for i in 0..comptime![wtot.div_ceil(units)] {
        let uu = tid + units * i;
        if uu < wtot {
            let r = r0 + uu / nu;
            if r < rows {
                let kpos = c * ks + 16 * (uu % nu);
                ld16(
                    w,
                    wbase + r * rb + (kpos / qk) * bb,
                    kpos % qk,
                    raw,
                    i * RAW,
                    fmt,
                );
            }
        }
    }
    #[unroll]
    for i in 0..comptime![atot.div_ceil(units)] {
        let vv = tid + units * i;
        let tt = t0 + vv / nu;
        let mut word = I4::new(0i32);
        if vv < atot && tt < cnt {
            let mut src = start + tt;
            if comptime![gather] {
                src = xrows[start + tt] as usize;
            }
            word = xq[src * kua + c * nu + vv % nu];
        }
        areg[i] = word;
    }
}

/// 128-bit staging of one K stage for Q4_K / Q5_K with `ks == 128` and two units per row
/// (`tile_r · 2 == units`): unit `tid` owns row `r0 + tid / 2` and the 64 values `64·(tid % 2) ..`
/// of the stage (one 32-byte `qs` pair of sub-blocks): the block header (d, dmin, scales: one
/// vector, read once per pair instead of once per 16 values), the two `qs` vectors and for Q5_K
/// the two `qh` vectors, i.e. 3 / 5 vector loads instead of 32 / 48 scalar ones.
#[cube]
#[allow(clippy::too_many_arguments)]
fn q8_ldv(
    w4: &Tensor<I4>,
    w4b: &Tensor<I4>,
    rv: &mut Array<I4>,
    wbase: usize,
    rb: usize,
    r0: usize,
    rows: usize,
    c: usize,
    tid: usize,
    #[comptime] fmt: u32,
    #[comptime] pair: bool,
    #[comptime] half: usize,
) {
    let rl = tid / 2;
    let mut r = r0 + rl;
    if comptime![pair] {
        r = r0 + rl % half;
    }
    if r < rows {
        let kpos = c * 128;
        let b = (wbase + r * rb + (kpos / 256) * comptime![bb_of(fmt)]) / 16;
        let p = (kpos % 256) / 64 + tid % 2;
        if comptime![pair] {
            if rl >= half {
                q8_ldv1(w4b, rv, b, p, fmt);
            } else {
                q8_ldv1(w4, rv, b, p, fmt);
            }
        } else {
            q8_ldv1(w4, rv, b, p, fmt);
        }
    }
}

/// [`q8_ldv`]'s loads from one bank: block vector `b`, `qs` pair `p`.
#[cube]
fn q8_ldv1(w4: &Tensor<I4>, rv: &mut Array<I4>, b: usize, p: usize, #[comptime] fmt: u32) {
    rv[0] = w4[b];
    if comptime![fmt == FMT_Q4K] {
        rv[1] = w4[b + 1 + 2 * p];
        rv[2] = w4[b + 2 + 2 * p];
    } else {
        rv[1] = w4[b + 3 + 2 * p];
        rv[2] = w4[b + 4 + 2 * p];
        rv[3] = w4[b + 1];
        rv[4] = w4[b + 2];
    }
}

/// [`q8_ldv`]'s vectors → the four 16-value units `4·(tid % 2) .. + 4` of the unit's row in
/// shared memory, through [`ci16`] on the same raw words [`ld16`] would have read (same codes and
/// scales, so the same bits as the scalar staging).
#[cube]
#[allow(clippy::too_many_arguments)]
fn q8_stv(
    rv: &Array<I4>,
    wsm: &mut Shared<[I4]>,
    wsc: &mut Shared<[f32]>,
    wmn: &mut Shared<[f32]>,
    r0: usize,
    rows: usize,
    c: usize,
    tid: usize,
    #[comptime] fmt: u32,
    #[comptime] pair: bool,
    #[comptime] half: usize,
) {
    let rl = tid / 2;
    let mut r = r0 + rl;
    if comptime![pair] {
        r = r0 + rl % half;
    }
    let mut raw = Array::<u32>::new(RAW);
    let mut qv = Array::<u32>::new(4usize);
    let mut sm = Array::<f32>::new(2usize);
    #[unroll]
    for q in 0..4usize {
        raw[q] = u32::reinterpret(rv[0].extract(q));
    }
    #[unroll]
    for t in 0..4usize {
        let u = 4 * (tid % 2) + t;
        let mut v = I4::new(0i32);
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        if r < rows {
            #[unroll]
            for q in 0..4usize {
                raw[4 + q] = u32::reinterpret(rv[1 + t % 2].extract(q));
                if comptime![fmt == FMT_Q5K] {
                    raw[8 + q] = u32::reinterpret(rv[3 + t % 2].extract(q));
                }
            }
            ci16(&raw, (c * 128 + 16 * u) % 256, &mut qv, &mut sm, fmt);
            #[unroll]
            for q in 0..4usize {
                v.insert(q, i32::reinterpret(qv[q]));
            }
            s0 = sm[0];
            s1 = sm[1];
        }
        wsm[rl * 9 + u] = v;
        wsc[rl * 8 + u] = s0;
        wmn[rl * 8 + u] = s1;
    }
}

/// [`ci16`] of the raw words at `raw[o ..]`.
#[cube]
fn ci16o(
    raw: &Array<u32>,
    o: usize,
    kb: usize,
    qv: &mut Array<u32>,
    sm: &mut Array<f32>,
    #[comptime] fmt: u32,
) {
    let mut r = Array::<u32>::new(RAW);
    #[unroll]
    for q in 0..RAW {
        r[q] = raw[o + q];
    }
    ci16(&r, kb, qv, sm, fmt);
}

/// Prefill GEMM over grouped rows on int8 dots (see the module docs; grid and expert tiles as
/// [`moe_gemm_id`]): `out[(start + t)·rows + r] = Σ_blocks (s_w·d_a)·Σ(code·q) − min_w·s_a` over
/// the 32-value blocks of K (Q6_K: two 16-value halves, each with its own scale), activations from
/// [`moe_q8_act`] (row `xrows[start + t]` with `gather`, else `start + t`). Cube: `units` units,
/// tile `tile_t` tokens × `tile_r` rows, K stages of `ks`; unit u owns rows `r0 + u % (R/tm) +
/// (R/tm)·i` (i < tm) and tokens `t0 + u / (R/tm) + (units·tm/R)·j`.
///
/// Launched unchecked: `k % ks == 0`, `ks % 32 == 0`, `ks ≤ qk` or `qk | ks` (units inside a block).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_q8(
    w: &Tensor<i32>,
    w4: &Tensor<I4>,
    w4b: &Tensor<I4>,
    xq: &Tensor<I4>,
    xs: &Tensor<f32>,
    xrows: &Tensor<i32>,
    tab: &Tensor<i32>,
    tstart: &Tensor<i32>,
    tmap: &Tensor<i32>,
    out: &mut Tensor<f32>,
    n_active: u32,
    rows: u32,
    k: u32,
    rb: u32,
    stride: u32,
    #[comptime] fmt: u32,
    #[comptime] gather: bool,
    #[comptime] tile_t: usize,
    #[comptime] tile_r: usize,
    #[comptime] ks: usize,
    #[comptime] tm: usize,
    #[comptime] units: usize,
    #[comptime] vec_ok: bool,
    #[comptime] pair: bool,
) {
    let rgs = comptime![tile_r / tm];
    let tgs = comptime![units / (tile_r / tm)];
    let tn = comptime![tile_t / (units / (tile_r / tm))];
    let nu = comptime![ks / 16];
    let ws = comptime![ks / 16 + 1];
    let nb = comptime![ks / 32];
    let wtot = comptime![tile_r * (ks / 16)];
    let atot = comptime![tile_t * (ks / 16)];
    let stot = comptime![tile_t * (ks / 32) * 2];
    let qk = comptime![qk_of(fmt)];
    let vecw =
        comptime![(fmt == FMT_Q4K || fmt == FMT_Q5K) && ks == 128 && tile_r * 2 == units && vec_ok];
    let tile = (CUBE_POS_Z * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tile >= tstart[n_active as usize] as usize {
        terminate!();
    }
    let zz = tmap[tile] as usize;
    let ex = tab[3 * zz] as usize;
    let start = tab[3 * zz + 1] as usize;
    let cnt = tab[3 * zz + 2] as usize;
    let tid = UNIT_POS as usize;
    let rg = tid % rgs;
    let tg = tid / rgs;
    let half = comptime![if pair { tile_r / 2 } else { tile_r }];
    let r0 = CUBE_POS_Y as usize * half;
    let t0 = (tile - tstart[zz] as usize) * tile_t;
    let rows = rows as usize;
    let k = k as usize;
    let rb = rb as usize;
    let wbase = ex * stride as usize;
    let kua = k / 16;
    let kba = k / 32;
    let nk = k / ks;
    let mut wsm = Shared::<[I4]>::new_slice(comptime![tile_r * (ks / 16 + 1)]);
    let mut wsc = Shared::<[f32]>::new_slice(comptime![tile_r * (ks / 16)]);
    let mut wmn = Shared::<[f32]>::new_slice(comptime![tile_r * (ks / 16)]);
    let mut asm = Shared::<[I4]>::new_slice(comptime![tile_t * (ks / 16)]);
    let mut ads = Shared::<[f32]>::new_slice(comptime![tile_t * (ks / 32) * 2]);
    let wu = comptime![wtot.div_ceil(units)];
    let au = comptime![atot.div_ceil(units)];
    let mut raw = Array::<u32>::new(comptime![if vecw { 1 } else { wtot.div_ceil(units) * RAW }]);
    let mut rv = Array::<I4>::new(comptime![if vecw { 5usize } else { 1usize }]);
    let mut areg = Array::<I4>::new(comptime![atot.div_ceil(units)]);
    let mut qv = Array::<u32>::new(4usize);
    let mut sm = Array::<f32>::new(2usize);
    let mut acc = Array::<f32>::new(comptime![tm * tn]);
    let mut si = Array::<i32>::new(comptime![tm * tn]);
    let mut si2 = Array::<i32>::new(comptime![tm * tn]);
    let mut wv = Array::<I4>::new(tm);
    let mut av = Array::<I4>::new(tn);
    #[unroll]
    for e in 0..comptime![tm * tn] {
        acc[e] = 0.0f32;
    }
    q8_ld(
        w,
        xq,
        xrows,
        &mut raw,
        &mut areg,
        wbase,
        rb,
        r0,
        rows,
        start,
        t0,
        cnt,
        kua,
        0,
        tid,
        fmt,
        gather,
        ks,
        units,
        comptime![if vecw { 0 } else { wtot }],
        atot,
    );
    if comptime![vecw] {
        q8_ldv(
            w4, w4b, &mut rv, wbase, rb, r0, rows, 0, tid, fmt, pair, half,
        );
    }
    for c in 0..nk {
        if comptime![vecw] {
            q8_stv(
                &rv, &mut wsm, &mut wsc, &mut wmn, r0, rows, c, tid, fmt, pair, half,
            );
        }
        #[unroll]
        for i in 0..comptime![if vecw { 0 } else { wu }] {
            let uu = tid + units * i;
            if uu < wtot {
                let rl = uu / nu;
                let u = uu % nu;
                let r = r0 + rl;
                let so = rl * nu + u;
                let mut v = I4::new(0i32);
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                if r < rows {
                    let kpos = c * ks + 16 * u;
                    ci16o(&raw, i * RAW, kpos % qk, &mut qv, &mut sm, fmt);
                    #[unroll]
                    for q in 0..4usize {
                        v.insert(q, i32::reinterpret(qv[q]));
                    }
                    s0 = sm[0];
                    s1 = sm[1];
                }
                wsm[rl * ws + u] = v;
                wsc[so] = s0;
                wmn[so] = s1;
            }
        }
        #[unroll]
        for i in 0..au {
            let vv = tid + units * i;
            if vv < atot {
                asm[vv] = areg[i];
            }
        }
        #[unroll]
        for i in 0..comptime![stot.div_ceil(units)] {
            let vv = tid + units * i;
            if vv < stot {
                let tt = t0 + vv / (2 * nb);
                let mut s = 0.0f32;
                if tt < cnt {
                    let mut src = start + tt;
                    if comptime![gather] {
                        src = xrows[start + tt] as usize;
                    }
                    s = xs[2 * (src * kba + c * nb) + vv % (2 * nb)];
                }
                ads[vv] = s;
            }
        }
        sync_cube();
        if c + 1 < nk {
            q8_ld(
                w,
                xq,
                xrows,
                &mut raw,
                &mut areg,
                wbase,
                rb,
                r0,
                rows,
                start,
                t0,
                cnt,
                kua,
                c + 1,
                tid,
                fmt,
                gather,
                ks,
                units,
                comptime![if vecw { 0 } else { wtot }],
                atot,
            );
            if comptime![vecw] {
                q8_ldv(
                    w4,
                    w4b,
                    &mut rv,
                    wbase,
                    rb,
                    r0,
                    rows,
                    c + 1,
                    tid,
                    fmt,
                    pair,
                    half,
                );
            }
        }
        #[unroll]
        for b in 0..nb {
            #[unroll]
            for e in 0..comptime![tm * tn] {
                si[e] = 0i32;
                si2[e] = 0i32;
            }
            #[unroll]
            for h in 0..2usize {
                #[unroll]
                for i in 0..tm {
                    wv[i] = wsm[(rg + rgs * i) * ws + 2 * b + h];
                }
                #[unroll]
                for j in 0..tn {
                    av[j] = asm[(tg + tgs * j) * nu + 2 * b + h];
                }
                #[unroll]
                for i in 0..tm {
                    #[unroll]
                    for j in 0..tn {
                        let e = comptime![i * tn + j];
                        let a = wv[i];
                        let x = av[j];
                        if comptime![fmt == FMT_Q6K && h == 1] {
                            let mut t = si2[e];
                            #[unroll]
                            for q in 0..4usize {
                                t = dp4a(a.extract(q), x.extract(q), t);
                            }
                            si2[e] = t;
                        } else {
                            let mut t = si[e];
                            #[unroll]
                            for q in 0..4usize {
                                t = dp4a(a.extract(q), x.extract(q), t);
                            }
                            si[e] = t;
                        }
                    }
                }
            }
            #[unroll]
            for i in 0..tm {
                let ro = (rg + rgs * i) * nu + 2 * b;
                let s0 = wsc[ro];
                let s1 = wsc[ro + 1];
                let mn = wmn[ro];
                #[unroll]
                for j in 0..tn {
                    let e = comptime![i * tn + j];
                    let ao = (tg + tgs * j) * 2 * nb + 2 * b;
                    let da = ads[ao];
                    if comptime![fmt == FMT_Q6K] {
                        acc[e] += da * (s0 * f32::cast_from(si[e]) + s1 * f32::cast_from(si2[e]));
                    } else if comptime![fmt == FMT_Q4K || fmt == FMT_Q5K] {
                        acc[e] += (s0 * da) * f32::cast_from(si[e]) - mn * ads[ao + 1];
                    } else {
                        acc[e] += (s0 * da) * f32::cast_from(si[e]);
                    }
                }
            }
        }
        sync_cube();
    }
    if comptime![pair] {
        #[unroll]
        for j in 0..tn {
            let tt = t0 + tg + tgs * j;
            #[unroll]
            for i in 0..comptime![tm / 2] {
                let r = r0 + rg + rgs * i;
                if tt < cnt && r < rows {
                    let g = acc[comptime![i * tn + j]];
                    let u = acc[comptime![(i + tm / 2) * tn + j]];
                    out[(start + tt) * rows + r] = g / (1.0f32 + (-g).exp()) * u;
                }
            }
        }
    } else {
        #[unroll]
        for j in 0..tn {
            let tt = t0 + tg + tgs * j;
            #[unroll]
            for i in 0..tm {
                let r = r0 + rg + rgs * i;
                if tt < cnt && r < rows {
                    out[(start + tt) * rows + r] = acc[comptime![i * tn + j]];
                }
            }
        }
    }
}

/// Prefill GEMM over grouped rows on int8 dots with the weights streamed through registers
/// (`moe_gemm_q8s`, Q4_K / Q5_K with 16-byte aligned blocks): no shared-memory round trip for the
/// weights (llama.cpp's MMQ also keeps the codes it multiplies in registers). Cube = 256 units;
/// unit `tid` owns the `qs` pair `p = tid % 4` (64 values: Q8_1 blocks `2p`, `2p + 1`) of every
/// 256-value K block and the rows `r0 + tid / 4 + 64·i` (`i < tm`), or with `pair` (`tm == 2`)
/// row `r0 + tid / 4` of the gate bank (slot 0) and of the up bank (slot 1). Per K block the
/// unit's weight vectors (header, two `qs`, Q5_K two `qh`: [`q8_ldv1`]) are loaded one block
/// ahead into registers and decoded by [`ci16`] (the codes and scales of [`moe_gemm_q8`]); the
/// tile's `tile_t` tokens' Q8_1 codes and `(d, s)` of the block sit in shared memory
/// (double-buffered: one barrier per block) and are read as broadcasts. Per Q8_1 block the
/// expression is [`moe_gemm_q8`]'s (`(s·d_a)·Σ − m·s_a`); the 4 pair partials of a row are summed
/// by an xor butterfly (offsets 1, 2) at the end.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_q8s(
    w4: &Tensor<I4>,
    w4b: &Tensor<I4>,
    xq: &Tensor<I4>,
    xs4: &Tensor<F4>,
    xrows: &Tensor<i32>,
    tab: &Tensor<i32>,
    tstart: &Tensor<i32>,
    tmap: &Tensor<i32>,
    out: &mut Tensor<f32>,
    n_active: u32,
    rows: u32,
    k: u32,
    rb: u32,
    stride: u32,
    #[comptime] fmt: u32,
    #[comptime] gather: bool,
    #[comptime] tile_t: usize,
    #[comptime] tm: usize,
    #[comptime] pair: bool,
    #[comptime] bps: usize,
    #[comptime] nbuf: usize,
) {
    let nsl = comptime![4 * bps];
    let nvt = comptime![16 * bps];
    let rgs = comptime![256 / (4 * bps)];
    let tsz = comptime![tile_t * 4 * bps * 5];
    let sv = comptime![tile_t * 4 * bps];
    let tile = (CUBE_POS_Z * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tile >= tstart[n_active as usize] as usize {
        terminate!();
    }
    let zz = tmap[tile] as usize;
    let ex = tab[3 * zz] as usize;
    let start = tab[3 * zz + 1] as usize;
    let cnt = tab[3 * zz + 2] as usize;
    let tid = UNIT_POS as usize;
    let sl = tid % nsl;
    let p = sl % 4;
    let bl = sl / 4;
    let g = tid / nsl;
    let rpc = comptime![if pair {
        256 / (4 * bps)
    } else {
        256 / (4 * bps) * tm
    }];
    let r0 = CUBE_POS_Y as usize * rpc;
    let t0 = (tile - tstart[zz] as usize) * tile_t;
    let rows = rows as usize;
    let rb = rb as usize;
    let wbase = ex * stride as usize;
    let kua = k as usize / 16;
    let kba4 = k as usize / 64;
    let nk = k as usize / comptime![256 * bps];
    let bv = comptime![bb_of(fmt) / 16];
    let mut asm = Shared::<[I4]>::new_slice(comptime![nbuf * tile_t * 4 * bps * 5]);
    let mut ssm = Shared::<[F4]>::new_slice(comptime![nbuf * tile_t * 4 * bps]);
    let mut wo = Array::<usize>::new(tm);
    #[unroll]
    for i in 0..tm {
        let mut r = r0 + g + rgs * i;
        if comptime![pair] {
            r = r0 + g;
        }
        if r >= rows {
            r = 0;
        }
        wo[i] = (wbase + r * rb) / 16 + bl * bv;
    }
    let nav = comptime![(tile_t * 16 * bps).div_ceil(256)];
    let mut areg = Array::<I4>::new(nav);
    let mut asrc = Array::<usize>::new(nav);
    let mut aok = Array::<u32>::new(nav);
    #[unroll]
    for a in 0..nav {
        let v = tid + 256 * a;
        let tt = t0 + v / nvt;
        let mut src = 0usize;
        let mut ok = 0u32;
        if v < comptime![tile_t * 16 * bps] && tt < cnt {
            ok = 1u32;
            src = start + tt;
            if comptime![gather] {
                src = xrows[start + tt] as usize;
            }
        }
        asrc[a] = src;
        aok[a] = ok;
    }
    let stt = t0 + tid / nsl;
    let sok = tid < sv && stt < cnt;
    let mut ssrc = 0usize;
    if sok {
        ssrc = start + stt;
        if comptime![gather] {
            ssrc = xrows[start + stt] as usize;
        }
    }
    let mut sreg = F4::new(0.0f32);
    let mut rv = Array::<I4>::new(comptime![tm * 5]);
    let mut raw = Array::<u32>::new(RAW);
    let mut qv = Array::<u32>::new(4usize);
    let mut sm = Array::<f32>::new(2usize);
    let mut wq = Array::<I4>::new(comptime![tm * 4]);
    let mut wsc = Array::<f32>::new(comptime![tm * 4]);
    let mut acc = Array::<f32>::new(comptime![tm * tile_t]);
    #[unroll]
    for e in 0..comptime![tm * tile_t] {
        acc[e] = 0.0f32;
    }
    #[unroll]
    for i in 0..comptime![tm * 5] {
        rv[i] = I4::new(0i32);
    }
    #[unroll]
    for i in 0..tm {
        q8s_ld(w4, w4b, &mut rv, wo[i], p, i, fmt, pair);
    }
    #[unroll]
    for a in 0..nav {
        let v = tid + 256 * a;
        let mut word = I4::new(0i32);
        if aok[a] == 1 {
            word = xq[asrc[a] * kua + v % nvt];
        }
        if v < comptime![tile_t * 16 * bps] {
            asm[(v / nvt) * comptime![4 * bps * 5] + ((v % nvt) / 4) * 5 + v % 4] = word;
        }
    }
    if tid < sv {
        let mut s = F4::new(0.0f32);
        if sok {
            s = xs4[ssrc * kba4 + sl];
        }
        ssm[tid] = s;
    }
    sync_cube();
    for c in 0..nk {
        let cur = c % 2;
        #[unroll]
        for i in 0..tm {
            #[unroll]
            for q in 0..4usize {
                raw[q] = u32::reinterpret(rv[5 * i].extract(q));
            }
            #[unroll]
            for t in 0..4usize {
                #[unroll]
                for q in 0..4usize {
                    raw[4 + q] = u32::reinterpret(rv[comptime![5 * i + 1 + t % 2]].extract(q));
                    if comptime![fmt == FMT_Q5K] {
                        raw[8 + q] = u32::reinterpret(rv[comptime![5 * i + 3 + t % 2]].extract(q));
                    }
                }
                ci16(&raw, 64 * p + 16 * t, &mut qv, &mut sm, fmt);
                let mut v = I4::new(0i32);
                #[unroll]
                for q in 0..4usize {
                    v.insert(q, i32::reinterpret(qv[q]));
                }
                wq[comptime![4 * i + t]] = v;
                if comptime![t % 2 == 0] {
                    wsc[comptime![4 * i + t]] = sm[0];
                    wsc[comptime![4 * i + t + 1]] = sm[1];
                }
            }
        }
        if c + 1 < nk {
            #[unroll]
            for i in 0..tm {
                q8s_ld(
                    w4,
                    w4b,
                    &mut rv,
                    wo[i] + (c + 1) * comptime![bps * bb_of(fmt) / 16],
                    p,
                    i,
                    fmt,
                    pair,
                );
            }
            #[unroll]
            for a in 0..nav {
                let v = tid + 256 * a;
                let mut word = I4::new(0i32);
                if aok[a] == 1 {
                    word = xq[asrc[a] * kua + (c + 1) * nvt + v % nvt];
                }
                areg[a] = word;
            }
            if sok {
                sreg = xs4[ssrc * kba4 + (c + 1) * nsl + sl];
            }
        }
        #[unroll]
        for jg in 0..comptime![tile_t / 4] {
            if t0 + 4 * jg < cnt {
                #[unroll]
                for jj in 0..4usize {
                    let j = comptime![4 * jg + jj];
                    let ab = cur * tsz + comptime![j * 4 * bps * 5] + sl * 5;
                    let x0 = asm[ab];
                    let x1 = asm[ab + 1];
                    let x2 = asm[ab + 2];
                    let x3 = asm[ab + 3];
                    let ds = ssm[cur * sv + comptime![j * 4 * bps] + sl];
                    #[unroll]
                    for i in 0..tm {
                        let w0 = wq[comptime![4 * i]];
                        let w1 = wq[comptime![4 * i + 1]];
                        let w2 = wq[comptime![4 * i + 2]];
                        let w3 = wq[comptime![4 * i + 3]];
                        let mut s0 = 0i32;
                        let mut s1 = 0i32;
                        #[unroll]
                        for q in 0..4usize {
                            s0 = dp4a(w0.extract(q), x0.extract(q), s0);
                        }
                        #[unroll]
                        for q in 0..4usize {
                            s0 = dp4a(w1.extract(q), x1.extract(q), s0);
                        }
                        #[unroll]
                        for q in 0..4usize {
                            s1 = dp4a(w2.extract(q), x2.extract(q), s1);
                        }
                        #[unroll]
                        for q in 0..4usize {
                            s1 = dp4a(w3.extract(q), x3.extract(q), s1);
                        }
                        let e = comptime![i * tile_t + j];
                        let mut a = acc[e];
                        a += (wsc[comptime![4 * i]] * ds.extract(0usize)) * f32::cast_from(s0)
                            - wsc[comptime![4 * i + 1]] * ds.extract(1usize);
                        a += (wsc[comptime![4 * i + 2]] * ds.extract(2usize)) * f32::cast_from(s1)
                            - wsc[comptime![4 * i + 3]] * ds.extract(3usize);
                        acc[e] = a;
                    }
                }
            }
        }
        if c + 1 < nk {
            let nx = 1 - cur;
            #[unroll]
            for a in 0..nav {
                let v = tid + 256 * a;
                if v < comptime![tile_t * 16 * bps] {
                    asm[nx * tsz
                        + (v / nvt) * comptime![4 * bps * 5]
                        + ((v % nvt) / 4) * 5
                        + v % 4] = areg[a];
                }
            }
            if tid < sv {
                ssm[nx * sv + tid] = sreg;
            }
        }
        sync_cube();
    }
    #[unroll]
    for e in 0..comptime![tm * tile_t] {
        let mut a = acc[e];
        a += plane_shuffle_xor(a, 1u32);
        a += plane_shuffle_xor(a, 2u32);
        if comptime![bps == 2] {
            a += plane_shuffle_xor(a, 4u32);
        }
        acc[e] = a;
    }
    #[unroll]
    for j in 0..tile_t {
        let tt = t0 + j;
        if comptime![pair] {
            let r = r0 + g;
            if j % nsl == sl && tt < cnt && r < rows {
                let gv = acc[j];
                let u = acc[comptime![tile_t + j]];
                out[(start + tt) * rows + r] = gv / (1.0f32 + (-gv).exp()) * u;
            }
        }
    }
    if comptime![!pair] {
        let rpcc = comptime![256 / (4 * bps) * tm];
        let mut osm = Shared::<[f32]>::new_slice(comptime![tile_t * (256 / (4 * bps) * tm)]);
        if sl == 0 {
            #[unroll]
            for j in 0..tile_t {
                #[unroll]
                for i in 0..tm {
                    osm[comptime![j * (256 / (4 * bps) * tm)] + g + rgs * i] =
                        acc[comptime![i * tile_t + j]];
                }
            }
        }
        sync_cube();
        #[unroll]
        for q in 0..comptime![(tile_t * (256 / (4 * bps) * tm)).div_ceil(256)] {
            let e = tid + 256 * q;
            if e < comptime![tile_t * (256 / (4 * bps) * tm)] {
                let tt = t0 + e / rpcc;
                let r = r0 + e % rpcc;
                if tt < cnt && r < rows {
                    out[(start + tt) * rows + r] = osm[e];
                }
            }
        }
    }
}

/// [`moe_gemm_q8s`]'s weight loads of row slot `i` into `rv[5i ..]`: block vector `b`, pair `p`
/// (the up bank `w4b` for slot 1 with `pair`).
#[cube]
#[allow(clippy::too_many_arguments)]
fn q8s_ld(
    w4: &Tensor<I4>,
    w4b: &Tensor<I4>,
    rv: &mut Array<I4>,
    b: usize,
    p: usize,
    #[comptime] i: usize,
    #[comptime] fmt: u32,
    #[comptime] pair: bool,
) {
    let o = comptime![5 * i];
    if comptime![pair && i == 1] {
        rv[o] = w4b[b];
        if comptime![fmt == FMT_Q4K] {
            rv[o + 1] = w4b[b + 1 + 2 * p];
            rv[o + 2] = w4b[b + 2 + 2 * p];
        } else {
            rv[o + 1] = w4b[b + 3 + 2 * p];
            rv[o + 2] = w4b[b + 4 + 2 * p];
            rv[o + 3] = w4b[b + 1];
            rv[o + 4] = w4b[b + 2];
        }
    } else {
        rv[o] = w4[b];
        if comptime![fmt == FMT_Q4K] {
            rv[o + 1] = w4[b + 1 + 2 * p];
            rv[o + 2] = w4[b + 2 + 2 * p];
        } else {
            rv[o + 1] = w4[b + 3 + 2 * p];
            rv[o + 2] = w4[b + 4 + 2 * p];
            rv[o + 3] = w4[b + 1];
            rv[o + 4] = w4[b + 2];
        }
    }
}

/// `s = a + b` (with `add`) and `y = rms_norm(s)·w` in one launch, one cube of 256 units per row:
/// the bits of a `KernelBinop<AddOp>` then `konyok_ops`' `rms_norm_kernel` (256 units, the partial
/// `acc += v·v` over `i = t, t + 256, …`, the 256 partials summed in unit order by every unit,
/// `y = v·scale·w`), so the deferred residual add costs no launch of its own (portable twin of
/// the MSL `konyok_add_rms_norm`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn add_rms_norm_cube(
    a: &Tensor<f32>,
    b: &Tensor<f32>,
    w: &Tensor<f32>,
    s: &mut Tensor<f32>,
    y: &mut Tensor<f32>,
    n_cols: u32,
    inv_n: f32,
    eps: f32,
    #[comptime] add: bool,
) {
    let row = CUBE_POS;
    let t = UNIT_POS as usize;
    let n = n_cols as usize;
    let base = row * n;
    let mut partial = Shared::<[f32]>::new_slice(256usize);
    let mut acc = f32::new(0.0_f32);
    let mut i = t;
    while i < n {
        let mut v = a[base + i];
        if comptime![add] {
            v += b[base + i];
            s[base + i] = v;
        }
        acc += v * v;
        i += 256;
    }
    partial[t] = acc;
    sync_cube();
    let mut total = f32::new(0.0_f32);
    #[unroll]
    for q in 0..256usize {
        total += partial[q];
    }
    let mean = total * inv_n;
    let scale = f32::new(1.0_f32) / (mean + eps).sqrt();
    let mut i = t;
    while i < n {
        let mut v = a[base + i];
        if comptime![add] {
            v += b[base + i];
        }
        y[base + i] = v * scale * w[i];
        i += 256;
    }
}

/// Probe (tests): the 16 decoded values of unit `kb / 16` of every block at `blocks[i]` bytes.
#[cube(launch_unchecked)]
pub fn dq16_probe(w: &Tensor<i32>, out: &mut Tensor<f32>, nunits: u32, #[comptime] fmt: u32) {
    let u = ABSOLUTE_POS;
    if u < nunits as usize {
        let qk = comptime![qk_of(fmt)];
        let bb = comptime![bb_of(fmt)];
        let k0 = 16 * u;
        let mut v = Array::<f32>::new(16usize);
        dq16(w, (k0 / qk) * bb, k0 % qk, &mut v, fmt);
        #[unroll]
        for e in 0..16usize {
            out[16 * u + e] = v[e];
        }
    }
}

use super::universal::{GemmShape, mma_shape, mma_shapes};
use super::{grid, u32_of};
use burn::tensor::DType;
use konyok_backend::kernel_output;
use konyok_core::{Error, Result};

/// Whether the portable kernels can run on this client: plane operations (the GEMV's xor
/// butterfly) on planes of at least 32 lanes, cubes of 256 units.
pub fn runs_on(client: &cubecl::client::Client) -> bool {
    let p = client.properties();
    let hw = &p.hardware;
    p.features.plane.contains(cubecl::features::Plane::Ops)
        && hw.plane_size_min >= 32
        && hw.max_units_per_cube >= 256
        && hw.max_cube_dim.0 >= 256
}

/// [`runs_on`] over the launch-time [`DevCaps`](konyok_backend::devcaps::DevCaps) instead of
/// `client.properties()` (the device launchers' probe).
pub(crate) fn portable_on(caps: &konyok_backend::devcaps::DevCaps) -> bool {
    caps.plane_ops && caps.plane[0] >= 32 && caps.max_units >= 256 && caps.max_cube_dim[0] >= 256
}

/// One expert bank (or a dense weight: one "expert") as the kernels read it.
#[derive(Clone)]
pub struct BankRef {
    pub words: CubeTensor,
    pub fmt: u32,
    /// Bytes per row.
    pub rb: usize,
    /// Bytes per expert.
    pub stride: usize,
    pub rows: usize,
    pub cols: usize,
}

impl std::fmt::Debug for BankRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "BankRef(fmt {} {}x{}, rb {}, stride {})",
            self.fmt, self.rows, self.cols, self.rb, self.stride
        )
    }
}

/// Whether a format id has a decoder here.
pub fn fmt_ok(fmt: u32, cols: usize) -> bool {
    matches!(fmt, FMT_Q8 | FMT_Q4K | FMT_Q5K | FMT_Q6K) && cols > 0 && cols % qk_of(fmt) == 0
}

/// A comma list of numbers from a `quant.moe` knob (`None` when unset or empty).
fn num_list(v: Option<&str>) -> Option<Vec<usize>> {
    let v: Vec<usize> = v?
        .split(',')
        .filter_map(|p| p.trim().parse().ok())
        .collect();
    (!v.is_empty()).then_some(v)
}

/// GEMV launch shape: (32-lane groups per cube, rows per group); `KONYOK_MOE_GEMV=groups,rpc`.
fn gemv_shape() -> (usize, usize) {
    if let Some(s) = SHAPE.with(std::cell::Cell::get) {
        return s;
    }
    static S: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *S.get_or_init(
        || match num_list(crate::knobs::moe::get().gemv.as_deref()).as_deref() {
            Some([g, r, ..]) if (1..=8).contains(g) && (1..=8).contains(r) => (*g, *r),
            _ => (4, 2),
        },
    )
}

fn u32s(v: usize, what: &str) -> Result<u32> {
    u32_of(v, what)
}

/// The decode GEMV (see [`moe_gemv`]). `mode`: [`MODE_PLAIN`] / [`MODE_SWIGLU`] (`gate` given) /
/// [`MODE_DOWN`] (`down`: `wts` `[T·k]`, `nslot` = k; `shared`: the shared expert's weight, its
/// input `[T, ks]` and gate logits `[T]`). Returns `[Z, rows]` (plain, SwiGLU) or `[T, rows]`.
#[allow(clippy::too_many_arguments)]
pub fn gemv(
    w: &BankRef,
    gate: Option<&BankRef>,
    x: &CubeTensor,
    ids: &CubeTensor,
    nz: usize,
    xdiv: usize,
    down: Option<(&CubeTensor, usize)>,
    shared: Option<(&BankRef, &CubeTensor, &CubeTensor)>,
) -> Result<CubeTensor> {
    let client = x.client.clone();
    let layers = match down {
        Some((_, k)) => nz / k.max(1),
        None => nz,
    };
    let out = kernel_output(
        client.clone(),
        x.device.clone(),
        [layers, w.rows].into(),
        DType::F32,
    );
    gemv_into(w, gate, x, ids, [nz, xdiv], down, shared, &out)?;
    Ok(out)
}

/// Router: `(ids [T, k] I32, weights [T, k] F32)` of the logits `[T, E]`.
pub fn route(
    logits: &CubeTensor,
    tokens: usize,
    e: usize,
    k: usize,
    norm: bool,
    scale: f32,
) -> Result<(CubeTensor, CubeTensor)> {
    let client = logits.client.clone();
    let ids = kernel_output(
        client.clone(),
        logits.device.clone(),
        [tokens, k].into(),
        DType::I32,
    );
    let wts = kernel_output(
        client.clone(),
        logits.device.clone(),
        [tokens, k].into(),
        DType::F32,
    );
    route_into(logits, [&ids, &wts], [tokens, e, k], norm, scale)?;
    Ok((ids, wts))
}

/// Expert grouping: `(xrows [Z], inv [Z], tab [3·E])` (I32) of the ids `[Z]` (k slots per token).
pub fn map(
    ids: &CubeTensor,
    nz: usize,
    n_expert: usize,
    k: usize,
) -> Result<(CubeTensor, CubeTensor, CubeTensor)> {
    let client = ids.client.clone();
    let mut outs = konyok_backend::kernel_outputs(
        client.clone(),
        ids.device.clone(),
        &[[nz].into(), [nz].into(), [3 * n_expert].into()],
        DType::I32,
    );
    let tab = outs
        .pop()
        .ok_or_else(|| Error::Internal("moe map outputs".into()))?;
    let inv = outs
        .pop()
        .ok_or_else(|| Error::Internal("moe map outputs".into()))?;
    let xrows = outs
        .pop()
        .ok_or_else(|| Error::Internal("moe map outputs".into()))?;
    map_into(ids, [&xrows, &inv, &tab], [nz, n_expert, k])?;
    Ok((xrows, inv, tab))
}

/// `silu(g)·u` elementwise (`[Z, f]`).
pub fn swiglu(g: &CubeTensor, u: &CubeTensor, z: usize, f: usize) -> Result<CubeTensor> {
    let client = g.client.clone();
    let out = kernel_output(client.clone(), g.device.clone(), [z, f].into(), DType::F32);
    swiglu_into([g, u], &out, [z, f])?;
    Ok(out)
}

/// See [`moe_combine`]: `y [Z, E]`, `inv [Z]` (with `gathered`), `w [T, k]`, `shared`: (`sh [T, E]`,
/// `g [T]`). Returns `[T, E]`.
pub fn combine(
    y: &CubeTensor,
    inv: Option<&CubeTensor>,
    w: &CubeTensor,
    shared: Option<(&CubeTensor, &CubeTensor)>,
    t: usize,
    k: usize,
    e: usize,
) -> Result<CubeTensor> {
    let client = y.client.clone();
    let out = kernel_output(client.clone(), y.device.clone(), [t, e].into(), DType::F32);
    combine_into(y, inv, w, shared, &out, [t, k, e])?;
    Ok(out)
}

/// The GEMM-id tile (`KONYOK_MOE_CTILE=T,R,pt,pr,ks[,m,n,k]`, else 32 or 64 tokens × 64 rows by the
/// typical rows per expert) and its fragment.
fn gemm_tile(
    client: &cubecl::client::Client,
    typical: usize,
    k: usize,
    dense: bool,
) -> Option<(GemmShape, (usize, usize, usize))> {
    static ENV: std::sync::OnceLock<Option<GemmShape>> = std::sync::OnceLock::new();
    static DENSE: std::sync::OnceLock<Option<GemmShape>> = std::sync::OnceLock::new();
    let env = if dense {
        *DENSE.get_or_init(|| GemmShape::parse(crate::knobs::moe::get().q8_ctile.as_deref()?))
    } else {
        *ENV.get_or_init(|| GemmShape::parse(crate::knobs::moe::get().ctile.as_deref()?))
    };
    let shapes = mma_shapes(client);
    let frag = [16usize, 8]
        .into_iter()
        .map(|q| (q, q, q))
        .find(|f| shapes.contains(f))
        .or_else(|| mma_shape(client))?;
    if let Some(s) = env {
        return Some((s, s.frag.unwrap_or(frag)));
    }
    let ks = if k % 64 == 0 { 64 } else { 32 };
    let s = if dense {
        GemmShape {
            t: 128,
            r: 128,
            pt: 2,
            pr: 4,
            ks: 32,
            frag: None,
        }
    } else if typical <= 32 {
        GemmShape {
            t: 16,
            r: 64,
            pt: 1,
            pr: 4,
            ks,
            frag: None,
        }
    } else {
        GemmShape {
            t: 64,
            r: 64,
            pt: 2,
            pr: 2,
            ks,
            frag: None,
        }
    };
    let smax = client.properties().hardware.max_shared_memory_size;
    let s = if gemm_smem(&s, dense) > smax {
        GemmShape { ks: 32, ..s }
    } else {
        s
    };
    Some((s, frag))
}

/// Shared memory of a [`moe_gemm_id`] tile: half operands and the f32 output tile.
fn gemm_smem(s: &GemmShape, direct: bool) -> usize {
    2 * (s.t + s.r) * (s.ks + 8) + if direct { 16 } else { 4 * s.t * s.r }
}

/// Whether [`gemm_id`] can run here (a half cmma fragment).
pub fn gemm_ok(client: &cubecl::client::Client) -> bool {
    gemm_tile(client, 16, 512, false).is_some()
}

/// Prefill GEMM over grouped rows (see [`moe_gemm_id`]): `x` f32 `[*, k]` (rows by `xrows` when
/// given, else grouped already), `tab` `[3·n_active]`; returns `[n, rows]`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_id(
    w: &BankRef,
    x: &CubeTensor,
    xrows: Option<&CubeTensor>,
    tab: &CubeTensor,
    n: usize,
    n_active: usize,
    max_count: usize,
    typical: usize,
) -> Result<CubeTensor> {
    let client = x.client.clone();
    let npad = gemm_id_rows(&client, w, n, n_active, xrows.is_some())?;
    let out = kernel_output(
        client.clone(),
        x.device.clone(),
        [npad, w.rows].into(),
        DType::F32,
    );
    gemm_id_into(w, x, xrows, tab, [n, n_active, max_count, typical], &out)?;
    if xrows.is_none() && n_active == 1 && crate::knobs::moe::get().q8_direct {
        return Ok(CubeTensor::new_contiguous(
            client,
            x.device.clone(),
            [n, w.rows].into(),
            out.handle.clone(),
            DType::F32,
        ));
    }
    Ok(out)
}

/// Whether the MoE GEMM-id runs on int8 dots ([`moe_gemm_q8`]) here: `KONYOK_MOE_INT8=1|0`, default on
/// Vulkan (`wgpu<spirv>`: `OpSDot`, llama.cpp's RADV MMQ class) and off elsewhere (Metal keeps
/// the half `cmma` GEMM-id). `KONYOK_MOE_INT8=0` is the exact mode: the half GEMM's bits.
pub fn int8_on(client: &cubecl::client::Client) -> bool {
    match crate::knobs::moe::get().int8 {
        Some(v) => v,
        None => client.name() == "wgpu<spirv>",
    }
}

/// Q8_1 activations of [`moe_q8_act`]: codes `[n, k/4]` (I32) and `(d, s)` per block `[n·k/32·2]`.
#[derive(Clone)]
pub struct Q8Act {
    pub xq: CubeTensor,
    pub xs: CubeTensor,
    pub n: usize,
    pub k: usize,
}

impl std::fmt::Debug for Q8Act {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Q8Act({}x{})", self.n, self.k)
    }
}

/// [`moe_q8_act`] of `x [n, k]` (or `silu(g)·x` with `g`), `k % 32 == 0`.
pub fn quant_q8(x: &CubeTensor, g: Option<&CubeTensor>, n: usize, k: usize) -> Result<Q8Act> {
    let client = x.client.clone();
    let nblk = n * k / 32;
    let xq = kernel_output(
        client.clone(),
        x.device.clone(),
        [n, k / 4].into(),
        DType::I32,
    );
    let xs = kernel_output(
        client.clone(),
        x.device.clone(),
        [2 * nblk].into(),
        DType::F32,
    );
    quant_q8_into(x, g, [&xq, &xs], [n, k])?;
    Ok(Q8Act { xq, xs, n, k })
}

/// [`moe_gemm_q8`] tile: tokens, rows, K stage, rows per unit (`KONYOK_MOE_QTILE=T,R,ks[,tm]`), else
/// 16 / 32 / 64 tokens by the typical count × 128 rows, K stages of 128, 4 rows per unit.
fn q8_tile(typical: usize, k: usize) -> (usize, usize, usize, usize) {
    static ENV: std::sync::OnceLock<Option<(usize, usize, usize, usize)>> =
        std::sync::OnceLock::new();
    if let Some(t) =
        *ENV.get_or_init(
            || match num_list(crate::knobs::moe::get().qtile.as_deref()).as_deref() {
                Some([t, r, ks, tm, ..]) => Some((*t, *r, *ks, *tm)),
                Some([t, r, ks]) => Some((*t, *r, *ks, 4)),
                _ => None,
            },
        )
    {
        return t;
    }
    let t = if typical <= 32 {
        16
    } else if typical <= 64 {
        32
    } else {
        64
    };
    let ks = [128usize, 64, 32]
        .into_iter()
        .find(|ks| k % ks == 0)
        .unwrap_or(32);
    (t, 128, ks, 4)
}

/// Prefill GEMM over grouped rows on int8 dots (see [`moe_gemm_q8`]); arguments as [`gemm_id`]
/// with the activations quantised by [`quant_q8`] (rows read through `xrows` when given).
#[allow(clippy::too_many_arguments)]
pub fn gemm_id_q8(
    w: &BankRef,
    x: &Q8Act,
    xrows: Option<&CubeTensor>,
    tab: &CubeTensor,
    n: usize,
    n_active: usize,
    typical: usize,
) -> Result<CubeTensor> {
    let out = kernel_output(
        x.xq.client.clone(),
        x.xq.device.clone(),
        [n, w.rows].into(),
        DType::F32,
    );
    gemm_id_q8_into(w, None, x, xrows, tab, [n, n_active, typical], &out)?;
    Ok(out)
}

/// `silu(x·gateᵀ)·(x·upᵀ)` per expert row in one [`moe_gemm_q8`] launch (both banks staged by
/// the same cube, the SwiGLU in the epilogue; same values as two launches + [`moe_q8_act`]'s
/// SwiGLU). Q4_K / Q5_K banks of one shape and format with the 128-bit staging only (`None`
/// otherwise, or with `KONYOK_UNFUSED=moe_q8_pair`).
#[allow(clippy::too_many_arguments)]
pub fn gemm_id_q8_swiglu(
    gate: &BankRef,
    up: &BankRef,
    x: &Q8Act,
    xrows: Option<&CubeTensor>,
    tab: &CubeTensor,
    n: usize,
    n_active: usize,
    typical: usize,
) -> Result<Option<CubeTensor>> {
    let (tt, tr, ks, tm) = q8_tile(typical, gate.cols);
    let pair_ok = gate.fmt == up.fmt
        && (gate.fmt == FMT_Q4K || gate.fmt == FMT_Q5K)
        && (gate.rows, gate.cols, gate.rb, gate.stride) == (up.rows, up.cols, up.rb, up.stride)
        && ks == 128
        && tr * 2 == 256
        && tm % 2 == 0
        && q8_vec_ok(gate)
        && !konyok_config::section::<konyok_config::fixed::Fusion>()
            .disable
            .iter()
            .any(|p| p == "moe_q8_pair");
    let _ = tt;
    if !pair_ok {
        return Ok(None);
    }
    let out = kernel_output(
        x.xq.client.clone(),
        x.xq.device.clone(),
        [n, gate.rows].into(),
        DType::F32,
    );
    gemm_id_q8_into(gate, Some(up), x, xrows, tab, [n, n_active, typical], &out)?;
    Ok(Some(out))
}

/// 128-bit weight staging (`q8_ldv`) needs 16-byte aligned blocks (`KONYOK_MOE_Q8VEC=0` off).
fn q8_vec_ok(w: &BankRef) -> bool {
    crate::knobs::moe::get().q8vec && w.rb % 16 == 0 && w.stride % 16 == 0
}

/// Whether [`moe_gemm_q8s`] (weights streamed through registers) takes a GEMM-id here and its
/// (tokens per tile, rows per unit): Q4_K / Q5_K banks with 16-byte aligned blocks, `k % 256 ==
/// 0`; `KONYOK_MOE_Q8S=0` = [`moe_gemm_q8`] (shared-memory staging), `KONYOK_MOE_Q8S=T,TM[,T2,TM2]` forces
/// the tile (T2, TM2 for K <= 512); default 16 tokens up to a typical count of 32, else 32; 1 row
/// per unit.
fn q8s_shape(w: &BankRef, x: &Q8Act, typical: usize) -> Option<(usize, usize)> {
    type Forced = Option<(Option<(usize, usize)>, Option<(usize, usize)>)>;
    static ENV: std::sync::OnceLock<Forced> = std::sync::OnceLock::new();
    let ok_t = |t: &usize, tm: &usize| [16, 32].contains(t) && [1, 2, 4].contains(tm);
    let forced = *ENV.get_or_init(|| match crate::knobs::moe::get().q8s.as_deref() {
        Some("0") => Some((None, None)),
        Some(v) => match num_list(Some(v)).as_deref() {
            Some([t, tm, t2, tm2, ..]) if ok_t(t, tm) && ok_t(t2, tm2) => {
                Some((Some((*t, *tm)), Some((*t2, *tm2))))
            }
            Some([t, tm, ..]) if ok_t(t, tm) => Some((Some((*t, *tm)), Some((*t, *tm)))),
            _ => None,
        },
        None => None,
    });
    let ok = (w.fmt == FMT_Q4K || w.fmt == FMT_Q5K)
        && q8_vec_ok(w)
        && w.cols % 256 == 0
        && x.k == w.cols;
    if !ok {
        return None;
    }
    let short = w.cols <= 512;
    match forced {
        Some((a, b)) => {
            if short {
                b
            } else {
                a
            }
        }
        None => Some((if typical <= 32 { 16 } else { 32 }, 1)),
    }
}

/// [`add_rms_norm_cube`]: `(s, y)` of `a [rows, n]` (+ `b`), `w [n]` (all contiguous f32).
pub fn add_rms_norm(
    a: &CubeTensor,
    b: Option<&CubeTensor>,
    w: &CubeTensor,
    rows: usize,
    n: usize,
    eps: f32,
) -> Result<(Option<CubeTensor>, CubeTensor)> {
    let client = a.client.clone();
    let y = kernel_output(
        client.clone(),
        a.device.clone(),
        [rows, n].into(),
        DType::F32,
    );
    let s = b.map(|_| {
        kernel_output(
            client.clone(),
            a.device.clone(),
            [rows, n].into(),
            DType::F32,
        )
    });
    add_rms_norm_into(a, b, w, s.as_ref(), &y, [rows, n], eps)?;
    Ok((s, y))
}

/// Tests: the decoded values of the first `nunits` 16-value units of `words` (blocks of `fmt`
/// back to back).
pub fn decode_units(words: &CubeTensor, nunits: usize, fmt: u32) -> Result<CubeTensor> {
    let client = words.client.clone();
    let out = kernel_output(
        client.clone(),
        words.device.clone(),
        [16 * nunits].into(),
        DType::F32,
    );
    // SAFETY: unit u < nunits decodes block (16u / qk) of `words` (in bounds by the caller) and
    unsafe {
        dq16_probe::launch_unchecked(
            &client,
            grid(nunits.div_ceil(64))?,
            CubeDim::new_1d(64),
            words.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32s(nunits, "units")?,
            fmt,
        );
    }
    Ok(out)
}

thread_local! {
    static SHAPE: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the GEMV launch shape fixed to `(groups, rpc)` on this thread (the
/// `#[konyok_kernel]` knobs; `None` = the default / `KONYOK_MOE_GEMV`).
pub fn with_gemv_shape<R>(shape: Option<(usize, usize)>, f: impl FnOnce() -> R) -> R {
    let b = SHAPE.with(|v| v.replace(shape));
    let r = f();
    SHAPE.with(|v| v.set(b));
    r
}

/// M4-S7k, `q.moe_cube_route`, a = `[tokens, e, k, norm, scale]`; moved from [`route`] (an earlier branch
/// 58d3815e `moe_cube.rs:2315–2345`, launch `:2328`; `units`, `per` and the `k > units` check
/// inside). `outs = [ids, weights]` (`[tokens, k]` I32, F32).
pub(crate) fn route_into(
    logits: &CubeTensor,
    outs: [&CubeTensor; 2],
    [tokens, e, k]: [usize; 3],
    norm: bool,
    scale: f32,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.moe_cube_route",
        &[
            tokens as u32,
            e as u32,
            k as u32,
            u32::from(norm),
            scale.to_bits(),
        ],
    );
    let [ids, wts] = outs;
    let client = logits.client.clone();
    let units = e.next_power_of_two().clamp(32, 256);
    if k > units {
        return Err(Error::InvalidInput(format!("moe route: top {k} of {e}")));
    }
    let per = e.div_ceil(units);
    // SAFETY: cube t reads logits row t (E values) and writes ids / weights t·k .. t·k + k; the
    unsafe {
        moe_route::launch_unchecked(
            &client,
            CubeCount::Static(u32s(tokens, "tokens")?, 1, 1),
            CubeDim::new_1d(u32s(units, "units")?),
            logits.clone().into_tensor_arg(),
            ids.clone().into_tensor_arg(),
            wts.clone().into_tensor_arg(),
            u32s(e, "experts")?,
            u32s(k, "top k")?,
            u32::from(norm),
            u32::from(scale != 0.0 && scale != 1.0),
            scale,
            units,
            per,
        );
    }
    Ok(())
}

/// M4-S7k, `q.moe_cube_map`, a = `[nz, n_expert, k]`; moved from [`map`] (`moe_cube.rs:2347–2371`,
/// launch `:2357`). `outs = [xrows, inv, tab]` (`[nz]`, `[nz]`, `[3·n_expert]` I32).
pub(crate) fn map_into(
    ids: &CubeTensor,
    outs: [&CubeTensor; 3],
    [nz, n_expert, k]: [usize; 3],
) -> Result<()> {
    let _t =
        konyok_backend::ltrace::scope("q.moe_cube_map", &[nz as u32, n_expert as u32, k as u32]);
    let [xrows, inv, tab] = outs;
    let client = ids.client.clone();
    // SAFETY: cube e reads ids[0..Z] and writes tab[3e..3e+3] and, for each z with ids[z] == e,
    unsafe {
        moe_map::launch_unchecked(
            &client,
            CubeCount::Static(u32s(n_expert, "experts")?, 1, 1),
            CubeDim::new_1d(256),
            ids.clone().into_tensor_arg(),
            xrows.clone().into_tensor_arg(),
            inv.clone().into_tensor_arg(),
            tab.clone().into_tensor_arg(),
            u32s(nz, "rows")?,
            u32s(k, "top k")?,
            256usize,
        );
    }
    Ok(())
}

/// M4-S7l, `q.moe_cube_swiglu`, a = `[z, f]`; moved from [`swiglu`] (`moe_cube.rs:2373–2391`,
/// launch `:2380`). `ins = [g, u]`, `out` `[z, f]` F32.
pub(crate) fn swiglu_into(
    ins: [&CubeTensor; 2],
    out: &CubeTensor,
    [z, f]: [usize; 2],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope("q.moe_cube_swiglu", &[z as u32, f as u32]);
    let [g, u] = ins;
    let n = z * f;
    let client = g.client.clone();
    // SAFETY: unit i < n reads g[i], u[i] and writes out[i] (all `n` floats).
    unsafe {
        moe_swiglu::launch_unchecked(
            &client,
            grid(n.div_ceil(256))?,
            CubeDim::new_1d(256),
            g.clone().into_tensor_arg(),
            u.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32s(n, "elements")?,
        );
    }
    Ok(())
}

/// M4-S7l, `q.moe_cube_combine`, a = `[has_inv, has_shared, t, k, e]`; moved from [`combine`]
/// (`moe_cube.rs:2393–2431`, launch `:2414`; the `sh` / `g` / `inv_t` placeholders inside).
/// `y [Z, e]`, `inv [Z]`, `w [t, k]`, `shared = (sh [t, e], g [t])`, `out` `[t, e]` F32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_into(
    y: &CubeTensor,
    inv: Option<&CubeTensor>,
    w: &CubeTensor,
    shared: Option<(&CubeTensor, &CubeTensor)>,
    out: &CubeTensor,
    [t, k, e]: [usize; 3],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.moe_cube_combine",
        &[
            u32::from(inv.is_some()),
            u32::from(shared.is_some()),
            t as u32,
            k as u32,
            e as u32,
        ],
    );
    let client = y.client.clone();
    let (sh, g) = match shared {
        Some((s, g)) => (s.clone(), g.clone()),
        None => (y.clone(), w.clone()),
    };
    let inv_t = inv.cloned().unwrap_or_else(|| w.clone());
    // SAFETY: cube (X, t) unit i < E reads y rows inv[t·k + s] (< Z) or t·k + s, w[t·k + s], sh
    unsafe {
        moe_combine::launch_unchecked(
            &client,
            CubeCount::Static(u32s(e.div_ceil(256), "width")?, u32s(t, "tokens")?, 1),
            CubeDim::new_1d(256),
            y.clone().into_tensor_arg(),
            inv_t.into_tensor_arg(),
            w.clone().into_tensor_arg(),
            sh.into_tensor_arg(),
            g.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32s(e, "width")?,
            u32s(k, "top k")?,
            inv.is_some(),
            shared.is_some(),
        );
    }
    Ok(())
}

/// M4-S7m, `q.moe_cube_add_rms_norm`, a = `[has_b, rows, n, eps]`; moved from [`add_rms_norm`]
/// (`moe_cube.rs:2897–2922`, launch `:2906`; the `bb` / `ss` placeholders inside). `sum` is
/// `Some` exactly when `b` is (`[rows, n]` F32 each), `y` `[rows, n]` F32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_rms_norm_into(
    a: &CubeTensor,
    b: Option<&CubeTensor>,
    w: &CubeTensor,
    sum: Option<&CubeTensor>,
    y: &CubeTensor,
    [rows, n]: [usize; 2],
    eps: f32,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.moe_cube_add_rms_norm",
        &[u32::from(b.is_some()), rows as u32, n as u32, eps.to_bits()],
    );
    let client = a.client.clone();
    let bb = b.cloned().unwrap_or_else(|| a.clone());
    let ss = sum.cloned().unwrap_or_else(|| y.clone());
    // SAFETY: cube `row` < rows reads a / b [row·n, row·n + n), w [0, n) and writes s / y there;
    unsafe {
        add_rms_norm_cube::launch_unchecked(
            &client,
            CubeCount::Static(u32s(rows, "rows")?, 1, 1),
            CubeDim::new_1d(256),
            a.clone().into_tensor_arg(),
            bb.into_tensor_arg(),
            w.clone().into_tensor_arg(),
            ss.into_tensor_arg(),
            y.clone().into_tensor_arg(),
            u32s(n, "cols")?,
            1.0 / n as f32,
            eps,
            b.is_some(),
        );
    }
    Ok(())
}

/// M4-S7m, `q.moe_cube_q8_act`, a = `[has_g, n, k]`; moved from [`quant_q8`] (`moe_cube.rs:2604–
/// 2629`, launch `:2616`; the `k % 32` check and `nblk` inside). `outs = [xq, xs]` (`[n, k/4]`
/// I32, `[2·n·k/32]` F32; the wrapper wraps them in [`Q8Act`]).
pub(crate) fn quant_q8_into(
    x: &CubeTensor,
    g: Option<&CubeTensor>,
    outs: [&CubeTensor; 2],
    [n, k]: [usize; 2],
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.moe_cube_q8_act",
        &[u32::from(g.is_some()), n as u32, k as u32],
    );
    if k % 32 != 0 {
        return Err(Error::InvalidInput(format!("moe q8_1: k {k}")));
    }
    let [xq, xs] = outs;
    let client = x.client.clone();
    let nblk = n * k / 32;
    // SAFETY: unit i < nblk reads the 8 vectors 8i.. of x (and g: same shape) and writes xq[8i..8i+8]
    unsafe {
        moe_q8_act::launch_unchecked(
            &client,
            grid(nblk.div_ceil(256))?,
            CubeDim::new_1d(256),
            x.clone().into_tensor_arg(),
            g.unwrap_or(x).clone().into_tensor_arg(),
            xq.clone().into_tensor_arg(),
            xs.clone().into_tensor_arg(),
            u32s(nblk, "blocks")?,
            g.is_some(),
        );
    }
    Ok(())
}

/// M4-S7n, `q.moe_cube_gemv`, a = `[has_gate, nz, xdiv, has_down, down.1, has_shared, w bank,
/// (gate bank), (shared.0 bank)]`; moved from [`gemv`] (`moe_cube.rs:2199–2313`: the mode /
/// `layers` / `nslot` / placeholder setup, `gemv_shape`, `su`, `ps`, BOTH launches: the
/// slots-in-parallel `moe_gemv_down_ps` `:2248` and `moe_gemv` `:2280`). `out` `[layers,
/// w.rows]` F32 (`layers` = `nz / down.1` with `down`, else `nz`). Knobs stay env statics
/// (`KONYOK_MOE_GEMV*`, `with_gemv_shape`), as the launcher's `describe` reads them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_into(
    w: &BankRef,
    gate: Option<&BankRef>,
    x: &CubeTensor,
    ids: &CubeTensor,
    [nz, xdiv]: [usize; 2],
    down: Option<(&CubeTensor, usize)>,
    shared: Option<(&BankRef, &CubeTensor, &CubeTensor)>,
    out: &CubeTensor,
) -> Result<()> {
    let mut a: Vec<u32> = vec![
        u32::from(gate.is_some()),
        nz as u32,
        xdiv as u32,
        u32::from(down.is_some()),
        down.map(|(_, k)| k as u32).unwrap_or(0),
        u32::from(shared.is_some()),
    ];
    a.extend([
        w.fmt,
        w.rows as u32,
        w.cols as u32,
        w.rb as u32,
        w.stride as u32,
    ]);
    if let Some(g) = gate {
        a.extend([
            g.fmt,
            g.rows as u32,
            g.cols as u32,
            g.rb as u32,
            g.stride as u32,
        ]);
    }
    if let Some((b, _, _)) = shared {
        a.extend([
            b.fmt,
            b.rows as u32,
            b.cols as u32,
            b.rb as u32,
            b.stride as u32,
        ]);
    }
    let _t = konyok_backend::ltrace::scope("q.moe_cube_gemv", &a);
    let client = w.words.client.clone();
    let (groups, rpc) = gemv_shape();
    let mode = if down.is_some() {
        MODE_DOWN
    } else if gate.is_some() {
        MODE_SWIGLU
    } else {
        MODE_PLAIN
    };
    let (layers, nslot) = match down {
        Some((_, k)) => (nz / k.max(1), k),
        None => (nz, 1),
    };
    let g = gate.unwrap_or(w);
    let (ws, sx, gl, fmts, ks, rbs) = match shared {
        Some((b, sx, gl)) => (b.words.clone(), sx.clone(), gl.clone(), b.fmt, b.cols, b.rb),
        None => (w.words.clone(), x.clone(), x.clone(), FMT_NONE, 0, 0),
    };
    let wts = down.map(|(t, _)| t.clone()).unwrap_or_else(|| x.clone());
    let cubes = w.rows.div_ceil(groups * rpc);
    let su = if mode == MODE_DOWN && w.cols == 512 {
        let su = crate::knobs::moe::get()
            .gemv_su
            .map(|v| v as usize)
            .filter(|v| [1, 2, 4, 8].contains(v))
            .unwrap_or(1);
        if nslot % su == 0 { su } else { 1 }
    } else {
        1
    };
    let ps = crate::knobs::moe::get()
        .gemv_ps
        .map(|v| v as usize)
        .filter(|v| [0, 1, 2, 4].contains(v))
        .unwrap_or(0);
    if mode == MODE_DOWN && ps > 0 && (1..=8).contains(&nslot) && su == 1 {
        // SAFETY: as below; cube (X, ·, z) = rows X·ps .. + ps of token z, group s = slot s < nslot
        unsafe {
            moe_gemv_down_ps::launch_unchecked(
                &client,
                CubeCount::Static(
                    u32s(w.rows.div_ceil(ps), "row cubes")?,
                    1,
                    u32s(layers, "tokens")?,
                ),
                CubeDim::new_1d(u32s(32 * nslot, "units")?),
                w.words.clone().into_tensor_arg(),
                ws.into_tensor_arg(),
                x.clone().into_tensor_arg(),
                sx.into_tensor_arg(),
                ids.clone().into_tensor_arg(),
                wts.into_tensor_arg(),
                gl.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                u32s(w.rows, "rows")?,
                u32s(w.cols, "cols")?,
                u32s(w.rb, "row bytes")?,
                u32s(w.stride, "expert bytes")?,
                u32s(ks, "shared cols")?,
                u32s(rbs, "shared row bytes")?,
                w.fmt,
                fmts,
                ps,
                nslot,
            );
        }
        return Ok(());
    }
    // SAFETY: cube (X, ·, z) covers rows (X·groups + g)·rpc .. +rpc of group g (rows past `rows`
    unsafe {
        moe_gemv::launch_unchecked(
            &client,
            CubeCount::Static(u32s(cubes, "row cubes")?, 1, u32s(layers, "token slots")?),
            CubeDim::new_1d(u32s(32 * groups, "units")?),
            w.words.clone().into_tensor_arg(),
            g.words.clone().into_tensor_arg(),
            ws.into_tensor_arg(),
            x.clone().into_tensor_arg(),
            sx.into_tensor_arg(),
            ids.clone().into_tensor_arg(),
            wts.into_tensor_arg(),
            gl.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32s(w.rows, "rows")?,
            u32s(w.cols, "cols")?,
            u32s(w.rb, "row bytes")?,
            u32s(w.stride, "expert bytes")?,
            u32s(g.rb, "row bytes")?,
            u32s(g.stride, "expert bytes")?,
            u32s(xdiv.max(1), "xdiv")?,
            u32s(nslot, "slots")?,
            u32s(ks, "shared cols")?,
            u32s(rbs, "shared row bytes")?,
            w.fmt,
            if mode == MODE_SWIGLU { g.fmt } else { FMT_NONE },
            fmts,
            mode,
            rpc,
            groups,
            su,
        );
    }
    Ok(())
}

/// M4-S7o, `q.moe_cube_gemm_id`, a = `[w bank, has_xrows, n, n_active, max_count, typical]`;
/// moved from [`gemm_id`] (`moe_cube.rs:2477–2577`: `direct`, `gemm_tile`, the `launch` shape and
/// every check, the `moe_tiles` pre-pass `:2520` with its `tstart` / `tmap` scratch, `moe_gemm_id`
/// `:2542`). `out` holds `npad · w.rows` F32 (`npad` = `n`, or `n` rounded up to the tile's `t`
/// when `direct`): the wrapper gets `npad` from a new `pub(crate) fn gemm_id_rows(client, w, n,
/// n_active, has_xrows) -> Result<usize>` (the `direct` + `gemm_tile` lines, shared with the
/// `_into`), allocates `[npad, rows]` and keeps the `[n, rows]` direct view.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_id_into(
    w: &BankRef,
    x: &CubeTensor,
    xrows: Option<&CubeTensor>,
    tab: &CubeTensor,
    [n, n_active, max_count, typical]: [usize; 4],
    out: &CubeTensor,
) -> Result<()> {
    let a = [
        w.fmt,
        w.rows as u32,
        w.cols as u32,
        w.rb as u32,
        w.stride as u32,
        u32::from(xrows.is_some()),
        n as u32,
        n_active as u32,
        max_count as u32,
        typical as u32,
    ];
    let _t = konyok_backend::ltrace::scope("q.moe_cube_gemm_id", &a);
    let client = w.words.client.clone();
    let k = w.cols;
    let direct = xrows.is_none() && n_active == 1 && crate::knobs::moe::get().q8_direct;
    let (shape, mma) = gemm_tile(&client, typical, k, direct)
        .ok_or_else(|| Error::Unsupported("moe GEMM-id: no half cmma here".into()))?;
    let hw = client.properties().hardware.clone();
    let max_units = hw.max_units_per_cube.min(hw.max_cube_dim.0);
    let l = shape
        .launch(
            mma,
            hw.plane_size_min.max(1),
            hw.plane_size_max.max(1),
            max_units,
            hw.max_shared_memory_size,
        )
        .ok_or_else(|| {
            Error::InvalidInput(format!("moe GEMM-id: {shape} does not fit this device"))
        })?;
    let smem = gemm_smem(&shape, direct);
    if smem > hw.max_shared_memory_size
        || k % shape.ks != 0
        || shape.ks % 16 != 0
        || w.rows % l.n != 0
    {
        return Err(Error::InvalidInput(format!(
            "moe GEMM-id: {shape} for {}x{k} ({smem} B shared)",
            w.rows
        )));
    }
    let _ = max_count;
    let npad = if direct {
        n.div_ceil(shape.t) * shape.t
    } else {
        n
    };
    if out.meta.shape().num_elements() < npad * w.rows {
        return Err(Error::InvalidInput(format!(
            "moe GEMM-id: out holds {} values, the launch writes {npad}x{}",
            out.meta.shape().num_elements(),
            w.rows
        )));
    }
    let tunits = n_active.next_power_of_two().clamp(32, 1024);
    if n_active > tunits {
        return Err(Error::InvalidInput(format!(
            "moe GEMM-id: {n_active} experts"
        )));
    }
    let tstart = kernel_output(
        client.clone(),
        x.device.clone(),
        [n_active + 1].into(),
        DType::I32,
    );
    let tiles = n.div_ceil(shape.t) + n_active;
    let tmap = kernel_output(client.clone(), x.device.clone(), [tiles].into(), DType::I32);
    // SAFETY: one cube of `tunits` ≥ n_active units; unit i < n_active reads tab[3i + 2] and writes
    unsafe {
        moe_tiles::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(u32s(tunits, "units")?),
            tab.clone().into_tensor_arg(),
            tstart.clone().into_tensor_arg(),
            tmap.clone().into_tensor_arg(),
            u32s(n_active, "experts")?,
            u32s(shape.t, "tile")?,
            tunits,
        );
    }
    let gx = tiles.min(65_535);
    let gz = tiles.div_ceil(gx);
    let xr = xrows.cloned().unwrap_or_else(|| tab.clone());
    // SAFETY: cube (X, Y, z) reads tab[3z..3z+3] = (e, start, count) with start + count ≤ n and e
    unsafe {
        moe_gemm_id::launch_unchecked(
            &client,
            CubeCount::Static(
                u32s(gx, "token tiles")?,
                u32s(w.rows.div_ceil(shape.r), "row tiles")?,
                u32s(gz, "token tiles")?,
            ),
            CubeDim::new_1d(u32s(l.units, "units")?),
            w.words.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            xr.into_tensor_arg(),
            tab.clone().into_tensor_arg(),
            tstart.into_tensor_arg(),
            tmap.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32s(n_active, "experts")?,
            u32s(w.rows, "rows")?,
            u32s(k, "cols")?,
            u32s(w.rb, "row bytes")?,
            u32s(w.stride, "expert bytes")?,
            w.fmt,
            xrows.is_some(),
            l.m,
            l.n,
            l.kf,
            l.bt,
            l.br,
            shape.pt,
            shape.pr,
            shape.ks,
            l.units,
            l.vpp,
            direct,
        );
    }
    Ok(())
}

/// The rows of the GEMM-id output the wrapper allocates: `n`, or `n` padded up to the tile's `t`
/// when the launch is `direct` — the `direct` + `gemm_tile` lines of [`gemm_id`], as in
/// [`gemm_id_into`]. `typical` is no parameter: it picks `t` between 16 and 64 only where `direct`
/// is off (`npad = n` there), and where `direct` is on the dense tile's `t` (`KONYOK_Q8_CTILE`, else
/// 128) does not depend on it (as [`gemm_ok`]'s call, which passes a dummy `typical`).
pub(crate) fn gemm_id_rows(
    client: &cubecl::client::Client,
    w: &BankRef,
    n: usize,
    n_active: usize,
    has_xrows: bool,
) -> Result<usize> {
    let k = w.cols;
    let direct = !has_xrows && n_active == 1 && crate::knobs::moe::get().q8_direct;
    let (shape, _) = gemm_tile(client, 0, k, direct)
        .ok_or_else(|| Error::Unsupported("moe GEMM-id: no half cmma here".into()))?;
    Ok(if direct {
        n.div_ceil(shape.t) * shape.t
    } else {
        n
    })
}

/// M4-S7p, `q.moe_cube_gemm_q8`, a = `[swiglu, w (or gate) bank, (up bank when swiglu),
/// has_xrows, n, n_active, typical]` (`swiglu` = `up.is_some()`); moved from `gemm_id_q8_on`
/// (`moe_cube.rs:2688–2783`: the `q8s_shape` branch → `q8s_into(..)` (M4-S7q; no scope of its
/// own), `q8_tile`, the K-stage shrink, `shape_ok` / smem / pair / expert checks, the
/// `moe_tiles` pre-pass `:2729` with its scratch, `moe_gemm_q8` `:2752`). [`gemm_id_q8`] and
/// [`gemm_id_q8_swiglu`] (its `pair_ok` test stays there) become allocation + this. `x` = the
/// [`Q8Act`] of [`quant_q8`]; `out` `[n, w.rows]` F32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_id_q8_into(
    w: &BankRef,
    up: Option<&BankRef>,
    x: &Q8Act,
    xrows: Option<&CubeTensor>,
    tab: &CubeTensor,
    [n, n_active, typical]: [usize; 3],
    out: &CubeTensor,
) -> Result<()> {
    let mut a: Vec<u32> = vec![
        u32::from(up.is_some()),
        w.fmt,
        w.rows as u32,
        w.cols as u32,
        w.rb as u32,
        w.stride as u32,
    ];
    if let Some(u) = up {
        a.extend([
            u.fmt,
            u.rows as u32,
            u.cols as u32,
            u.rb as u32,
            u.stride as u32,
        ]);
    }
    a.extend([
        u32::from(xrows.is_some()),
        n as u32,
        n_active as u32,
        typical as u32,
    ]);
    let _t = konyok_backend::ltrace::scope("q.moe_cube_gemm_q8", &a);
    let client = x.xq.client.clone();
    let k = w.cols;
    if let Some((tt, tm)) = q8s_shape(w, x, typical) {
        return q8s_into(
            w,
            up,
            x,
            xrows,
            tab,
            [n, n_active, tt, if up.is_some() { 2 } else { tm }],
            out,
        );
    }
    let (tt, tr, mut ks, tm) = q8_tile(typical, k);
    const UNITS: usize = 256;
    let smem_of = |ks: usize| {
        4 * (tr * (ks / 4 + 4) + 2 * tr * (ks / 16) + tt * (ks / 4) + 2 * tt * (ks / 32))
    };
    while ks > 32 && smem_of(ks) > client.properties().hardware.max_shared_memory_size {
        ks /= 2;
    }
    let qk = qk_of(w.fmt);
    let shape_ok = x.k == k
        && ks % 32 == 0
        && k % ks == 0
        && (ks <= qk && qk % ks == 0 || ks % qk == 0)
        && (1..=8).contains(&tm)
        && tr % tm == 0
        && UNITS % (tr / tm) == 0
        && tt % (UNITS / (tr / tm)) == 0;
    let smem = smem_of(ks);
    if !fmt_ok(w.fmt, k) || !shape_ok || smem > client.properties().hardware.max_shared_memory_size
    {
        return Err(Error::InvalidInput(format!(
            "moe GEMM-id q8: tile {tt}x{tr} k{ks} for {}x{k} fmt {}",
            w.rows, w.fmt
        )));
    }
    let vec_ok = q8_vec_ok(w);
    let pair = up.is_some();
    if pair
        && !(vec_ok
            && ks == 128
            && tr * 2 == UNITS
            && tm % 2 == 0
            && (w.fmt == FMT_Q4K || w.fmt == FMT_Q5K))
    {
        return Err(Error::InvalidInput(format!(
            "moe GEMM-id q8 pair: tile {tt}x{tr} k{ks} fmt {}",
            w.fmt
        )));
    }
    let tunits = n_active.next_power_of_two().clamp(32, 1024);
    if n_active > tunits {
        return Err(Error::InvalidInput(format!(
            "moe GEMM-id q8: {n_active} experts"
        )));
    }
    let tstart = kernel_output(
        client.clone(),
        x.xq.device.clone(),
        [n_active + 1].into(),
        DType::I32,
    );
    let tiles = n.div_ceil(tt) + n_active;
    let tmap = kernel_output(
        client.clone(),
        x.xq.device.clone(),
        [tiles].into(),
        DType::I32,
    );
    // SAFETY: as in `gemm_id` (one cube of `tunits` ≥ n_active units, tmap of n/T + n_active).
    unsafe {
        moe_tiles::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(u32s(tunits, "units")?),
            tab.clone().into_tensor_arg(),
            tstart.clone().into_tensor_arg(),
            tmap.clone().into_tensor_arg(),
            u32s(n_active, "experts")?,
            u32s(tt, "tile")?,
            tunits,
        );
    }
    let gx = tiles.min(65_535);
    let gz = tiles.div_ceil(gx);
    let xr = xrows.cloned().unwrap_or_else(|| tab.clone());
    // SAFETY: cube (X, Y, z) reads tab[3zz..3zz+3] = (e, start, count) of its tile's expert; weight
    unsafe {
        moe_gemm_q8::launch_unchecked(
            &client,
            CubeCount::Static(
                u32s(gx, "token tiles")?,
                u32s(w.rows.div_ceil(if pair { tr / 2 } else { tr }), "row tiles")?,
                u32s(gz, "token tiles")?,
            ),
            CubeDim::new_1d(UNITS as u32),
            w.words.clone().into_tensor_arg(),
            w.words.clone().into_tensor_arg(),
            up.unwrap_or(w).words.clone().into_tensor_arg(),
            x.xq.clone().into_tensor_arg(),
            x.xs.clone().into_tensor_arg(),
            xr.into_tensor_arg(),
            tab.clone().into_tensor_arg(),
            tstart.into_tensor_arg(),
            tmap.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32s(n_active, "experts")?,
            u32s(w.rows, "rows")?,
            u32s(k, "cols")?,
            u32s(w.rb, "row bytes")?,
            u32s(w.stride, "expert bytes")?,
            w.fmt,
            xrows.is_some(),
            tt,
            tr,
            ks,
            tm,
            UNITS,
            vec_ok,
            pair,
        );
    }
    Ok(())
}

/// M4-S7q, no scope (reached through [`gemm_id_q8_into`], whose `q.moe_cube_gemm_q8` scope is
/// open); moved from `gemm_id_q8s` (`moe_cube.rs:2817–2894`: the pair check, `bps`, `nbuf`, the
/// smem / expert checks, the `moe_tiles` pre-pass `:2843` with its scratch, `moe_gemm_q8s`
/// `:2866`). `[tt, tm]` from `q8s_shape` (`tm` = 2 for a pair, as the caller passes it now);
/// `out` `[n, w.rows]` F32. `gemm_id_q8s` itself is deleted (its one caller becomes this).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn q8s_into(
    w: &BankRef,
    w2: Option<&BankRef>,
    x: &Q8Act,
    xrows: Option<&CubeTensor>,
    tab: &CubeTensor,
    [n, n_active, tt, tm]: [usize; 4],
    out: &CubeTensor,
) -> Result<()> {
    let client = x.xq.client.clone();
    let k = w.cols;
    let pair = w2.is_some();
    if let Some(u) = w2
        && (u.fmt, u.rows, u.cols, u.rb, u.stride) != (w.fmt, w.rows, w.cols, w.rb, w.stride)
    {
        return Err(Error::InvalidInput(
            "moe GEMM-id q8s pair: banks differ".into(),
        ));
    }
    let bps = if k == 512 && !crate::knobs::moe::get().q8s_bps {
        2
    } else {
        1
    };
    let nbuf = if k == 256 * bps { 1 } else { 2 };
    let smem = nbuf * tt * bps * (20 * 16 + 4 * 16);
    if smem > client.properties().hardware.max_shared_memory_size {
        return Err(Error::InvalidInput(format!(
            "moe GEMM-id q8s: {smem} B shared"
        )));
    }
    let tunits = n_active.next_power_of_two().clamp(32, 1024);
    if n_active > tunits {
        return Err(Error::InvalidInput(format!(
            "moe GEMM-id q8s: {n_active} experts"
        )));
    }
    let tstart = kernel_output(
        client.clone(),
        x.xq.device.clone(),
        [n_active + 1].into(),
        DType::I32,
    );
    let tiles = n.div_ceil(tt) + n_active;
    let tmap = kernel_output(
        client.clone(),
        x.xq.device.clone(),
        [tiles].into(),
        DType::I32,
    );
    // SAFETY: as in `gemm_id` (one cube of `tunits` ≥ n_active units, tmap of n/T + n_active).
    unsafe {
        moe_tiles::launch_unchecked(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(u32s(tunits, "units")?),
            tab.clone().into_tensor_arg(),
            tstart.clone().into_tensor_arg(),
            tmap.clone().into_tensor_arg(),
            u32s(n_active, "experts")?,
            u32s(tt, "tile")?,
            tunits,
        );
    }
    let gx = tiles.min(65_535);
    let gz = tiles.div_ceil(gx);
    let rpc = if pair { 64 / bps } else { 64 / bps * tm };
    let xr = xrows.cloned().unwrap_or_else(|| tab.clone());
    // SAFETY: cube (X, Y, z) reads tab[3zz..3zz+3] = (e, start, count) of its tile's expert; the
    unsafe {
        moe_gemm_q8s::launch_unchecked(
            &client,
            CubeCount::Static(
                u32s(gx, "token tiles")?,
                u32s(w.rows.div_ceil(rpc), "row tiles")?,
                u32s(gz, "token tiles")?,
            ),
            CubeDim::new_1d(256),
            w.words.clone().into_tensor_arg(),
            w2.unwrap_or(w).words.clone().into_tensor_arg(),
            x.xq.clone().into_tensor_arg(),
            x.xs.clone().into_tensor_arg(),
            xr.into_tensor_arg(),
            tab.clone().into_tensor_arg(),
            tstart.into_tensor_arg(),
            tmap.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32s(n_active, "experts")?,
            u32s(w.rows, "rows")?,
            u32s(k, "cols")?,
            u32s(w.rb, "row bytes")?,
            u32s(w.stride, "expert bytes")?,
            w.fmt,
            xrows.is_some(),
            tt,
            tm,
            pair,
            bps,
            nbuf,
        );
    }
    Ok(())
}

use super::kq_gemv_cube::{GemvFmt, dequant_row, random_weight};
use super::{to_cube, upload_words};
use burn::tensor::{Device, Int, Tensor as BTensor, TensorData};
use konyok_kernel::{Case, Config, Reference, Rng, Work};

/// Experts of a test / bench bank and slots per token (Qwen3.6-35B-A3B, as the hand-written
/// `moe-gemv` bench cases; every slot of a token reads the token's one input row).
const MOE_EXPERTS: usize = 256;
const MOE_TOPK: usize = 8;

/// Expert-id sets a bench cycles over (call `i` routes with set `i % MOE_ID_SETS`): the bank is
/// far past the system cache, but one set's experts are not, so a fixed routing would time warm
/// weights. Set 0 is the one the tests check.
const MOE_ID_SETS: usize = 32;

/// A plain-mode MoE GEMV case: a bank of [`MOE_EXPERTS`] random `rows × cols` experts
/// (`case.rows`, `case.cols`), `case.tokens` tokens of [`MOE_TOPK`] slots each, random expert ids
/// ([`MOE_ID_SETS`] sets).
#[derive(Debug)]
pub struct MoeGemvProblem {
    fmt: GemvFmt,
    rows: usize,
    k: usize,
    tokens: usize,
    w: Vec<u8>,
    x: Vec<f32>,
    ids: Vec<i32>,
    bank: BankRef,
    xc: CubeTensor,
    idc: Vec<CubeTensor>,
}

impl konyok_kernel::Problem for MoeGemvProblem {
    fn new(dev: &Device, case: &Case, rng: &mut Rng) -> Result<Self> {
        if !konyok_ops::cube::is_cube(dev) {
            return Err(Error::Unsupported("moe_gemv: not a cube device".into()));
        }
        let (fmt, id) = match case.fmt {
            "q8_0" => (GemvFmt::Q8_0, FMT_Q8),
            "q4_K" => (GemvFmt::Q4K, FMT_Q4K),
            "q5_K" => (GemvFmt::Q5K, FMT_Q5K),
            "q6_K" => (GemvFmt::Q6K, FMT_Q6K),
            f => return Err(Error::Unsupported(format!("moe_gemv: format {f}"))),
        };
        let (rows, k, tokens) = (case.rows, case.cols, case.tokens);
        if !fmt_ok(id, k) {
            return Err(Error::InvalidInput(format!("moe_gemv: {} x {k}", case.fmt)));
        }
        let w = random_weight(rng, fmt, MOE_EXPERTS * rows, k);
        let x = rng.activations(tokens * k);
        let nz = tokens * MOE_TOPK;
        let sets: Vec<Vec<i32>> = (0..MOE_ID_SETS)
            .map(|_| {
                (0..nz)
                    .map(|_| (rng.next_u64() % MOE_EXPERTS as u64) as i32)
                    .collect()
            })
            .collect();
        let ids = sets[0].clone();
        let words = to_cube(upload_words(&w, dev), "moe bank")?;
        if !runs_on(&words.client) {
            return Err(Error::Unsupported(
                "moe_gemv: needs 32-lane planes and 256 units".into(),
            ));
        }
        let rb = k / qk_of(id) * bb_of(id);
        let bank = BankRef {
            words,
            fmt: id,
            rb,
            stride: rows * rb,
            rows,
            cols: k,
        };
        let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, k]), dev);
        let xc = super::into_contiguous(super::to_cube_f(xt, "moe x")?);
        let idc = sets
            .into_iter()
            .map(|v| {
                BTensor::<1, Int>::from_data(TensorData::new(v, [nz]), dev)
                    .try_into_primitive::<burn_cubecl::CubeBackend>()
                    .map_err(|_| Error::Unsupported("moe_gemv: not a cube tensor".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MoeGemvProblem {
            fmt,
            rows,
            k,
            tokens,
            w,
            x,
            ids,
            bank,
            xc,
            idc,
        })
    }

    fn launch(&self, config: Option<&Config>, i: u64) -> Result<CubeTensor> {
        let shape = match config {
            Some(c) => {
                let get = |n| {
                    c.get(MOE_GEMV_KNOBS, n)
                        .ok_or_else(|| Error::InvalidInput(c.label.clone()))
                };
                Some((get("groups")?, get("rpc")?))
            }
            None => None,
        };
        let nz = self.tokens * MOE_TOPK;
        let ids = &self.idc[i as usize % MOE_ID_SETS];
        with_gemv_shape(shape, || {
            gemv(&self.bank, None, &self.xc, ids, nz, MOE_TOPK, None, None)
        })
    }

    fn work(&self) -> Work {
        let z = self.tokens * MOE_TOPK;
        Work {
            bytes: (z * self.rows * self.bank.rb + 4 * (self.tokens * self.k + z * self.rows))
                as f64,
            flops: 0.0,
        }
    }
}

/// Per (slot, row): the f64 dot of the decoded row of the slot's expert with its token's x.
pub fn moe_gemv_reference(p: &MoeGemvProblem) -> Reference {
    let mut r = Reference::default();
    let rb = p.bank.rb;
    for (z, &e) in p.ids.iter().enumerate() {
        let xr = &p.x[(z / MOE_TOPK) * p.k..][..p.k];
        for row in 0..p.rows {
            let at = (e as usize * p.rows + row) * rb;
            let wr = dequant_row(p.fmt, &p.w[at..at + rb]);
            let (mut s, mut m) = (0f64, 0f64);
            for (&a, &b) in wr.iter().zip(xr) {
                s += a * f64::from(b);
                m += (a * f64::from(b)).abs();
            }
            r.exact.push(s);
            r.mag.push(m.max(1e-30));
        }
    }
    r
}

#[cfg(test)]
#[path = "moe_cube_s7_tests.rs"]
mod s7_tests;

#[cfg(test)]
mod route_nan_tests {
    use super::*;

    type Cb = konyok_backend::burn_cubecl::CubeBackend;

    /// A NaN router logit (one in row 0, all of row 1) must not make the router emit an expert
    /// id past `e`: the expert GEMMs would read outside the bank. Like `q_route` / `ds_route` on
    /// Metal, such a slot gets expert 0 with weight 0; the finite row 2 keeps finite weights.
    #[test]
    fn nan_logits_give_in_range_ids() {
        let _ = konyok_core::link_plugins!(konyok_backend_cuda);
        let (t, e, k) = (3usize, 40usize, 4usize);
        let mut lg: Vec<f32> = (0..t * e).map(|i| ((i * 37) % 11) as f32 * 0.1).collect();
        lg[5] = f32::NAN;
        for v in &mut lg[e..2 * e] {
            *v = f32::NAN;
        }
        for (spec, dev) in konyok_kernel::devices() {
            let logits = BTensor::<2>::from_data(TensorData::new(lg.clone(), [t, e]), &dev)
                .try_into_primitive::<Cb>()
                .unwrap();
            let (ids, wts) = route(&logits, t, e, k, true, 1.0).unwrap();
            let ids: Vec<i32> = words(&ids).into_iter().map(|w| w as i32).collect();
            let wts: Vec<f32> = words(&wts).into_iter().map(f32::from_bits).collect();
            for (s, &id) in ids.iter().enumerate() {
                assert!(
                    (0..e as i32).contains(&id),
                    "{spec}: slot {s} got expert {id} (e = {e}), ids {ids:?}"
                );
            }
            assert!(
                wts[2 * k..].iter().all(|w| w.is_finite() && *w >= 0.0),
                "{spec}: {wts:?}"
            );
        }
    }

    fn words(t: &CubeTensor) -> Vec<u32> {
        let b = t.client.read_one(t.handle.clone()).unwrap().to_vec();
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}
