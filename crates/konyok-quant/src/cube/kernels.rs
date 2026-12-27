// SPDX-License-Identifier: Apache-2.0

//! The `#[cube]` kernels (one source for CUDA, ROCm, Metal, Vulkan and the CubeCL CPU runtime).
//!
//! Weights stay in their ggml block layout, uploaded as little-endian u32 words in an I32 tensor
//! (`bytemuck` cast, no value conversion); kernels read bytes out of the words and decode in
//! registers — f32 weights are never materialised. Activations are either f32 (`F32` mode) or
//! Q8_1-quantised on the device (`Q8` mode: `xq` codes packed four signed bytes per i32 word, ggml's
//! `qs` byte order, + `xd` f16-rounded scales per 32).
//!
//! Outputs are allocated contiguous (`konyok_backend::kernel_output`) and indexed linearly: CubeCL's
//! default "optimized" allocation pads rows on CUDA/ROCm (see konyok-backend's `kernel_out`).
//!
//! Float order (documented, mirrored bit for bit by the host twins in `super::order`):
//! * GEMV (≤ 8 tokens): ggml MMVQ's — thread `tid` of `32·nwarps` accumulates units
//!   `tid, tid + 32·nwarps, …` (`tmp = fma(scale, isum, tmp)` in Q8 mode, `tmp = fma(w, x, tmp)` per
//!   element in F32 mode), warp partials summed in warp order into lanes 0..31, then the xor
//!   butterfly 16, 8, 4, 2, 1 — so Q8 mode equals `cuda_emu::mmvq_row` exactly.
//! * GEMM (> 8 tokens): per output, chunks of 32 along K in order; Q8 mode
//!   `acc = fma(d_w·d_a, isum_chunk, acc)`, F32 mode `acc = fma(w, x, acc)` element by element.
//!   The integer `isum_chunk` is exact whatever the order of its 32 products (Q8 mode computes it
//!   with packed `dp4a`; register-tiled, see [`qgemm_q8`]).
//!
//! No fast-math: division in the activation quantiser is IEEE (CubeCL's default), FMAs are explicit.

#![allow(clippy::manual_is_multiple_of, clippy::manual_range_contains)]

use cubecl::prelude::cmma::MatrixIdent;
use cubecl::prelude::*;
use konyok_backend::cubecl;

/// Codec kinds (comptime): 2-bit affine (`group` values per f16 scale) or Q8_0.
pub const KIND_AFFINE2: u32 = 0;
pub const KIND_SYMINT8: u32 = 1;
/// Activation modes (comptime).
pub const MODE_Q8: u32 = 0;
pub const MODE_F32: u32 = 1;
/// Largest token count the GEMV kernel handles (MMVQ's `ncols_dst` range).
pub const GEMV_MAX_TOKENS: usize = 8;
/// Most virtual MMVQ threads per cube (`32 · nwarps`, nwarps ≤ 4).
pub const GEMV_MAX_THREADS: usize = 128;
/// GEMM (> 8 tokens): output rows per cube (8 row groups × [`GEMM_TR`] rows per thread).
pub const GEMM_ROWS: usize = 64;
/// GEMM: rows per thread (row `ty + 8·i`, i < GEMM_TR).
pub const GEMM_TR: usize = 8;
/// GEMM: most rows one thread may own (`qgemm_f32` takes it as a comptime parameter; fewer rows per
/// thread means more warps per cube).
pub const GEMM_MAX_TR: usize = 16;
/// GEMM: threads per cube (16 token lanes × 8 row groups; virtual where a cube has fewer units).
pub const GEMM_THREADS: usize = 128;
/// F32-mode GEMM: threads per cube on a GPU that allows it (16 token lanes × 32 row groups, 16
/// warps — see [`qgemm_f32`] on why the extra warps pay for themselves).
pub const GEMM_F32_THREADS: usize = 512;
/// GEMM: largest tokens-per-thread factor `tt` (a cube covers `16·tt` tokens; tt ∈ {1, 2, 4, 8}).
pub const GEMM_MAX_TT: usize = 8;
/// GEMM, Q8 mode: 32-value chunks per shared-memory stage.
pub const GEMM_KC: usize = 4;
/// GEMM: shared-memory row stride in words (`GEMM_KC·8` words + 1 of padding: no bank conflicts).
pub const GEMM_WSTRIDE: usize = GEMM_KC * 8 + 1;

/// Byte `off` of the packed weight words.
#[cube]
fn byte_at(w: &Tensor<i32>, off: usize) -> u32 {
    let word = u32::reinterpret(w[off / 4]);
    (word >> (((off % 4) * 8) as u32)) & 0xFF
}

/// The 32-bit little-endian word starting at byte `off` (`off` even: one or two words read).
#[cube]
pub(crate) fn word_at_even(w: &Tensor<i32>, off: usize) -> u32 {
    let lo = u32::reinterpret(w[off / 4]);
    let mut out = lo;
    if off % 4 != 0 {
        let hi = u32::reinterpret(w[off / 4 + 1]);
        out = (lo >> 16) | (hi << 16);
    }
    out
}

/// IEEE f16 bits → f32 (exact; normals by re-biasing, subnormals as `m · 2⁻²⁴`).
#[cube]
pub fn f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1F;
    let man = h & 0x3FF;
    let mut bits = (sign << 31) | ((exp + 112) << 23) | (man << 13);
    if exp == 31 {
        bits = (sign << 31) | 0x7F80_0000u32 | (man << 13);
    }
    let mut out = f32::reinterpret(bits);
    if exp == 0 {
        let mag = f32::cast_from(man) * 5.9604645e-8f32;
        out = mag;
        if sign == 1 {
            out = -mag;
        }
    }
    out
}

/// Half `hi` (0 = low 16 bits, 1 = high) of `word` as an IEEE f16, widened to f32 by the GPU's
/// own conversion (r4-gemv): exact for every f16 (normals, subnormals, ±0, ±inf; NaN stays NaN),
/// so the same value as [`f16_bits_to_f32`] — one conversion instead of ~20 integer ops and
/// selects per scale. For the Metal pair GEMVs (`f16` in the shader); checked against
/// [`f16_bits_to_f32`] over all 65 536 patterns (`f16_conversion_is_exact`).
#[cube]
pub fn f16_half_to_f32(word: u32, hi: u32) -> f32 {
    let h = (word >> (16 * hi)) & 0xFFFF;
    f32::cast_from(half::f16::reinterpret(u16::cast_from(h)))
}

/// Tests: `out[i] = f16_half_to_f32(w[i/2], i%2)` and `out2[i] = f16_bits_to_f32(...)`.
#[cube(launch_unchecked)]
pub fn f16_conv_probe(w: &Tensor<i32>, out: &mut Tensor<f32>, out2: &mut Tensor<f32>, n: u32) {
    let i =
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM as usize + UNIT_POS as usize;
    if i < n as usize {
        let word = u32::reinterpret(w[i / 2]);
        let hi = (i % 2) as u32;
        out[i] = f16_half_to_f32(word, hi);
        out2[i] = f16_bits_to_f32((word >> (16 * hi)) & 0xFFFF);
    }
}

/// The f16 scale at byte `off` (`off` even).
#[cube]
pub(crate) fn f16_at(w: &Tensor<i32>, off: usize) -> f32 {
    let word = u32::reinterpret(w[off / 4]);
    f16_bits_to_f32((word >> (((off % 4) * 8) as u32)) & 0xFFFF)
}

/// [`f16_at`], with `hw` by the hardware f16 → f32 conversion: the same value (both are exact),
/// one conversion instead of the integer re-biasing and its two branches. The universal GEMV
/// reads one scale per 16 weights per row, so on CUDA the integer version was ~15 % of its time.
/// `hw` needs f16 in the runtime ([`super::universal::hw_f16`]).
#[cube]
#[allow(unused_assignments)]
pub(crate) fn f16_at_sel(w: &Tensor<i32>, off: usize, #[comptime] hw: bool) -> f32 {
    let mut v = 0.0f32;
    if comptime![hw] {
        let word = u32::reinterpret(w[off / 4]);
        let bits = (word >> (((off % 4) * 8) as u32)) & 0xFFFF;
        v = f32::cast_from(half::f16::reinterpret(u16::cast_from(bits)));
    } else {
        v = f16_at(w, off);
    }
    v
}

/// Round a non-negative finite f32 to the nearest f16 value (ties to even), returned as f32 —
/// what `half2(d, s)` stores and the dot kernels read back. Pure integer/f32 arithmetic, so it runs
/// on runtimes without f16 support.
#[cube]
pub fn round_to_f16(v: f32) -> f32 {
    let bits = u32::reinterpret(v);
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mut out = f32::reinterpret(0x7F80_0000u32);
    if exp >= -14 && exp <= 15 {
        let rem = bits & 0x1FFF;
        let mut r = bits & 0xFFFF_E000u32;
        if rem > 0x1000 || (rem == 0x1000 && (bits & 0x2000) != 0) {
            r += 0x2000;
        }
        out = f32::reinterpret(r);
        if out > 65504.0 {
            out = f32::reinterpret(0x7F80_0000u32);
        }
    } else if exp < -14 {
        let s = v * 16777216.0f32;
        let n = f32::floor(s);
        let f = s - n;
        let mut q = n;
        if f > 0.5 || (f == 0.5 && (u32::cast_from(n) & 1) == 1) {
            q = n + 1.0;
        }
        out = q * 5.9604645e-8f32;
    }
    out
}

/// C `roundf` (half away from zero) to i32.
#[cube]
pub(crate) fn roundf_i32(v: f32) -> i32 {
    let a = f32::abs(v);
    let n = f32::floor(a);
    let mut r = n;
    if a - n >= 0.5 {
        r = n + 1.0;
    }
    let ri = i32::cast_from(r);
    let mut out = ri;
    if v < 0.0 {
        out = -ri;
    }
    out
}

/// Signed byte `i` (0..4) of a packed word (two's complement, branch-free).
#[cube]
fn sbyte(word: u32, i: u32) -> i32 {
    (((word >> (8 * i)) & 0xFF) ^ 0x80) as i32 - 128
}

/// ggml CUDA `quantize_q8_1`: one unit per 32-value block (`n_blocks` = T·K/32). The 32 codes are
/// stored PACKED, four signed bytes per i32 word little-endian (`xq[8·blk + m]` holds codes
/// `4m..4m+4`, ggml's `block_q8_1::qs` byte order), so the dot kernels read 8 words per chunk.
#[cube(launch_unchecked)]
pub fn q8_1_quantize(x: &Tensor<f32>, xq: &mut Tensor<i32>, xd: &mut Tensor<f32>, n_blocks: u32) {
    let blk = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM_X as usize
        + UNIT_POS_X as usize;
    if blk < n_blocks as usize {
        let base = blk * 32;
        let mut amax = 0.0f32;
        #[unroll]
        for j in 0..32usize {
            let a = f32::abs(x[base + j]);
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0f32;
        #[unroll]
        for m in 0..8usize {
            let mut word = 0u32;
            #[unroll]
            for i in 0..4usize {
                let mut q = 0i32;
                if amax != 0.0 {
                    q = roundf_i32(x[base + 4 * m + i] / d);
                }
                word |= (u32::reinterpret(q) & 0xFF) << (8 * i as u32);
            }
            xq[blk * 8 + m] = i32::reinterpret(word);
        }
        xd[blk] = round_to_f16(d);
    }
}

/// Code `j` (0..32) of the chunk whose two code words are `w0`, `w1`, minus 1.
#[cube]
fn affine_code(w0: u32, w1: u32, j: usize) -> i32 {
    let mut word = w0;
    if j >= 16 {
        word = w1;
    }
    ((word >> ((2 * (j % 16)) as u32)) & 3) as i32 - 1
}

/// Exact `Σ (code − 1) · q` over a 32-value chunk whose 8 code bytes start at byte `off` (even),
/// against the packed activation words `xq[xw..xw + 8]`.
#[cube]
fn affine_isum(w: &Tensor<i32>, off: usize, xq: &Tensor<i32>, xw: usize) -> i32 {
    let w0 = word_at_even(w, off);
    let w1 = word_at_even(w, off + 4);
    let mut isum = 0i32;
    #[unroll]
    for m in 0..8usize {
        let mut wsrc = w0;
        if m >= 4 {
            wsrc = w1;
        }
        let wb = (wsrc >> (8 * (m % 4)) as u32) & 0xFF;
        let a = u32::reinterpret(xq[xw + m]);
        #[unroll]
        for i in 0..4u32 {
            isum += (((wb >> (2 * i)) & 3) as i32 - 1) * sbyte(a, i);
        }
    }
    isum
}

/// F32 mode: `acc = fma((code − 1)·d_w, x, acc)` over the chunk, element by element.
#[cube]
fn affine_fma(
    w: &Tensor<i32>,
    off: usize,
    dw: f32,
    x: &Tensor<f32>,
    xbase: usize,
    acc: f32,
) -> f32 {
    let w0 = word_at_even(w, off);
    let w1 = word_at_even(w, off + 4);
    let mut a = acc;
    #[unroll]
    for j in 0..32usize {
        a = fma(f32::cast_from(affine_code(w0, w1, j)) * dw, x[xbase + j], a);
    }
    a
}

/// Signed byte `j` (0..8) of the two words `w0`, `w1`.
#[cube]
fn i8_code(w0: u32, w1: u32, j: usize) -> i32 {
    let mut word = w0;
    if j >= 4 {
        word = w1;
    }
    sbyte(word, (j % 4) as u32)
}

/// Exact Q8_0 dot over the 8 values whose bytes start at byte `off` (even), against the packed
/// activation words `xq[xw..xw + 2]`.
#[cube]
fn symint8_isum(w: &Tensor<i32>, off: usize, xq: &Tensor<i32>, xw: usize) -> i32 {
    let w0 = word_at_even(w, off);
    let w1 = word_at_even(w, off + 4);
    let a0 = u32::reinterpret(xq[xw]);
    let a1 = u32::reinterpret(xq[xw + 1]);
    let mut isum = 0i32;
    #[unroll]
    for i in 0..4u32 {
        isum += sbyte(w0, i) * sbyte(a0, i);
    }
    #[unroll]
    for i in 0..4u32 {
        isum += sbyte(w1, i) * sbyte(a1, i);
    }
    isum
}

/// F32 mode over the same 8 values.
#[cube]
fn symint8_fma(
    w: &Tensor<i32>,
    off: usize,
    dw: f32,
    x: &Tensor<f32>,
    xbase: usize,
    acc: f32,
) -> f32 {
    let w0 = word_at_even(w, off);
    let w1 = word_at_even(w, off + 4);
    let mut a = acc;
    #[unroll]
    for j in 0..8usize {
        a = fma(f32::cast_from(i8_code(w0, w1, j)) * dw, x[xbase + j], a);
    }
    a
}

/// Fused dequant + GEMV in ggml MMVQ order: one cube per output row, all `tokens` (≤ 8, comptime) of
/// the batch, `out[t·rows + r]`. The `32·nwarps` MMVQ threads are *virtual*: unit `i` of a cube of
/// `CUBE_DIM_X` runs virtual threads `i, i + CUBE_DIM_X, …` (exactly one each on a GPU launched with
/// `32·nwarps` units; several on the CPU runtime, which caps units per cube at the core count), so
/// the float order does not depend on the runtime. A virtual thread accumulates its units in
/// registers (one per token) and parks the partials in shared memory; then the warp partials are
/// summed in warp order into 32 lanes per token and the xor butterfly 16, 8, 4, 2, 1 runs — each
/// step one addition per (token, lane) spread over the units, one `sync_cube` per step (the same
/// additions `warp_reduce_sum` performs; lane 0 is written).
///
/// Launched unchecked: the host validates every extent (`launch`), the weight words carry two words of
/// padding for the 8-byte reads, and every index is below its tensor's length by construction.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv(
    w: &Tensor<i32>,
    xq: &Tensor<i32>,
    xd: &Tensor<f32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] tokens: usize,
    #[comptime] nwarps: usize,
    #[comptime] kind: u32,
    #[comptime] mode: u32,
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let nthreads = comptime![32 * nwarps];
    let sub = (group / 32) as usize;
    let bb = (2 + group / 4) as usize;
    let k = k as usize;
    let rows = rows as usize;
    let kb = k / 32;
    let mut part = Shared::<[f32]>::new_slice(comptime![GEMV_MAX_THREADS * GEMV_MAX_TOKENS]);
    let mut lane = Shared::<[f32]>::new_slice(comptime![64 * GEMV_MAX_TOKENS]);
    let unit = comptime![if kind == KIND_AFFINE2 { 32u32 } else { 8u32 }] as usize;
    let units = k / unit;
    let row0 = r * row_bytes as usize;
    let mut vt = UNIT_POS_X as usize;
    while vt < nthreads {
        let mut acc = Array::<f32>::new(tokens);
        #[unroll]
        for t in 0..tokens {
            acc[t] = 0.0f32;
        }
        if r < rows {
            let mut u = vt;
            while u < units {
                if comptime![kind == KIND_AFFINE2] {
                    let b = u / sub;
                    let kk = u % sub;
                    let base = row0 + b * bb;
                    let dw = f16_at(w, base);
                    #[unroll]
                    for t in 0..tokens {
                        if comptime![mode == MODE_Q8] {
                            let isum = affine_isum(w, base + 2 + 8 * kk, xq, (t * kb + u) * 8);
                            let scale = dw * xd[t * kb + u];
                            acc[t] = fma(scale, f32::cast_from(isum), acc[t]);
                        } else {
                            acc[t] =
                                affine_fma(w, base + 2 + 8 * kk, dw, x, t * k + u * 32, acc[t]);
                        }
                    }
                } else {
                    let b = u / 4;
                    let p = u % 4;
                    let base = row0 + b * 34;
                    let dw = f16_at(w, base);
                    #[unroll]
                    for t in 0..tokens {
                        if comptime![mode == MODE_Q8] {
                            let isum =
                                symint8_isum(w, base + 2 + 8 * p, xq, (t * kb + b) * 8 + 2 * p);
                            let scale = dw * xd[t * kb + b];
                            acc[t] = fma(scale, f32::cast_from(isum), acc[t]);
                        } else {
                            acc[t] = symint8_fma(w, base + 2 + 8 * p, dw, x, t * k + u * 8, acc[t]);
                        }
                    }
                }
                u += nthreads;
            }
        }
        #[unroll]
        for t in 0..tokens {
            part[t * nthreads + vt] = acc[t];
        }
        vt += CUBE_DIM_X as usize;
    }
    sync_cube();
    let nl = comptime![32 * tokens];
    let mut i = UNIT_POS_X as usize;
    while i < nl {
        let t = i / 32;
        let l = i % 32;
        let mut v = part[t * nthreads + l];
        #[unroll]
        for wp in 1..nwarps {
            v += part[t * nthreads + 32 * wp + l];
        }
        lane[t * 64 + l] = v;
        i += CUBE_DIM_X as usize;
    }
    sync_cube();
    #[unroll]
    for step in 0..5u32 {
        let off = comptime![16usize] >> step as usize;
        let src = (step % 2) as usize * 32;
        let dst = 32 - src;
        let mut i = UNIT_POS_X as usize;
        while i < nl {
            let t = i / 32;
            let l = i % 32;
            lane[t * 64 + dst + l] = lane[t * 64 + src + l] + lane[t * 64 + src + (l ^ off)];
            i += CUBE_DIM_X as usize;
        }
        sync_cube();
    }
    let mut t = UNIT_POS_X as usize;
    while t < tokens {
        if r < rows {
            out[t * rows + r] = lane[t * 64 + 32];
        }
        t += CUBE_DIM_X as usize;
    }
}

/// Four packed Q8_1 code words (16 codes) per 128-bit load.
pub type Xq4 = Vector<i32, Const<4>>;

/// [`affine_isum`] against the packed activation words read as two 128-bit vectors
/// `xq4[x4]`, `xq4[x4 + 1]` (the same 8 words, the same exact integer sum).
#[cube]
fn affine_isum4(w: &Tensor<i32>, off: usize, xq4: &Tensor<Xq4>, x4: usize) -> i32 {
    let w0 = word_at_even(w, off);
    let w1 = word_at_even(w, off + 4);
    let a = xq4[x4];
    let b = xq4[x4 + 1];
    let mut isum = 0i32;
    #[unroll]
    for m in 0..4usize {
        let wb0 = (w0 >> (8 * m) as u32) & 0xFF;
        let wb1 = (w1 >> (8 * m) as u32) & 0xFF;
        let a0 = u32::reinterpret(a.extract_dynamic(m));
        let a1 = u32::reinterpret(b.extract_dynamic(m));
        #[unroll]
        for i in 0..4u32 {
            isum += (((wb0 >> (2 * i)) & 3) as i32 - 1) * sbyte(a0, i);
            isum += (((wb1 >> (2 * i)) & 3) as i32 - 1) * sbyte(a1, i);
        }
    }
    isum
}

/// [`symint8_isum`] against the activation words `2p, 2p + 1` of the 128-bit vector pair at `x4`.
#[cube]
fn symint8_isum4(w: &Tensor<i32>, off: usize, xq4: &Tensor<Xq4>, x4: usize, p: usize) -> i32 {
    let w0 = word_at_even(w, off);
    let w1 = word_at_even(w, off + 4);
    let v = xq4[x4 + p / 2];
    let a0 = u32::reinterpret(v.extract_dynamic(2 * (p % 2)));
    let a1 = u32::reinterpret(v.extract_dynamic(2 * (p % 2) + 1));
    let mut isum = 0i32;
    #[unroll]
    for i in 0..4u32 {
        isum += sbyte(w0, i) * sbyte(a0, i);
    }
    #[unroll]
    for i in 0..4u32 {
        isum += sbyte(w1, i) * sbyte(a1, i);
    }
    isum
}

/// [`qgemv`] for runtimes whose planes are 32 lanes wide (CUDA, ROCm wave32-compatible launches):
/// ONE WARP PER ROW, `CUBE_DIM_Y` rows per cube, no shared memory and no `sync_cube`. Lane `l` runs
/// the `nwarps` virtual MMVQ threads `l, 32 + l, …, 32·(nwarps − 1) + l` one after the other (each
/// its own register accumulators, the same `fma` sequence as in [`qgemv`]), adds their partials in
/// warp order (`v = p₀ + p₁ + …`, the shared-memory pass of [`qgemv`]), then runs the xor butterfly
/// 16, 8, 4, 2, 1 with `plane_shuffle_xor` (`v + v[l ^ off]`, the addition `warp_reduce_sum`
/// performs) — so every output is bit-identical to [`qgemv`] and to `cuda_emu::mmvq_row`.
/// Q8 mode reads the activation codes as 128-bit vectors (`Xq4`).
///
/// Launched unchecked: the same extents as [`qgemv`]; the row guard `r < rows` is uniform over a
/// warp, so every lane reaches every shuffle.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_plane(
    w: &Tensor<i32>,
    xq4: &Tensor<Xq4>,
    xd: &Tensor<f32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] tokens: usize,
    #[comptime] nwarps: usize,
    #[comptime] kind: u32,
    #[comptime] mode: u32,
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM_Y as usize
        + UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let nthreads = comptime![32 * nwarps];
    let sub = (group / 32) as usize;
    let bb = (2 + group / 4) as usize;
    let k = k as usize;
    let rows = rows as usize;
    let kb = k / 32;
    let unit = comptime![if kind == KIND_AFFINE2 { 32u32 } else { 8u32 }] as usize;
    let units = k / unit;
    let row0 = r * row_bytes as usize;
    let mut v = Array::<f32>::new(tokens);
    #[unroll]
    for t in 0..tokens {
        v[t] = 0.0f32;
    }
    #[unroll]
    for wp in 0..nwarps {
        let mut acc = Array::<f32>::new(tokens);
        #[unroll]
        for t in 0..tokens {
            acc[t] = 0.0f32;
        }
        if r < rows {
            let mut u = 32 * wp + lane;
            while u < units {
                if comptime![kind == KIND_AFFINE2] {
                    let b = u / sub;
                    let kk = u % sub;
                    let base = row0 + b * bb;
                    let dw = f16_at(w, base);
                    #[unroll]
                    for t in 0..tokens {
                        if comptime![mode == MODE_Q8] {
                            let isum = affine_isum4(w, base + 2 + 8 * kk, xq4, (t * kb + u) * 2);
                            let scale = dw * xd[t * kb + u];
                            acc[t] = fma(scale, f32::cast_from(isum), acc[t]);
                        } else {
                            acc[t] =
                                affine_fma(w, base + 2 + 8 * kk, dw, x, t * k + u * 32, acc[t]);
                        }
                    }
                } else {
                    let b = u / 4;
                    let p = u % 4;
                    let base = row0 + b * 34;
                    let dw = f16_at(w, base);
                    #[unroll]
                    for t in 0..tokens {
                        if comptime![mode == MODE_Q8] {
                            let isum = symint8_isum4(w, base + 2 + 8 * p, xq4, (t * kb + b) * 2, p);
                            let scale = dw * xd[t * kb + b];
                            acc[t] = fma(scale, f32::cast_from(isum), acc[t]);
                        } else {
                            acc[t] = symint8_fma(w, base + 2 + 8 * p, dw, x, t * k + u * 8, acc[t]);
                        }
                    }
                }
                u += nthreads;
            }
        }
        #[unroll]
        for t in 0..tokens {
            if wp == 0 {
                v[t] = acc[t];
            } else {
                v[t] += acc[t];
            }
        }
    }
    #[unroll]
    for t in 0..tokens {
        let mut s = v[t];
        #[unroll]
        for step in 0..5u32 {
            let off = 16u32 >> step;
            s += plane_shuffle_xor(s, off);
        }
        v[t] = s;
    }
    if lane == 0 && r < rows {
        #[unroll]
        for t in 0..tokens {
            out[t * rows + r] = v[t];
        }
    }
}

/// One row of [`qgemv_plane`] for Q8_0 weights in F32 mode (one token), returned on every lane of
/// the row's 32-lane segment: virtual warps `wp < nwarps` (lane `l`: units `32·wp + l`, `+ 32·nwarps`,
/// …, `symint8_fma`), their partials in warp order, the xor butterfly — `qgemv_plane`'s bits.
#[cube]
fn q8_row_f32(
    w: &Tensor<i32>,
    x: &Tensor<f32>,
    r: usize,
    rows: usize,
    k: usize,
    rb: usize,
    lane: usize,
    #[comptime] nwarps: usize,
) -> f32 {
    let nthreads = comptime![32 * nwarps];
    let units = k / 8;
    let row0 = r * rb;
    let mut v = 0.0f32;
    #[unroll]
    for wp in 0..nwarps {
        let mut acc = 0.0f32;
        if r < rows {
            let mut u = 32 * wp + lane;
            while u < units {
                let base = row0 + (u / 4) * 34;
                let dw = f16_at(w, base);
                acc = symint8_fma(w, base + 2 + 8 * (u % 4), dw, x, u * 8, acc);
                u += nthreads;
            }
        }
        if wp == 0 {
            v = acc;
        } else {
            v += acc;
        }
    }
    #[unroll]
    for step in 0..5u32 {
        v += plane_shuffle_xor(v, 16u32 >> step);
    }
    v
}

/// Up to three Q8_0 weights on the same one-token f32 input in ONE launch (F32 mode,
/// [`qgemv_plane`]'s bits per row): rows `0 .. rows0` of `w0` → `out0`, the next `rows1` of `w1` →
/// `out1`, then `rows2` of `w2` → `out2` (row counts multiples of `CUBE_DIM_Y`, so a cube serves one
/// weight). With `swiglu` (two weights, `rows0 == rows1`): row r computes `u = w0_r·x` and
/// `g = w1_r·x` and writes `out0[r] = silu(g)·u` (`g / (1 + exp(−g)) · u`, `konyok_ops`' SwiGLU).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_plane_q8_multi(
    w0: &Tensor<i32>,
    w1: &Tensor<i32>,
    w2: &Tensor<i32>,
    x: &Tensor<f32>,
    out0: &mut Tensor<f32>,
    out1: &mut Tensor<f32>,
    out2: &mut Tensor<f32>,
    rows0: u32,
    rows1: u32,
    rows2: u32,
    k: u32,
    row_bytes: u32,
    #[comptime] nwarps: usize,
    #[comptime] swiglu: bool,
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM_Y as usize
        + UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let k = k as usize;
    let rb = row_bytes as usize;
    let rows0 = rows0 as usize;
    let rows1 = rows1 as usize;
    let rows2 = rows2 as usize;
    if comptime![swiglu] {
        let u = q8_row_f32(w0, x, r, rows0, k, rb, lane, nwarps);
        let g = q8_row_f32(w1, x, r, rows0, k, rb, lane, nwarps);
        if lane == 0 && r < rows0 {
            out0[r] = g / (1.0f32 + (-g).exp()) * u;
        }
    } else if r < rows0 {
        let v = q8_row_f32(w0, x, r, rows0, k, rb, lane, nwarps);
        if lane == 0 {
            out0[r] = v;
        }
    } else if r < rows0 + rows1 {
        let v = q8_row_f32(w1, x, r - rows0, rows1, k, rb, lane, nwarps);
        if lane == 0 {
            out1[r - rows0] = v;
        }
    } else {
        let v = q8_row_f32(w2, x, r - rows0 - rows1, rows2, k, rb, lane, nwarps);
        if lane == 0 && r - rows0 - rows1 < rows2 {
            out2[r - rows0 - rows1] = v;
        }
    }
}

/// Four f32 activations per 128-bit load ([`qgemv_pairs`]).
pub type F4 = Vector<f32, Const<4>>;

/// [`qgemv_plane`] for Q8_0 weights in F32 mode, with the same bits (virtual warp `wp` of lane
/// `l` owns units `32·wp + l + 32·nwarps·i`, accumulated in `i` order by `symint8_fma`'s fma chain;
/// the warp partials added in warp order; the xor butterfly), but the loads of `depth` iterations
/// of every virtual warp issued before any arithmetic (scale, the 8 code bytes, the activations
/// as two 128-bit vectors per token), so a lane keeps `depth · nwarps` units in flight instead of
/// one. Decode GEMV on RDNA was latency-bound at ~170 GB/s with one unit in flight.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_plane_q8f(
    w: &Tensor<i32>,
    x4: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    row_bytes: u32,
    #[comptime] tokens: usize,
    #[comptime] nwarps: usize,
    #[comptime] depth: usize,
) {
    let r = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM_Y as usize
        + UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let nthreads = comptime![32 * nwarps];
    let k = k as usize;
    let k4 = k / 4;
    let rows = rows as usize;
    let units = k / 8;
    let row0 = r * row_bytes as usize;
    let nslot = comptime![nwarps * depth];
    let mut acc = Array::<f32>::new(comptime![nwarps * tokens]);
    #[unroll]
    for q in 0..comptime![nwarps * tokens] {
        acc[q] = 0.0f32;
    }
    let mut dw = Array::<f32>::new(nslot);
    let mut c0 = Array::<u32>::new(nslot);
    let mut c1 = Array::<u32>::new(nslot);
    let mut xa = Array::<F4>::new(comptime![nslot * tokens]);
    let mut xb = Array::<F4>::new(comptime![nslot * tokens]);
    if r < rows {
        let mut u0 = lane;
        while u0 < units {
            #[unroll]
            for d in 0..depth {
                #[unroll]
                for wp in 0..nwarps {
                    let q = comptime![d * nwarps + wp];
                    let u = u0 + 32 * wp + nthreads * d;
                    if u < units {
                        let base = row0 + (u / 4) * 34;
                        dw[q] = f16_at(w, base);
                        let off = base + 2 + 8 * (u % 4);
                        c0[q] = word_at_even(w, off);
                        c1[q] = word_at_even(w, off + 4);
                        #[unroll]
                        for t in 0..tokens {
                            xa[q * tokens + t] = x4[t * k4 + 2 * u];
                            xb[q * tokens + t] = x4[t * k4 + 2 * u + 1];
                        }
                    }
                }
            }
            #[unroll]
            for d in 0..depth {
                #[unroll]
                for wp in 0..nwarps {
                    let q = comptime![d * nwarps + wp];
                    let u = u0 + 32 * wp + nthreads * d;
                    if u < units {
                        #[unroll]
                        for t in 0..tokens {
                            let mut a = acc[wp * tokens + t];
                            let va = xa[q * tokens + t];
                            let vb = xb[q * tokens + t];
                            #[unroll]
                            for j in 0..4usize {
                                a = fma(
                                    f32::cast_from(sbyte(c0[q], j as u32)) * dw[q],
                                    va.extract(j),
                                    a,
                                );
                            }
                            #[unroll]
                            for j in 0..4usize {
                                a = fma(
                                    f32::cast_from(sbyte(c1[q], j as u32)) * dw[q],
                                    vb.extract(j),
                                    a,
                                );
                            }
                            acc[wp * tokens + t] = a;
                        }
                    }
                }
            }
            u0 += comptime![32 * nwarps * depth];
        }
    }
    #[unroll]
    for t in 0..tokens {
        let mut v = acc[t];
        #[unroll]
        for wp in 1..nwarps {
            v += acc[wp * tokens + t];
        }
        #[unroll]
        for step in 0..5u32 {
            v += plane_shuffle_xor(v, 16u32 >> step);
        }
        if lane == 0 && r < rows {
            out[t * rows + r] = v;
        }
    }
}

/// Values per weight scale [`qgemv_pairs`] handles (Prism PQ2_0's group: 34-byte blocks, so two
/// blocks are 17 aligned words).
pub const PAIRS_GROUP: usize = 128;

/// The activation scale of value `i` (0..16) of a 16-value unit in the pair GEMVs: `x_i` enters
/// the products as `x_i · 2^(24 − 2s)` with `s = i mod 8` for `i mod 8 < 5`, `i mod 8 − 5` above
/// (an exact power of two; see [`dot16`]).
#[cube]
pub fn xsc(i: usize) -> f32 {
    let i8 = i % 8;
    let s = i8 - 5 * (i8 / 5);
    f32::reinterpret(((151usize - 2 * s) as u32) << 23)
}

/// `Σ_i c_i·x_i` of one 16-value unit of [`qgemv_pairs`] (`c_i` = bits `2i..2i+2` of `cw`,
/// `xs[i]` = `x_i·xsc(i)`) as the fma chain over `i = 0..16` in order.
///
/// The codes are widened without integer→float conversions (r4-gemv): `cw & (0x00030003 << 2s)`
/// read as two f16 values is the pair `(c_i, c_{i+8})·4^s` as f16 SUBNORMALS, i.e. exactly
/// `c·4^s·2^-24` (s < 5: the field stays inside the 10 mantissa bits), widened to f32 exactly;
/// `i = 5..8` take the fields from `cw >> 10`. So every product is exactly `c_i·x_i`, the same as
/// [`dot16_cvt`]'s `f32(cw & (3 << 2i)) · x_i·4^-i`, and the chain gives the same bits
/// (`dot16_is_bit_exact`; parity dumps bit-identical). One AND per two codes plus the f16
/// widening, against an AND and an int→float conversion per code: tg128 82.9 → 85.3 t/s.
#[cube]
pub fn dot16(cw: u32, xs: &Array<f32>) -> f32 {
    let mut a = Array::<f32>::new(16usize);
    #[unroll]
    for i in 0..5usize {
        let h = Vector::<half::f16, Const<2>>::reinterpret(cw & (0x0003_0003u32 << (2 * i) as u32));
        a[i] = f32::cast_from(h.extract(0usize));
        a[i + 8] = f32::cast_from(h.extract(1usize));
    }
    let t = cw >> 10;
    #[unroll]
    for i in 5..8usize {
        let h = Vector::<half::f16, Const<2>>::reinterpret(
            t & (0x0003_0003u32 << (2 * (i - 5)) as u32),
        );
        a[i] = f32::cast_from(h.extract(0usize));
        a[i + 8] = f32::cast_from(h.extract(1usize));
    }
    let mut dot = 0.0f32;
    #[unroll]
    for i in 0..16usize {
        dot = fma(a[i], xs[i], dot);
    }
    dot
}

/// [`dot16`] as r3 computed it (the reference for `dot16_is_bit_exact`): `xs[i]` = `x_i·4^-i`,
/// products `f32(cw & (3 << 2i)) · xs[i]`.
#[cube]
pub fn dot16_cvt(cw: u32, xs: &Array<f32>) -> f32 {
    let mut dot = 0.0f32;
    #[unroll]
    for i in 0..16usize {
        dot = fma(f32::cast_from(cw & (3u32 << (2 * i) as u32)), xs[i], dot);
    }
    dot
}

/// Tests: per unit `u`, `out[u] = dot16(codes[u], x·xsc) − Σx` and `out_ref[u]` the same with
/// [`dot16_cvt`] (the pair GEMVs' unit expression both ways).
#[cube(launch_unchecked)]
pub fn dot16_probe(
    codes: &Tensor<i32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    out_ref: &mut Tensor<f32>,
    n: u32,
) {
    let u =
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM as usize + UNIT_POS as usize;
    if u < n as usize {
        let cw = u32::reinterpret(codes[u]);
        let mut xs = Array::<f32>::new(16usize);
        let mut xr = Array::<f32>::new(16usize);
        let mut sx = 0.0f32;
        #[unroll]
        for i in 0..16usize {
            let xv = x[16 * u + i];
            sx += xv;
            xs[i] = xv * xsc(i);
            xr[i] = xv * f32::reinterpret(((127 - 2 * i) as u32) << 23);
        }
        out[u] = dot16(cw, &xs) - sx;
        out_ref[u] = dot16_cvt(cw, &xr) - sx;
    }
}

/// F32-mode GEMV for 2-bit affine weights in 128-value groups (Prism PQ2_0) on 32-lane planes
/// (Apple simdgroups, the Metal decode path): bandwidth first, NOT the MMVQ order of [`qgemv`].
///
/// A row group of `rpw` rows (comptime) is served by `ksplit` planes of one cube (`planes` per
/// cube, `planes / ksplit` row groups): plane slice `s` takes the pair steps `s, s + ksplit, …`,
/// and the slices' plane sums are added in slice order through shared memory. A row is read as block
/// PAIRS (256 values, 17 aligned u32 words: scale₀ | 32 code bytes₀ | scale₁ | 32 code bytes₁);
/// lanes `0..16` take pair `p`, lanes `16..32` pair `p + 1`, lane `j = lane % 16` the 16 values
/// `16j..16j+16` of its pair (one code word: aligned for the second block, two words funnel-shifted
/// for the first), so a plane reads 34 consecutive words of each of its rows per step. The lane's
/// 16 activations are loaded once per step as four 128-bit vectors and shared by the `rpw` rows.
///
/// Arithmetic per (lane, unit): `Σ (c − 1)·x = Σ c·x − Σ x`; `c·x` is formed without shifts as
/// `f32(code & (3 << 2i)) · (x_i · 4^-i)` (both factors exact, the product exactly `c_i·x_i`),
/// summed by `fma` in `i` order; the lane accumulates `acc = fma(d_w, Σ c·x − Σ x, acc)` over its
/// units in increasing pair order, then the plane adds its 32 lanes (`plane_sum`). The result is an
/// f32 dot product of the exact weights and activations in a different (blocked) order than
/// `order::gemv_f32_row` — the `F32` profile claims no reference order on Metal.
///
/// Launched unchecked: requires `k % 256 == 0` and `row_words = k / 256 · 17` (rows 4-aligned);
/// rows past `rows` read the last row (uniform per plane, every lane reaches `plane_sum`) and write
/// nothing.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_pairs(
    w: &Tensor<i32>,
    x4: &Tensor<F4>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    row_words: u32,
    #[comptime] tokens: usize,
    #[comptime] rpw: usize,
    #[comptime] ksplit: usize,
    #[comptime] planes: usize,
    #[comptime] depth: usize,
) {
    let y = UNIT_POS_Y as usize;
    let ks = y % ksplit;
    let lane = UNIT_POS_X as usize;
    let j = lane % 16;
    let hi = j / 8;
    let seg = (UNIT_POS_PLANE / 32u32) * 32u32;
    let rows = rows as usize;
    let k = k as usize;
    let rw = row_words as usize;
    let npairs = k / 256;
    let k4 = k / 4;
    let nacc = comptime![rpw * tokens];
    let g =
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * comptime![planes / ksplit] + y / ksplit;
    let r0 = g * rpw;
    let mut acc = Array::<f32>::new(nacc);
    #[unroll]
    for e in 0..nacc {
        acc[e] = 0.0f32;
    }
    let lv = comptime![depth >= 256];
    if comptime![depth % 256 == 0] {
        let step = comptime![2 * ksplit];
        let mut p = 2 * ks + lane / 16;
        let mut na = Array::<u32>::new(rpw);
        let mut nb = Array::<u32>::new(rpw);
        let mut ns = Array::<u32>::new(rpw);
        let mut ca = Array::<u32>::new(rpw);
        let mut cb = Array::<u32>::new(rpw);
        let mut cs = Array::<u32>::new(rpw);
        let mut p0 = p;
        if p0 >= npairs {
            p0 = 0;
        }
        {
            #[unroll]
            for rr in 0..rpw {
                let mut r = r0 + rr;
                if r >= rows {
                    r = rows - 1;
                }
                let base = r * rw + p0 * 17;
                if comptime![lv] {
                    na[rr] = u32::reinterpret(w[base + 8 * hi + j * (1 - hi)]);
                    nb[rr] = u32::reinterpret(w[base + j + 1]);
                } else {
                    na[rr] = u32::reinterpret(w[base + j]);
                    nb[rr] = u32::reinterpret(w[base + j + 1]);
                    ns[rr] = u32::reinterpret(w[base + 8 * hi]);
                }
            }
        }
        while p < npairs {
            #[unroll]
            for rr in 0..rpw {
                ca[rr] = na[rr];
                cb[rr] = nb[rr];
                if comptime![lv] {
                    let sh = plane_shuffle(na[rr], seg + (lane & 16) as u32);
                    cs[rr] = na[rr];
                    if hi == 0 {
                        cs[rr] = sh;
                    }
                } else {
                    cs[rr] = ns[rr];
                }
            }
            let mut pl = p + step;
            if pl >= npairs {
                pl = p;
            }
            #[unroll]
            for rr in 0..rpw {
                let mut r = r0 + rr;
                if r >= rows {
                    r = rows - 1;
                }
                let base = r * rw + pl * 17;
                if comptime![lv] {
                    na[rr] = u32::reinterpret(w[base + 8 * hi + j * (1 - hi)]);
                    nb[rr] = u32::reinterpret(w[base + j + 1]);
                } else {
                    na[rr] = u32::reinterpret(w[base + j]);
                    nb[rr] = u32::reinterpret(w[base + j + 1]);
                    ns[rr] = u32::reinterpret(w[base + 8 * hi]);
                }
            }
            #[unroll]
            for t in 0..tokens {
                let xb = t * k4 + p * 64 + 4 * j;
                let mut xs = Array::<f32>::new(16usize);
                let mut sx = 0.0f32;
                #[unroll]
                for q in 0..4usize {
                    let v = x4[xb + q];
                    #[unroll]
                    for e in 0..4usize {
                        let xv = v.extract(e);
                        sx += xv;
                        xs[4 * q + e] = xv * xsc(4 * q + e);
                    }
                }
                #[unroll]
                for rr in 0..rpw {
                    let mut cw = cb[rr];
                    if hi == 0 {
                        cw = (ca[rr] >> 16) | (cb[rr] << 16);
                    }
                    let dwv = f16_half_to_f32(cs[rr], hi as u32);
                    let dot = dot16(cw, &xs);
                    let e = rr * tokens + t;
                    acc[e] = fma(dwv, dot - sx, acc[e]);
                }
            }
            p += step;
        }
    } else {
        let depth = comptime![depth % 256];
        let step = comptime![2 * ksplit];
        let mut p = 2 * ks + lane / 16;
        while p < npairs {
            let mut code = Array::<u32>::new(comptime![rpw * depth]);
            let mut dw = Array::<f32>::new(comptime![rpw * depth]);
            #[unroll]
            for d in 0..depth {
                let mut pd = p + d * step;
                if pd >= npairs {
                    pd = p;
                }
                #[unroll]
                for rr in 0..rpw {
                    let mut r = r0 + rr;
                    if r >= rows {
                        r = rows - 1;
                    }
                    let base = r * rw + pd * 17;
                    let a = u32::reinterpret(w[base + j]);
                    let b = u32::reinterpret(w[base + j + 1]);
                    let s = u32::reinterpret(w[base + 8 * hi]);
                    let mut c = b;
                    if hi == 0 {
                        c = (a >> 16) | (b << 16);
                    }
                    code[d * rpw + rr] = c;
                    dw[d * rpw + rr] = f16_half_to_f32(s, hi as u32);
                }
            }
            #[unroll]
            for d in 0..depth {
                let pd = p + d * step;
                if pd < npairs {
                    #[unroll]
                    for t in 0..tokens {
                        let xb = t * k4 + pd * 64 + 4 * j;
                        let mut xs = Array::<f32>::new(16usize);
                        let mut sx = 0.0f32;
                        #[unroll]
                        for q in 0..4usize {
                            let v = x4[xb + q];
                            #[unroll]
                            for e in 0..4usize {
                                let xv = v.extract(e);
                                sx += xv;
                                xs[4 * q + e] = xv * xsc(4 * q + e);
                            }
                        }
                        #[unroll]
                        for rr in 0..rpw {
                            let cw = code[d * rpw + rr];
                            let dot = dot16(cw, &xs);
                            let e = rr * tokens + t;
                            acc[e] = fma(dw[d * rpw + rr], dot - sx, acc[e]);
                        }
                    }
                }
            }
            p += comptime![2 * ksplit * depth];
        }
    }
    #[unroll]
    for e in 0..nacc {
        acc[e] = plane_sum(acc[e]);
    }
    if comptime![ksplit > 1] {
        let mut part = Shared::<[f32]>::new_slice(comptime![planes * rpw * tokens]);
        if lane == 0 {
            #[unroll]
            for e in 0..nacc {
                part[y * nacc + e] = acc[e];
            }
        }
        sync_cube();
        if lane == 0 && ks == 0 {
            #[unroll]
            for e in 0..nacc {
                let mut s = part[y * nacc + e];
                #[unroll]
                for q in 1..ksplit {
                    s += part[(y + q) * nacc + e];
                }
                acc[e] = s;
            }
        }
    }
    if lane == 0 && ks == 0 {
        #[unroll]
        for rr in 0..rpw {
            if r0 + rr < rows {
                #[unroll]
                for t in 0..tokens {
                    out[t * rows + r0 + rr] = acc[rr * tokens + t];
                }
            }
        }
    }
}

/// Word `i` of matrix `m` (0, 1 or 2) of [`qgemv_pairs_multi`] (`m` is uniform over a cube).
#[cube]
#[allow(unused_assignments)]
fn word3(w0: &Tensor<i32>, w1: &Tensor<i32>, w2: &Tensor<i32>, m: u32, i: usize) -> u32 {
    let mut v = 0u32;
    if m == 0 {
        v = u32::reinterpret(w0[i]);
    } else if m == 1 {
        v = u32::reinterpret(w1[i]);
    } else {
        v = u32::reinterpret(w2[i]);
    }
    v
}

/// The pair GEMVs' words `a` (funnel source) and `s` (scale word) of lane `j` for the block pair
/// at word `base` of matrix `m`: `lv == false` loads word `j` and word `8·hi`; `lv == true` (r4-gemv)
/// loads ONE word — `j` for the low lanes, 8 for the high ones (`a` is unused there) — and takes the
/// low lanes' scale word (word 0) from lane `j = 0` of the half by a shuffle. Same values.
#[cube]
#[allow(clippy::too_many_arguments)]
fn pair_words_as(
    w0: &Tensor<i32>,
    w1: &Tensor<i32>,
    w2: &Tensor<i32>,
    m: u32,
    base: usize,
    j: usize,
    hi: usize,
    lane: usize,
    #[comptime] lv: bool,
) -> (u32, u32) {
    if comptime![lv] {
        let a = word3(w0, w1, w2, m, base + 8 * hi + j * (1 - hi));
        let seg = (UNIT_POS_PLANE / 32u32) * 32u32;
        let sh = plane_shuffle(a, seg + (lane & 16) as u32);
        let mut s = a;
        if hi == 0 {
            s = sh;
        }
        (a, s)
    } else {
        (
            word3(w0, w1, w2, m, base + j),
            word3(w0, w1, w2, m, base + 8 * hi),
        )
    }
}

/// [`qgemv_pairs`] over up to three weights that read the same activation (`nmat` of them, rows
/// `rows0`, `rows1`, `rows2`, the same `k`), in ONE launch: the row groups of the three outputs are
/// numbered back to back (`ceil(rows_m / rpw)` each) and a cube serves groups of one matrix only
/// (the grid gives each matrix whole cubes), so the matrix choice is uniform per cube. Every output
/// row is computed exactly as [`qgemv_pairs`] computes it with the same `ksplit` (same order, same
/// bits; `rpw` does not change the order). Unused matrices (`nmat` < 3) get `rows = 0` and placeholder bindings.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_pairs_multi(
    w0: &Tensor<i32>,
    w1: &Tensor<i32>,
    w2: &Tensor<i32>,
    x4: &Tensor<F4>,
    out0: &mut Tensor<f32>,
    out1: &mut Tensor<f32>,
    out2: &mut Tensor<f32>,
    rows0: u32,
    rows1: u32,
    rows2: u32,
    cubes0: u32,
    cubes1: u32,
    k: u32,
    row_words: u32,
    #[comptime] tokens: usize,
    #[comptime] rpw: usize,
    #[comptime] ksplit: usize,
    #[comptime] planes: usize,
    #[comptime] depth: usize,
) {
    let y = UNIT_POS_Y as usize;
    let ks = y % ksplit;
    let lane = UNIT_POS_X as usize;
    let j = lane % 16;
    let hi = j / 8;
    let k = k as usize;
    let rw = row_words as usize;
    let npairs = k / 256;
    let k4 = k / 4;
    let nacc = comptime![rpw * tokens];
    let mut cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let mut m = 0u32;
    let mut rows = rows0 as usize;
    if cube >= cubes0 {
        cube -= cubes0;
        m = 1;
        rows = rows1 as usize;
        if cube >= cubes1 {
            cube -= cubes1;
            m = 2;
            rows = rows2 as usize;
        }
    }
    let g = cube as usize * comptime![planes / ksplit] + y / ksplit;
    let r0 = g * rpw;
    let mut acc = Array::<f32>::new(nacc);
    #[unroll]
    for e in 0..nacc {
        acc[e] = 0.0f32;
    }
    let lv = comptime![depth >= 256];
    if comptime![depth % 256 == 0] {
        let step = comptime![2 * ksplit];
        let mut p = 2 * ks + lane / 16;
        let mut na = Array::<u32>::new(rpw);
        let mut nb = Array::<u32>::new(rpw);
        let mut ns = Array::<u32>::new(rpw);
        let mut ca = Array::<u32>::new(rpw);
        let mut cb = Array::<u32>::new(rpw);
        let mut cs = Array::<u32>::new(rpw);
        let mut p0 = p;
        if p0 >= npairs {
            p0 = 0;
        }
        {
            #[unroll]
            for rr in 0..rpw {
                let mut r = r0 + rr;
                if r >= rows {
                    r = 0;
                }
                let base = r * rw + p0 * 17;
                na[rr] = word3(w0, w1, w2, m, base + j);
                nb[rr] = word3(w0, w1, w2, m, base + j + 1);
                ns[rr] = word3(w0, w1, w2, m, base + 8 * hi);
            }
        }
        while p < npairs {
            #[unroll]
            for rr in 0..rpw {
                ca[rr] = na[rr];
                cb[rr] = nb[rr];
                cs[rr] = ns[rr];
            }
            let mut pl = p + step;
            if pl >= npairs {
                pl = p;
            }
            #[unroll]
            for rr in 0..rpw {
                let mut r = r0 + rr;
                if r >= rows {
                    r = 0;
                }
                let base = r * rw + pl * 17;
                na[rr] = word3(w0, w1, w2, m, base + j);
                nb[rr] = word3(w0, w1, w2, m, base + j + 1);
                ns[rr] = word3(w0, w1, w2, m, base + 8 * hi);
            }
            #[unroll]
            for t in 0..tokens {
                let xb = t * k4 + p * 64 + 4 * j;
                let mut xs = Array::<f32>::new(16usize);
                let mut sx = 0.0f32;
                #[unroll]
                for q in 0..4usize {
                    let v = x4[xb + q];
                    #[unroll]
                    for e in 0..4usize {
                        let xv = v.extract(e);
                        sx += xv;
                        xs[4 * q + e] = xv * xsc(4 * q + e);
                    }
                }
                #[unroll]
                for rr in 0..rpw {
                    let mut cw = cb[rr];
                    if hi == 0 {
                        cw = (ca[rr] >> 16) | (cb[rr] << 16);
                    }
                    let dwv = f16_half_to_f32(cs[rr], hi as u32);
                    let dot = dot16(cw, &xs);
                    let e = rr * tokens + t;
                    acc[e] = fma(dwv, dot - sx, acc[e]);
                }
            }
            p += step;
        }
    } else {
        let depth = comptime![depth % 256];
        let step = comptime![2 * ksplit];
        let mut p = 2 * ks + lane / 16;
        while p < npairs {
            let mut code = Array::<u32>::new(comptime![rpw * depth]);
            let mut dw = Array::<f32>::new(comptime![rpw * depth]);
            #[unroll]
            for d in 0..depth {
                let mut pd = p + d * step;
                if pd >= npairs {
                    pd = p;
                }
                #[unroll]
                for rr in 0..rpw {
                    let mut r = r0 + rr;
                    if r >= rows {
                        r = 0;
                    }
                    let base = r * rw + pd * 17;
                    let b = word3(w0, w1, w2, m, base + j + 1);
                    let (a, s) = pair_words_as(w0, w1, w2, m, base, j, hi, lane, lv);
                    let mut c = b;
                    if hi == 0 {
                        c = (a >> 16) | (b << 16);
                    }
                    code[d * rpw + rr] = c;
                    dw[d * rpw + rr] = f16_half_to_f32(s, hi as u32);
                }
            }
            #[unroll]
            for d in 0..depth {
                let pd = p + d * step;
                if pd < npairs {
                    #[unroll]
                    for t in 0..tokens {
                        let xb = t * k4 + pd * 64 + 4 * j;
                        let mut xs = Array::<f32>::new(16usize);
                        let mut sx = 0.0f32;
                        #[unroll]
                        for q in 0..4usize {
                            let v = x4[xb + q];
                            #[unroll]
                            for e in 0..4usize {
                                let xv = v.extract(e);
                                sx += xv;
                                xs[4 * q + e] = xv * xsc(4 * q + e);
                            }
                        }
                        #[unroll]
                        for rr in 0..rpw {
                            let cw = code[d * rpw + rr];
                            let dot = dot16(cw, &xs);
                            let e = rr * tokens + t;
                            acc[e] = fma(dw[d * rpw + rr], dot - sx, acc[e]);
                        }
                    }
                }
            }
            p += comptime![2 * ksplit * depth];
        }
    }
    #[unroll]
    for e in 0..nacc {
        acc[e] = plane_sum(acc[e]);
    }
    if comptime![ksplit > 1] {
        let mut part = Shared::<[f32]>::new_slice(comptime![planes * rpw * tokens]);
        if lane == 0 {
            #[unroll]
            for e in 0..nacc {
                part[y * nacc + e] = acc[e];
            }
        }
        sync_cube();
        if lane == 0 && ks == 0 {
            #[unroll]
            for e in 0..nacc {
                let mut s = part[y * nacc + e];
                #[unroll]
                for q in 1..ksplit {
                    s += part[(y + q) * nacc + e];
                }
                acc[e] = s;
            }
        }
    }
    if lane == 0 && ks == 0 {
        #[unroll]
        for rr in 0..rpw {
            if r0 + rr < rows {
                #[unroll]
                for t in 0..tokens {
                    let v = acc[rr * tokens + t];
                    let o = t * rows + r0 + rr;
                    if m == 0 {
                        out0[o] = v;
                    } else if m == 1 {
                        out1[o] = v;
                    } else {
                        out2[o] = v;
                    }
                }
            }
        }
    }
}

/// [`dot16`] over codes already converted (`cf[off + i] = f32(cw & (3 << 2i))`): the same fma
/// chain, so the same bits.
#[cube]
pub fn dot16f(cf: &Array<f32>, off: usize, xs: &Array<f32>) -> f32 {
    let mut dot = 0.0f32;
    #[unroll]
    for i in 0..16usize {
        dot = fma(cf[off + i], xs[i], dot);
    }
    dot
}

/// Pre-pass of [`qgemv_pairs_tok`]: per 16-value unit `u` of the contiguous `[tokens, k]` input
/// (`units = tokens · k / 16`), the scaled activations `xs[16u + i] = x·4^-i` and their plain sum
/// `sx[u]`, formed exactly as [`qgemv_pairs`] forms them in registers (same operations, same
/// order). The GEMV then shares them across all its rows instead of forming them per row group.
#[cube(launch_unchecked)]
pub fn pairs_prescale(x4: &Tensor<F4>, xs: &mut Tensor<f32>, sx: &mut Tensor<f32>, units: u32) {
    let u = ABSOLUTE_POS;
    if u < units as usize {
        let mut s = 0.0f32;
        #[unroll]
        for q in 0..4usize {
            let v = x4[4 * u + q];
            #[unroll]
            for e in 0..4usize {
                let xv = v.extract(e);
                s += xv;
                xs[16 * u + 4 * q + e] =
                    xv * f32::reinterpret(((127 - 2 * (4 * q + e)) as u32) << 23);
            }
        }
        sx[u] = s;
    }
}

/// [`qgemv_pairs_multi`] for SEVERAL tokens (speculative verify, short prefill chunks), on the
/// pre-scaled activations of [`pairs_prescale`] (`xs4`: `[tokens, k]` read as 128-bit vectors,
/// `sxa`: `[tokens, k / 16]`), with each unit's 16 codes converted to f32 once for all tokens
/// ([`dot16f`]). Per output the arithmetic is [`qgemv_pairs`]'s: `acc = fma(d_w, Σ c·xs − sx,
/// acc)` per unit in increasing pair order per lane, `plane_sum`, the K slices added in slice
/// order — so a column has the bits of the one-token GEMV with the same `ksplit` (the launch
/// keeps the one-token K split, `pairs_split_rows`). One to three weights (`rows_m = 0`: unused).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_pairs_tok(
    w0: &Tensor<i32>,
    w1: &Tensor<i32>,
    w2: &Tensor<i32>,
    xs4: &Tensor<F4>,
    sxa: &Tensor<f32>,
    out0: &mut Tensor<f32>,
    out1: &mut Tensor<f32>,
    out2: &mut Tensor<f32>,
    rows0: u32,
    rows1: u32,
    rows2: u32,
    cubes0: u32,
    cubes1: u32,
    k: u32,
    row_words: u32,
    #[comptime] tokens: usize,
    #[comptime] rpw: usize,
    #[comptime] ksplit: usize,
    #[comptime] planes: usize,
) {
    let y = UNIT_POS_Y as usize;
    let ks = y % ksplit;
    let lane = UNIT_POS_X as usize;
    let j = lane % 16;
    let hi = j / 8;
    let k = k as usize;
    let rw = row_words as usize;
    let npairs = k / 256;
    let k4 = k / 4;
    let nacc = comptime![rpw * tokens];
    let mut cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let mut m = 0u32;
    let mut rows = rows0 as usize;
    if cube >= cubes0 {
        cube -= cubes0;
        m = 1;
        rows = rows1 as usize;
        if cube >= cubes1 {
            cube -= cubes1;
            m = 2;
            rows = rows2 as usize;
        }
    }
    let g = cube as usize * comptime![planes / ksplit] + y / ksplit;
    let r0 = g * rpw;
    let mut acc = Array::<f32>::new(nacc);
    #[unroll]
    for e in 0..nacc {
        acc[e] = 0.0f32;
    }
    let step = comptime![2 * ksplit];
    let mut p = 2 * ks + lane / 16;
    let mut na = Array::<u32>::new(rpw);
    let mut nb = Array::<u32>::new(rpw);
    let mut ns = Array::<u32>::new(rpw);
    let mut p0 = p;
    if p0 >= npairs {
        p0 = 0;
    }
    #[unroll]
    for rr in 0..rpw {
        let mut r = r0 + rr;
        if r >= rows {
            r = 0;
        }
        let base = r * rw + p0 * 17;
        na[rr] = word3(w0, w1, w2, m, base + j);
        nb[rr] = word3(w0, w1, w2, m, base + j + 1);
        ns[rr] = word3(w0, w1, w2, m, base + 8 * hi);
    }
    let mut cf = Array::<f32>::new(comptime![rpw * 16]);
    let mut dw = Array::<f32>::new(rpw);
    while p < npairs {
        #[unroll]
        for rr in 0..rpw {
            let mut cw = nb[rr];
            if hi == 0 {
                cw = (na[rr] >> 16) | (nb[rr] << 16);
            }
            dw[rr] = f16_bits_to_f32((ns[rr] >> (16 * hi) as u32) & 0xFFFF);
            #[unroll]
            for i in 0..16usize {
                cf[rr * 16 + i] = f32::cast_from(cw & (3u32 << (2 * i) as u32));
            }
        }
        let mut pl = p + step;
        if pl >= npairs {
            pl = p;
        }
        #[unroll]
        for rr in 0..rpw {
            let mut r = r0 + rr;
            if r >= rows {
                r = 0;
            }
            let base = r * rw + pl * 17;
            na[rr] = word3(w0, w1, w2, m, base + j);
            nb[rr] = word3(w0, w1, w2, m, base + j + 1);
            ns[rr] = word3(w0, w1, w2, m, base + 8 * hi);
        }
        #[unroll]
        for t in 0..tokens {
            let xb = t * k4 + p * 64 + 4 * j;
            let sx = sxa[xb / 4];
            let mut xs = Array::<f32>::new(16usize);
            #[unroll]
            for q in 0..4usize {
                let v = xs4[xb + q];
                #[unroll]
                for e in 0..4usize {
                    xs[4 * q + e] = v.extract(e);
                }
            }
            #[unroll]
            for rr in 0..rpw {
                let dot = dot16f(&cf, rr * 16, &xs);
                let e = rr * tokens + t;
                acc[e] = fma(dw[rr], dot - sx, acc[e]);
            }
        }
        p += step;
    }
    #[unroll]
    for e in 0..nacc {
        acc[e] = plane_sum(acc[e]);
    }
    if comptime![ksplit > 1] {
        let mut part = Shared::<[f32]>::new_slice(comptime![planes * rpw * tokens]);
        if lane == 0 {
            #[unroll]
            for e in 0..nacc {
                part[y * nacc + e] = acc[e];
            }
        }
        sync_cube();
        if lane == 0 && ks == 0 {
            #[unroll]
            for e in 0..nacc {
                let mut s = part[y * nacc + e];
                #[unroll]
                for q in 1..ksplit {
                    s += part[(y + q) * nacc + e];
                }
                acc[e] = s;
            }
        }
    }
    if lane == 0 && ks == 0 {
        #[unroll]
        for rr in 0..rpw {
            if r0 + rr < rows {
                #[unroll]
                for t in 0..tokens {
                    let v = acc[rr * tokens + t];
                    let o = t * rows + r0 + rr;
                    if m == 0 {
                        out0[o] = v;
                    } else if m == 1 {
                        out1[o] = v;
                    } else {
                        out2[o] = v;
                    }
                }
            }
        }
    }
}

/// [`qgemv_pairs_multi`] over TWO pair weights of the activation `x4` plus two PLAIN weights
/// (F32/F16/BF16, `pelem`) of the activation `xp` (same width `k`), in one launch: a GDN layer's
/// qkv + z and its `ssm_beta` + `ssm_alpha` (4 GEMVs, 1 launch). Cubes `0..cubes0` serve weight 0,
/// `cubes0..cubes0 + cubes1` weight 1, exactly as [`qgemv_pairs_multi`] (same order, same bits);
/// the next `prows0 + prows1` cubes one plain row each, in the order and bits of
/// [`super::plain::plain_gemv`] with the f32 accumulator and unrounded activations (the `F32`
/// profile on a runtime without f64): virtual thread `vt = 32·plane + lane` of `pthreads` (mmvf's
/// block size, `<= 32·planes`) walks column pairs `vt, vt + pthreads, …` (two FMAs a pair), each
/// plane is reduced by the xor butterfly 16, 8, 4, 2, 1 and, past one warp, the warp sums (zeros
/// past the last) by the butterfly again — `plain_gemv`'s shared-memory butterfly, here on shuffles.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments)]
pub fn qgemv_pairs2_plain2(
    w0: &Tensor<i32>,
    w1: &Tensor<i32>,
    x4: &Tensor<F4>,
    out0: &mut Tensor<f32>,
    out1: &mut Tensor<f32>,
    pw0: &Tensor<i32>,
    pw1: &Tensor<i32>,
    xp: &Tensor<f32>,
    pout0: &mut Tensor<f32>,
    pout1: &mut Tensor<f32>,
    rows0: u32,
    rows1: u32,
    cubes0: u32,
    cubes1: u32,
    prows0: u32,
    prows1: u32,
    k: u32,
    row_words: u32,
    #[comptime] tokens: usize,
    #[comptime] rpw: usize,
    #[comptime] ksplit: usize,
    #[comptime] planes: usize,
    #[comptime] pthreads: usize,
    #[comptime] pelem: u32,
) {
    let y = UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let cube = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
    let k = k as usize;
    if cube >= cubes0 + cubes1 {
        let mut pr = (cube - cubes0 - cubes1) as usize;
        let mut pm = 0u32;
        let mut prows = prows0 as usize;
        if pr >= prows {
            pr -= prows;
            pm = 1;
            prows = prows1 as usize;
        }
        let ncols2 = k.div_ceil(2);
        let vt = y * 32 + lane;
        let row0 = pr * k;
        let mut acc = Array::<f32>::new(tokens);
        #[unroll]
        for t in 0..tokens {
            acc[t] = 0.0f32;
        }
        if pr < prows && vt < pthreads {
            let mut c2 = vt;
            while c2 < ncols2 {
                let c = 2 * c2;
                let mut w0v = 0.0f32;
                let mut w1v = 0.0f32;
                let has1 = c + 1 < k;
                if pm == 0 {
                    w0v = crate::cube::plain::plain_at(pw0, row0 + c, pelem);
                    if has1 {
                        w1v = crate::cube::plain::plain_at(pw0, row0 + c + 1, pelem);
                    }
                } else {
                    w0v = crate::cube::plain::plain_at(pw1, row0 + c, pelem);
                    if has1 {
                        w1v = crate::cube::plain::plain_at(pw1, row0 + c + 1, pelem);
                    }
                }
                #[unroll]
                for t in 0..tokens {
                    let mut x1 = 0.0f32;
                    if has1 {
                        x1 = xp[t * k + c + 1];
                    }
                    let a = fma(w0v, xp[t * k + c], acc[t]);
                    acc[t] = fma(w1v, x1, a);
                }
                c2 += comptime![pthreads];
            }
        }
        #[unroll]
        for t in 0..tokens {
            let mut v = acc[t];
            #[unroll]
            for step in 0..5u32 {
                let off = 16u32 >> step;
                v += plane_shuffle_xor(v, off);
            }
            acc[t] = v;
        }
        if comptime![pthreads > 32] {
            let mut ws = Shared::<[f32]>::new_slice(comptime![planes * tokens]);
            if lane == 0 {
                #[unroll]
                for t in 0..tokens {
                    ws[y * tokens + t] = acc[t];
                }
            }
            sync_cube();
            if y == 0 {
                #[unroll]
                for t in 0..tokens {
                    let mut v = 0.0f32;
                    if lane < comptime![pthreads / 32] {
                        v = ws[lane * tokens + t];
                    }
                    #[unroll]
                    for step in 0..5u32 {
                        let off = 16u32 >> step;
                        v += plane_shuffle_xor(v, off);
                    }
                    acc[t] = v;
                }
            }
        }
        if y == 0 && lane == 0 && pr < prows {
            #[unroll]
            for t in 0..tokens {
                if pm == 0 {
                    pout0[t * prows + pr] = acc[t];
                } else {
                    pout1[t * prows + pr] = acc[t];
                }
            }
        }
    } else {
        let ks = y % ksplit;
        let mut qc = cube;
        let mut m = 0u32;
        let mut rows = rows0 as usize;
        if qc >= cubes0 {
            qc -= cubes0;
            m = 1;
            rows = rows1 as usize;
        }
        let g = qc as usize * comptime![planes / ksplit] + y / ksplit;
        let r0 = g * rpw;
        let j = lane % 16;
        let hi = j / 8;
        let rw = row_words as usize;
        let npairs = k / 256;
        let k4 = k / 4;
        let nacc = comptime![rpw * tokens];
        let mut acc = Array::<f32>::new(nacc);
        #[unroll]
        for e in 0..nacc {
            acc[e] = 0.0f32;
        }
        let mut p = 2 * ks + lane / 16;
        while p < npairs {
            let mut code = Array::<u32>::new(rpw);
            let mut dw = Array::<f32>::new(rpw);
            #[unroll]
            for rr in 0..rpw {
                let mut r = r0 + rr;
                if r >= rows {
                    r = 0;
                }
                let base = r * rw + p * 17;
                let mut a = 0u32;
                let mut b = 0u32;
                let mut s = 0u32;
                if m == 0 {
                    a = u32::reinterpret(w0[base + j]);
                    b = u32::reinterpret(w0[base + j + 1]);
                    s = u32::reinterpret(w0[base + 8 * hi]);
                } else {
                    a = u32::reinterpret(w1[base + j]);
                    b = u32::reinterpret(w1[base + j + 1]);
                    s = u32::reinterpret(w1[base + 8 * hi]);
                }
                let mut c = b;
                if hi == 0 {
                    c = (a >> 16) | (b << 16);
                }
                code[rr] = c;
                dw[rr] = f16_half_to_f32(s, hi as u32);
            }
            #[unroll]
            for t in 0..tokens {
                let xb = t * k4 + p * 64 + 4 * j;
                let mut xs = Array::<f32>::new(16usize);
                let mut sx = 0.0f32;
                #[unroll]
                for q in 0..4usize {
                    let v = x4[xb + q];
                    #[unroll]
                    for e in 0..4usize {
                        let xv = v.extract(e);
                        sx += xv;
                        xs[4 * q + e] = xv * xsc(4 * q + e);
                    }
                }
                #[unroll]
                for rr in 0..rpw {
                    let cw = code[rr];
                    let dot = dot16(cw, &xs);
                    let e = rr * tokens + t;
                    acc[e] = fma(dw[rr], dot - sx, acc[e]);
                }
            }
            p += comptime![2 * ksplit];
        }
        #[unroll]
        for e in 0..nacc {
            acc[e] = plane_sum(acc[e]);
        }
        if comptime![ksplit > 1] {
            let mut part = Shared::<[f32]>::new_slice(comptime![planes * rpw * tokens]);
            if lane == 0 {
                #[unroll]
                for e in 0..nacc {
                    part[y * nacc + e] = acc[e];
                }
            }
            sync_cube();
            if lane == 0 && ks == 0 {
                #[unroll]
                for e in 0..nacc {
                    let mut s = part[y * nacc + e];
                    #[unroll]
                    for q in 1..ksplit {
                        s += part[(y + q) * nacc + e];
                    }
                    acc[e] = s;
                }
            }
        }
        if lane == 0 && ks == 0 {
            #[unroll]
            for rr in 0..rpw {
                if r0 + rr < rows {
                    #[unroll]
                    for t in 0..tokens {
                        let v = acc[rr * tokens + t];
                        let o = t * rows + r0 + rr;
                        if m == 0 {
                            out0[o] = v;
                        } else {
                            out1[o] = v;
                        }
                    }
                }
            }
        }
    }
}

/// `q8_1_quantize` for the row-batched GEMV ([`qgemv_rows`]): the same codes and f16-rounded scales,
/// stored TRANSPOSED for `dp4a` against 2-bit codes, plus the exact code sum of each block.
/// Word `8·blk + 4h + i` holds, in byte `m`, code `16h + 4m + i` of block `blk` — the activation
/// codes that meet the 2-bit fields `(c_h >> 2i) & 0x03030303` of the weight word `c_h` (codes
/// `16h..16h+16`, code `16h + 4m + i` at bits `8m + 2i`). `xs[blk] = Σ q` (so `Σ (c − 1)·q =
/// Σ c·q − xs`, exact integers).
#[cube(launch_unchecked)]
pub fn q8_1_quantize_t(
    x: &Tensor<f32>,
    xq: &mut Tensor<i32>,
    xd: &mut Tensor<f32>,
    xs: &mut Tensor<i32>,
    n_blocks: u32,
) {
    let blk = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM_X as usize
        + UNIT_POS_X as usize;
    if blk < n_blocks as usize {
        let base = blk * 32;
        let mut amax = 0.0f32;
        #[unroll]
        for j in 0..32usize {
            let a = f32::abs(x[base + j]);
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0f32;
        let mut q = Array::<i32>::new(32usize);
        let mut sum = 0i32;
        #[unroll]
        for j in 0..32usize {
            let mut v = 0i32;
            if amax != 0.0 {
                v = roundf_i32(x[base + j] / d);
            }
            q[j] = v;
            sum += v;
        }
        #[unroll]
        for h in 0..2usize {
            #[unroll]
            for i in 0..4usize {
                let mut word = 0u32;
                #[unroll]
                for m in 0..4usize {
                    word |= (u32::reinterpret(q[16 * h + 4 * m + i]) & 0xFF) << (8 * m as u32);
                }
                xq[blk * 8 + 4 * h + i] = i32::reinterpret(word);
            }
        }
        xd[blk] = round_to_f16(d);
        xs[blk] = sum;
    }
}

/// Row-batched MMVQ-order GEMV for 2-bit affine weights in Q8 mode (`GgmlCuda`): ONE WARP PER
/// `rpw` ROWS (comptime), `CUBE_DIM_Y` warps per cube. Lane `l` runs, for every row of its group, the
/// `nwarps` virtual MMVQ threads `32·wp + l` — units `u = jj + 32·wp + l` for `jj = 0, 32·nwarps, …`,
/// each its own accumulator, `acc = fma(d_w·d_a, isum, acc)` in increasing `u` (the order of
/// [`qgemv`] and `cuda_emu::mmvq_row`) — then sums the `nwarps` partials in warp order and runs the
/// xor butterfly 16, 8, 4, 2, 1. So every output is bit-identical to [`qgemv`]; only the integer
/// `isum` is computed differently (exactly): `Σ c·q − Σ q` by `dp4a` over the 2-bit fields of two
/// aligned weight words against the transposed activation codes of [`q8_1_quantize_t`].
///
/// The unit's activation (two 128-bit vectors, its scale and code sum) is read ONCE per token and
/// used by all `rpw` rows; the weight words are read once per unit with aligned 32-bit loads.
///
/// `plane = true` (GPUs with 32-lane planes): lane = `UNIT_POS_X`, the butterfly through
/// `plane_shuffle_xor`. `plane = false` (the CubeCL CPU runtime, one unit per cube): the unit runs the
/// 32 lanes one after the other — the same per-lane code — and the butterfly on an array, so the
/// cube-cpu tests check the arithmetic of the GPU path exactly.
///
/// Launched unchecked: the same extents as [`qgemv`]; rows are guarded per row (`r < rows`, uniform
/// over a warp), so every lane reaches every shuffle.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemv_rows(
    w: &Tensor<i32>,
    xt4: &Tensor<Xq4>,
    xd: &Tensor<f32>,
    xs: &Tensor<i32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] tokens: usize,
    #[comptime] nwarps: usize,
    #[comptime] rpw: usize,
    #[comptime] plane: bool,
) {
    let cube = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let mut g = cube;
    if comptime![plane] {
        g = cube * CUBE_DIM_Y as usize + UNIT_POS_Y as usize;
    }
    let r0 = g * rpw;
    let rows = rows as usize;
    let rb = row_bytes as usize;
    let sub = (group / 32) as usize;
    let bb = (2 + group / 4) as usize;
    let units = (k / 32) as usize;
    let nthreads = comptime![32 * nwarps];
    let nv = comptime![rpw * tokens];
    let mask = 0x0303_0303u32;
    let mut emu = Array::<f32>::new(comptime![if plane { 1usize } else { 32 * rpw * tokens }]);
    let mut v = Array::<f32>::new(nv);
    let mut lane = 0usize;
    let mut lane_end = 32usize;
    if comptime![plane] {
        lane = UNIT_POS_X as usize;
        lane_end = lane + 1;
    }
    while lane < lane_end {
        let mut acc = Array::<f32>::new(comptime![nwarps * rpw * tokens]);
        #[unroll]
        for e in 0..comptime![nwarps * rpw * tokens] {
            acc[e] = 0.0f32;
        }
        let mut jj = 0usize;
        while jj < units {
            #[unroll]
            for wp in 0..nwarps {
                let u = jj + 32 * wp + lane;
                if u < units {
                    let b = u / sub;
                    let cofs = b * bb + 2 + 8 * (u % sub);
                    let mut c0 = Array::<u32>::new(rpw);
                    let mut c1 = Array::<u32>::new(rpw);
                    let mut dw = Array::<f32>::new(rpw);
                    #[unroll]
                    for rr in 0..rpw {
                        c0[rr] = 0u32;
                        c1[rr] = 0u32;
                        dw[rr] = 0.0f32;
                        if r0 + rr < rows {
                            let rowb = (r0 + rr) * rb;
                            let off = rowb + cofs;
                            let a = off / 4;
                            let x0 = u32::reinterpret(w[a]);
                            let x1 = u32::reinterpret(w[a + 1]);
                            let x2 = u32::reinterpret(w[a + 2]);
                            let mut lo = x0;
                            let mut hi = x1;
                            if off % 4 != 0 {
                                lo = (x0 >> 16) | (x1 << 16);
                                hi = (x1 >> 16) | (x2 << 16);
                            }
                            c0[rr] = lo;
                            c1[rr] = hi;
                            dw[rr] = f16_at(w, rowb + b * bb);
                        }
                    }
                    #[unroll]
                    for t in 0..tokens {
                        let ab = t * units + u;
                        let a0 = xt4[2 * ab];
                        let a1 = xt4[2 * ab + 1];
                        let da = xd[ab];
                        let sa = xs[ab];
                        #[unroll]
                        for rr in 0..rpw {
                            let mut isum = 0i32 - sa;
                            #[unroll]
                            for i in 0..4usize {
                                let f0 = i32::reinterpret((c0[rr] >> (2 * i as u32)) & mask);
                                let f1 = i32::reinterpret((c1[rr] >> (2 * i as u32)) & mask);
                                isum = dp4a(f0, a0.extract_dynamic(i), isum);
                                isum = dp4a(f1, a1.extract_dynamic(i), isum);
                            }
                            let e = (wp * rpw + rr) * tokens + t;
                            acc[e] = fma(dw[rr] * da, f32::cast_from(isum), acc[e]);
                        }
                    }
                }
            }
            jj += nthreads;
        }
        #[unroll]
        for e in 0..nv {
            let mut s = acc[e];
            #[unroll]
            for wp in 1..nwarps {
                s += acc[wp * nv + e];
            }
            v[e] = s;
            if comptime![!plane] {
                emu[lane * nv + e] = s;
            }
        }
        lane += 1;
    }
    if comptime![plane] {
        #[unroll]
        for e in 0..nv {
            let mut s = v[e];
            #[unroll]
            for step in 0..5u32 {
                s += plane_shuffle_xor(s, 16u32 >> step);
            }
            v[e] = s;
        }
        if UNIT_POS_X == 0 {
            #[unroll]
            for rr in 0..rpw {
                if r0 + rr < rows {
                    #[unroll]
                    for t in 0..tokens {
                        out[t * rows + r0 + rr] = v[rr * tokens + t];
                    }
                }
            }
        }
    } else {
        #[unroll]
        for step in 0..5u32 {
            let off = (16u32 >> step) as usize;
            let mut nxt =
                Array::<f32>::new(comptime![if plane { 1usize } else { 32 * rpw * tokens }]);
            for l in 0..32usize {
                #[unroll]
                for e in 0..nv {
                    nxt[l * nv + e] = emu[l * nv + e] + emu[(l ^ off) * nv + e];
                }
            }
            for l in 0..32usize {
                #[unroll]
                for e in 0..nv {
                    emu[l * nv + e] = nxt[l * nv + e];
                }
            }
        }
        #[unroll]
        for rr in 0..rpw {
            if r0 + rr < rows {
                #[unroll]
                for t in 0..tokens {
                    out[t * rows + r0 + rr] = emu[rr * tokens + t];
                }
            }
        }
    }
}

/// The 2-bit codes of one weight byte (4 values) as four signed bytes `code − 1` of a dp4a word:
/// the codes are spread one per byte (0..=3), then 1 is subtracted per byte without borrows
/// (`(s | 0x80) − 1` never crosses a byte, the xor restores two's complement).
#[cube]
fn affine_byte_codes(b: u32) -> u32 {
    let s = (b & 3) | ((b & 0xC) << 6) | ((b & 0x30) << 12) | ((b & 0xC0) << 18);
    ((s | 0x8080_8080u32) - 0x0101_0101u32) ^ 0x8080_8080u32
}

/// Q8-mode GEMM, register-tiled with exact packed int8 dot products (`dp4a`).
///
/// A cube computes a [`GEMM_ROWS`] × `16·tt` (rows × tokens) output tile with [`GEMM_THREADS`]
/// threads. Thread `(ty, tx)` = `(id / 16, id % 16)` owns rows `r0 + ty + 8i` (i < 8) and tokens
/// `t0 + tx + 16j` (j < tt): 8·tt accumulators in registers. K is staged [`GEMM_KC`] chunks of 32
/// at a time through shared memory as packed signed bytes, one i32 word per 4 values (2-bit codes
/// expanded to `code − 1` bytes on the load), rows padded to [`GEMM_WSTRIDE`] words so the reads
/// of a warp hit distinct banks. Per output and chunk, `isum` = Σ of 8 `dp4a` (exact: integers)
/// and `acc = fma(d_w·d_a, isum, acc)`, chunks in order — the documented GEMM order, so
/// `order::gemm_q8_row` is matched bit for bit.
///
/// Threads are virtual: unit `u` of a cube of `CUBE_DIM_X` runs threads `u·vt .. u·vt + vt`
/// (`vt · CUBE_DIM_X = GEMM_THREADS`, comptime `vt`; 1 on a GPU, so the accumulators stay in
/// registers; 128 on the CubeCL CPU runtime, which runs one unit per cube).
///
/// Launched unchecked: the host validates every extent (`launch`); weight reads are guarded by
/// `r < rows` and `c < k/32` (and the upload carries two words of padding for the 2-byte-aligned
/// word reads), activation reads by `t < tokens` and `c < k/32`, and outputs by `r < rows`,
/// `t < tokens`.
#[konyok_kernel::konyok_kernel(
    problem = super::q8_gemm::QGemmProblem,
    reference = super::q8_gemm::reference,
    tol = order(1.0),
    formats = [q8_0],
    shapes = [(19, 256, 9), (33, 640, 21), (70, 1088, 40), (21, 256, 75), (9, 128, 140)],
    knobs(tt = [1, 2, 4, 8]),
    bench = "gemm-q8/q8_0",
    bench_shapes = [
        ("qwen3-8b.attn_q", 4096, 4096, 512),
        ("qwen3-8b.ffn_up", 12288, 4096, 512),
        ("qwen3-8b.ffn_down", 4096, 12288, 512),
    ],
)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemm_q8(
    w: &Tensor<i32>,
    xq: &Tensor<i32>,
    xd: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] kind: u32,
    #[comptime] tt: usize,
    #[comptime] vt: usize,
) {
    let bn = comptime![16 * tt];
    let tr = comptime![GEMM_TR];
    let kc_n = comptime![GEMM_KC];
    let ws = comptime![GEMM_WSTRIDE];
    let nacc = comptime![GEMM_TR * tt];
    let sub = (group / 32) as usize;
    let bb = (2 + group / 4) as usize;
    let rb = row_bytes as usize;
    let nu = CUBE_DIM_X as usize;
    let t0 = CUBE_POS_X as usize * bn;
    let r0 = CUBE_POS_Y as usize * comptime![GEMM_ROWS];
    let (rows, k, tokens) = (rows as usize, k as usize, tokens as usize);
    let kb = k / 32;
    let mut wsh = Shared::<[i32]>::new_slice(comptime![GEMM_ROWS * GEMM_WSTRIDE]);
    let mut ash = Shared::<[i32]>::new_slice(comptime![16 * GEMM_MAX_TT * GEMM_WSTRIDE]);
    let mut wd = Shared::<[f32]>::new_slice(comptime![GEMM_ROWS * GEMM_KC]);
    let mut ad = Shared::<[f32]>::new_slice(comptime![16 * GEMM_MAX_TT * GEMM_KC]);
    let mut acc = Array::<f32>::new(comptime![vt * GEMM_TR * tt]);
    #[unroll(vt == 1)]
    for v in 0..vt {
        #[unroll]
        for e in 0..nacc {
            acc[v * nacc + e] = 0.0f32;
        }
    }
    let stages = kb.div_ceil(kc_n);
    for s in 0..stages {
        let c0 = s * kc_n;
        let mut idx = UNIT_POS_X as usize;
        while idx < comptime![GEMM_ROWS * GEMM_KC] {
            let rr = idx / kc_n;
            let kc = idx % kc_n;
            let r = r0 + rr;
            let c = c0 + kc;
            let dst = rr * ws + kc * 8;
            if r < rows && c < kb {
                if comptime![kind == KIND_AFFINE2] {
                    let blk = r * rb + (c / sub) * bb;
                    let off = blk + 2 + 8 * (c % sub);
                    let w0 = word_at_even(w, off);
                    let w1 = word_at_even(w, off + 4);
                    #[unroll]
                    for m in 0..4usize {
                        let sh = (8 * m) as u32;
                        wsh[dst + m] = i32::reinterpret(affine_byte_codes((w0 >> sh) & 0xFF));
                        wsh[dst + 4 + m] = i32::reinterpret(affine_byte_codes((w1 >> sh) & 0xFF));
                    }
                    wd[rr * kc_n + kc] = f16_at(w, blk);
                } else {
                    let blk = r * rb + c * 34;
                    #[unroll]
                    for m in 0..8usize {
                        wsh[dst + m] = i32::reinterpret(word_at_even(w, blk + 2 + 4 * m));
                    }
                    wd[rr * kc_n + kc] = f16_at(w, blk);
                }
            } else {
                #[unroll]
                for m in 0..8usize {
                    wsh[dst + m] = 0i32;
                }
                wd[rr * kc_n + kc] = 0.0f32;
            }
            idx += nu;
        }
        let mut idx = UNIT_POS_X as usize;
        while idx < bn * comptime![GEMM_KC * 8] {
            let tl = idx / comptime![GEMM_KC * 8];
            let q = idx % comptime![GEMM_KC * 8];
            let t = t0 + tl;
            let mut av = 0i32;
            if t < tokens && c0 + q / 8 < kb {
                av = xq[(t * kb + c0) * 8 + q];
            }
            ash[tl * ws + q] = av;
            idx += nu;
        }
        let mut idx = UNIT_POS_X as usize;
        while idx < bn * kc_n {
            let tl = idx / kc_n;
            let kc = idx % kc_n;
            let t = t0 + tl;
            let mut adv = 0.0f32;
            if t < tokens && c0 + kc < kb {
                adv = xd[t * kb + c0 + kc];
            }
            ad[tl * kc_n + kc] = adv;
            idx += nu;
        }
        sync_cube();
        #[unroll]
        for kc in 0..kc_n {
            if c0 + kc < kb {
                #[unroll(vt == 1)]
                for v in 0..vt {
                    let id = UNIT_POS_X as usize * vt + v;
                    let ty = id / 16;
                    let tx = id % 16;
                    let mut wr = Array::<i32>::new(comptime![GEMM_TR * 8]);
                    let mut wdv = Array::<f32>::new(comptime![GEMM_TR]);
                    #[unroll]
                    for i in 0..tr {
                        let base = (ty + 8 * i) * ws + kc * 8;
                        #[unroll]
                        for m in 0..8usize {
                            wr[i * 8 + m] = wsh[base + m];
                        }
                        wdv[i] = wd[(ty + 8 * i) * kc_n + kc];
                    }
                    #[unroll]
                    for j in 0..tt {
                        let tl = tx + 16 * j;
                        let mut a = Array::<i32>::new(8usize);
                        #[unroll]
                        for m in 0..8usize {
                            a[m] = ash[tl * ws + kc * 8 + m];
                        }
                        let adv = ad[tl * kc_n + kc];
                        #[unroll]
                        for i in 0..tr {
                            let mut isum = 0i32;
                            #[unroll]
                            for m in 0..8usize {
                                isum = dp4a(wr[i * 8 + m], a[m], isum);
                            }
                            let e = v * nacc + i * tt + j;
                            acc[e] = fma(wdv[i] * adv, f32::cast_from(isum), acc[e]);
                        }
                    }
                }
            }
        }
        sync_cube();
    }
    #[unroll(vt == 1)]
    for v in 0..vt {
        let id = UNIT_POS_X as usize * vt + v;
        let ty = id / 16;
        let tx = id % 16;
        #[unroll]
        for i in 0..tr {
            #[unroll]
            for j in 0..tt {
                let r = r0 + ty + 8 * i;
                let t = t0 + tx + 16 * j;
                if r < rows && t < tokens {
                    out[t * rows + r] = acc[v * nacc + i * tt + j];
                }
            }
        }
    }
}

/// F32-mode GEMM, register-tiled: the [`qgemm_q8`] tile, one 32-value chunk per shared-memory stage
/// (dequantised f32 weights `code·d_w`, f32 activations, rows padded to [`GEMM_WSTRIDE`]); every
/// output takes `acc = fma(w, x, acc)` element by element along K in order — `order::gemm_f32_row`
/// bit for bit. Launched unchecked: the same guards as [`qgemm_q8`].
///
/// `tr` (rows per thread) sets the warps per cube: a cube has `16` columns of tokens, so
/// `GEMM_ROWS/tr` row groups and `GEMM_ROWS·16/tr` threads. Metal measured 11-11: the kernel is
/// latency-bound, not issue-bound — one 32-value stage costs 8.6 µs at 544 instructions per thread
/// (128 threads, 4 warps) and 18.1 µs at 2560 (8 rows per thread), i.e. ~6.6 cycles per instruction
/// with nothing resident to hide a stall. Fewer rows per thread = more warps per cube = more
/// latency hidden; `tr` 2 (512 threads) is 2.4× faster than `tr` 8 on `5120×17408 t91`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemm_f32(
    w: &Tensor<i32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] kind: u32,
    #[comptime] tt: usize,
    #[comptime] vt: usize,
    #[comptime] tr: usize,
) {
    let bn = comptime![16 * tt];
    let ws = comptime![GEMM_WSTRIDE];
    let rg = comptime![GEMM_ROWS / tr];
    let nacc = comptime![tr * tt];
    let sub = (group / 32) as usize;
    let bb = (2 + group / 4) as usize;
    let rb = row_bytes as usize;
    let nu = CUBE_DIM_X as usize;
    let t0 = CUBE_POS_X as usize * bn;
    let r0 = CUBE_POS_Y as usize * comptime![GEMM_ROWS];
    let (rows, k, tokens) = (rows as usize, k as usize, tokens as usize);
    let kb = k / 32;
    let mut wsh = Shared::<[f32]>::new_slice(comptime![GEMM_ROWS * GEMM_WSTRIDE]);
    let mut ash = Shared::<[f32]>::new_slice(comptime![16 * GEMM_MAX_TT * GEMM_WSTRIDE]);
    let mut acc = Array::<f32>::new(comptime![vt * tr * tt]);
    #[unroll(vt == 1)]
    for v in 0..vt {
        #[unroll]
        for e in 0..nacc {
            acc[v * nacc + e] = 0.0f32;
        }
    }
    for c in 0..kb {
        let mut idx = UNIT_POS_X as usize;
        while idx < comptime![GEMM_ROWS * 8] {
            let rr = idx / 8;
            let m = idx % 8;
            let r = r0 + rr;
            let dst = rr * ws + 4 * m;
            if r < rows {
                if comptime![kind == KIND_AFFINE2] {
                    let blk = r * rb + (c / sub) * bb;
                    let dw = f16_at(w, blk);
                    let b = byte_at(w, blk + 2 + 8 * (c % sub) + m);
                    #[unroll]
                    for i in 0..4u32 {
                        let code = ((b >> (2 * i)) & 3) as i32 - 1;
                        wsh[dst + i as usize] = f32::cast_from(code) * dw;
                    }
                } else {
                    let blk = r * rb + c * 34;
                    let dw = f16_at(w, blk);
                    let word = word_at_even(w, blk + 2 + 4 * m);
                    #[unroll]
                    for i in 0..4u32 {
                        wsh[dst + i as usize] = f32::cast_from(sbyte(word, i)) * dw;
                    }
                }
            } else {
                #[unroll]
                for i in 0..4usize {
                    wsh[dst + i] = 0.0f32;
                }
            }
            idx += nu;
        }
        let mut idx = UNIT_POS_X as usize;
        while idx < bn * 32 {
            let tl = idx / 32;
            let j = idx % 32;
            let t = t0 + tl;
            let mut av = 0.0f32;
            if t < tokens {
                av = x[t * k + c * 32 + j];
            }
            ash[tl * ws + j] = av;
            idx += nu;
        }
        sync_cube();
        #[unroll(vt == 1)]
        for v in 0..vt {
            let id = UNIT_POS_X as usize * vt + v;
            let ty = id / 16;
            let tx = id % 16;
            #[unroll]
            for e in 0..32usize {
                let mut wv = Array::<f32>::new(comptime![GEMM_MAX_TR]);
                #[unroll]
                for i in 0..tr {
                    wv[i] = wsh[(ty + rg * i) * ws + e];
                }
                #[unroll]
                for j in 0..tt {
                    let a = ash[(tx + 16 * j) * ws + e];
                    #[unroll]
                    for i in 0..tr {
                        let q = v * nacc + i * tt + j;
                        acc[q] = fma(wv[i], a, acc[q]);
                    }
                }
            }
        }
        sync_cube();
    }
    #[unroll(vt == 1)]
    for v in 0..vt {
        let id = UNIT_POS_X as usize * vt + v;
        let ty = id / 16;
        let tx = id % 16;
        #[unroll]
        for i in 0..tr {
            #[unroll]
            for j in 0..tt {
                let r = r0 + ty + rg * i;
                let t = t0 + tx + 16 * j;
                if r < rows && t < tokens {
                    out[t * rows + r] = acc[v * nacc + i * tt + j];
                }
            }
        }
    }
}

/// F32-mode GEMM on 8×8×8 f32 cooperative matrices (Metal `simdgroup_float8x8`; selected where the
/// runtime reports that configuration, see `launch`). A cube of `sg_t × sg_r` planes computes
/// `T = 8·ft·sg_t` tokens × `R = 8·fr·sg_r` rows; plane `p` owns tokens `8·ft·(p / sg_r) .. +8·ft`
/// and rows `8·fr·(p % sg_r) .. +8·fr` (`ft × fr` accumulator fragments). The cube has `2·R`
/// threads (`fr = 2·sg_t`): per 32-value K chunk thread `(row, half)` dequantises 16 weights
/// (`code·d_w`, exact in f32) into shared memory as 8×8 blocks (each block contiguous, row major).
/// Activations are read as fragments straight from `x` (`direct`: every token of the tile exists)
/// or staged the same way (the last, partial token tile). Chunk c+1's global data is fetched into
/// registers before chunk c's multiplies. Cube X covers tokens `t_base + T·X ..`.
///
/// Numerics: f32 products and f32 accumulation like [`qgemm_f32`]; the order inside an 8-wide
/// k-step is the hardware's (measured on the M5: equal to `order::gemm_f32_row` bit for bit on
/// the probe's samples, not guaranteed). The output is stored straight from the fragments into a
/// token-padded buffer (see `launch`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemm_f32_sg(
    w: &Tensor<i32>,
    x: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    row_bytes: u32,
    group: u32,
    t_base: u32,
    #[comptime] kind: u32,
    #[comptime] direct: bool,
    #[comptime] ft: usize,
    #[comptime] fr: usize,
    #[comptime] sg_t: usize,
    #[comptime] sg_r: usize,
) {
    let tile_t = comptime![8 * ft * sg_t];
    let tile_r = comptime![8 * fr * sg_r];
    let nthreads = comptime![32 * sg_t * sg_r];
    let apt = comptime![tile_t * 32 / (32 * sg_t * sg_r)];
    let wsize = comptime![tile_r * 32];
    let sub = (group / 32) as usize;
    let bb = (2 + group / 4) as usize;
    let rb = row_bytes as usize;
    let tid = UNIT_POS as usize;
    let plane = UNIT_POS_Y as usize;
    let t0 = t_base as usize + CUBE_POS_X as usize * tile_t;
    let r0 = CUBE_POS_Y as usize * tile_r;
    let (rows, k, tokens) = (rows as usize, k as usize, tokens as usize);
    let kb = k / 32;
    let mut smem = Shared::<[f32]>::new_slice(comptime![if direct {
        tile_r * 32
    } else {
        (tile_r + tile_t) * 32
    }]);
    let pt = plane / sg_r;
    let pr = plane % sg_r;
    let mut acc = Sequence::<cmma::Matrix<f32>>::new();
    #[unroll]
    for _q in 0..comptime![ft * fr] {
        acc.push(cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            cmma::MatrixLayout::Undefined,
            0.0f32,
        ));
    }
    let rr = tid / 2;
    let hh = tid % 2;
    let r = r0 + rr;
    let wbase = 64 * (4 * (rr / 8)) + 8 * (rr % 8);
    let mut areg = Array::<f32>::new(comptime![if direct { 1usize } else { apt }]);
    let mut wraw = Array::<u32>::new(4usize);
    let mut wdv = 0.0f32;
    if !direct {
        #[unroll]
        for i in 0..apt {
            let idx = tid + nthreads * i;
            let t = t0 + idx / 32;
            let mut av = 0.0f32;
            if t < tokens {
                av = x[t * k + idx % 32];
            }
            areg[i] = av;
        }
    }
    if r < rows {
        let blk = r * rb;
        wdv = f16_at(w, blk);
        if comptime![kind == KIND_AFFINE2] {
            wraw[0] = word_at_even(w, blk + 2 + 4 * hh);
        } else {
            #[unroll]
            for m in 0..4usize {
                wraw[m] = word_at_even(w, blk + 2 + 16 * hh + 4 * m);
            }
        }
    }
    for c in 0..kb {
        if !direct {
            #[unroll]
            for i in 0..apt {
                let idx = tid + nthreads * i;
                let tl = idx / 32;
                let kk = idx % 32;
                smem[wsize + 64 * (4 * (tl / 8) + kk / 8) + 8 * (tl % 8) + kk % 8] = areg[i];
            }
        }
        if comptime![kind == KIND_AFFINE2] {
            let codes = wraw[0];
            #[unroll]
            for i in 0..16u32 {
                let code = ((codes >> (2 * i)) & 3) as i32 - 1;
                let kk = 16 * hh + i as usize;
                smem[wbase + 64 * (kk / 8) + kk % 8] = f32::cast_from(code) * wdv;
            }
        } else {
            #[unroll]
            for m in 0..4u32 {
                let word = wraw[m as usize];
                #[unroll]
                for i in 0..4u32 {
                    let kk = 16 * hh + (4 * m + i) as usize;
                    smem[wbase + 64 * (kk / 8) + kk % 8] = f32::cast_from(sbyte(word, i)) * wdv;
                }
            }
        }
        sync_cube();
        let cn = c + 1;
        if cn < kb {
            if !direct {
                #[unroll]
                for i in 0..apt {
                    let idx = tid + nthreads * i;
                    let t = t0 + idx / 32;
                    let mut av = 0.0f32;
                    if t < tokens {
                        av = x[t * k + cn * 32 + idx % 32];
                    }
                    areg[i] = av;
                }
            }
            if r < rows {
                if comptime![kind == KIND_AFFINE2] {
                    let blk = r * rb + (cn / sub) * bb;
                    wdv = f16_at(w, blk);
                    wraw[0] = word_at_even(w, blk + 2 + 8 * (cn % sub) + 4 * hh);
                } else {
                    let blk = r * rb + cn * 34;
                    wdv = f16_at(w, blk);
                    #[unroll]
                    for m in 0..4usize {
                        wraw[m] = word_at_even(w, blk + 2 + 16 * hh + 4 * m);
                    }
                }
            }
        }
        #[unroll]
        for ks in 0..4usize {
            let mut fb = Sequence::<cmma::Matrix<f32>>::new();
            #[unroll]
            for j in 0..fr {
                // SAFETY: loaded from shared memory right below, before any use.
                let mut b = unsafe {
                    cmma::Matrix::<f32>::uninitialized(
                        MatrixIdent::B,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::ColMajor,
                    )
                };
                let offb = 64 * (4 * (fr * pr + j) + ks);
                cmma::load(&mut b, smem.slice(offb, offb + 64), 8u32);
                fb.push(b);
            }
            #[unroll]
            for i in 0..ft {
                // SAFETY: loaded right below (shared memory or `x`), before any use.
                let mut a = unsafe {
                    cmma::Matrix::<f32>::uninitialized(
                        MatrixIdent::A,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::RowMajor,
                    )
                };
                if direct {
                    let off = (t0 + 8 * (ft * pt + i)) * k + c * 32 + 8 * ks;
                    cmma::load(&mut a, x.slice(off, off + 7 * k + 8), k as u32);
                } else {
                    let off = wsize + 64 * (4 * (ft * pt + i) + ks);
                    cmma::load(&mut a, smem.slice(off, off + 64), 8u32);
                }
                #[unroll]
                for j in 0..fr {
                    let q = comptime![i * fr + j];
                    cmma::execute::<f32, f32, f32, f32, cmma::Plane>(
                        &a,
                        fb.index(j),
                        acc.index(q),
                        acc.index(q),
                    );
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for i in 0..ft {
        #[unroll]
        for j in 0..fr {
            let q = comptime![i * fr + j];
            let t = t0 + 8 * (ft * pt + i);
            let r = r0 + 8 * (fr * pr + j);
            if r < rows {
                let off = t * rows + r;
                cmma::store(
                    out.slice_mut(off, off + 7 * rows + 8),
                    acc.index(q),
                    rows as u32,
                    cmma::MatrixLayout::RowMajor,
                );
            }
        }
    }
}

/// Tensor-core GEMM: shared-memory row stride in words (`GEMM_KC·8` + 4: the fragment reads of a
/// warp — 8 rows × 4 words — hit 32 distinct banks).
pub const GEMM_MMA_STRIDE: usize = GEMM_KC * 8 + 4;
/// Tensor-core GEMM: tokens per cube (2 warp columns × 32).
pub const GEMM_MMA_TOKENS: usize = 64;

/// One `m16n8k32` i8 → i32 tensor-core product of the A fragment (16 rows from `wbase`) and the
/// B fragment (8 tokens from `abase`) of chunk `kc`, with a zero accumulator: the exact integer
/// `isum` of one 32-value chunk for each of the 16 × 8 outputs, in the lane layout of the
/// runtime's [`cmma::MmaDefinition`] (`position_of_nth`). Each 4-element register vector is 4
/// consecutive K values of one row (A, row major) or one token (B, column major) — one packed word
/// of shared memory.
#[cube]
fn mma_chunk(
    wsh: &Shared<[i32]>,
    ash: &Shared<[i32]>,
    wbase: usize,
    abase: usize,
    kc: usize,
) -> Array<i32> {
    let def = cmma::MmaDefinition::<i8, i8, i32>::new(16usize, 8usize, 32usize);
    let lane = UNIT_POS_PLANE;
    let ms = comptime![GEMM_MMA_STRIDE];
    let elems_a = def.elems_per_lane(MatrixIdent::A);
    let vs_a = def.vector_size(MatrixIdent::A);
    let size!(NA) = vs_a;
    let nva = comptime!(elems_a / vs_a);
    let elems_b = def.elems_per_lane(MatrixIdent::B);
    let vs_b = def.vector_size(MatrixIdent::B);
    let size!(NB) = vs_b;
    let nvb = comptime!(elems_b / vs_b);
    let elems_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let vs_c = def.vector_size(MatrixIdent::Accumulator);
    let size!(NC) = vs_c;
    let nvc = comptime!(elems_c / vs_c);
    let mut ra = Array::<Vector<i8, NA>>::new(nva);
    #[unroll]
    for i in 0..nva {
        let (row, col) = def.position_of_nth(lane, (i * vs_a) as u32, MatrixIdent::A);
        let word = wsh[wbase + row as usize * ms + kc * 8 + col as usize / 4];
        ra[i] = Vector::<i8, NA>::reinterpret(word);
    }
    let mut rb = Array::<Vector<i8, NB>>::new(nvb);
    #[unroll]
    for i in 0..nvb {
        let (krow, col) = def.position_of_nth(lane, (i * vs_b) as u32, MatrixIdent::B);
        let word = ash[abase + col as usize * ms + kc * 8 + krow as usize / 4];
        rb[i] = Vector::<i8, NB>::reinterpret(word);
    }
    let mut rc = Array::<Vector<i32, NC>>::new(nvc);
    #[unroll]
    for i in 0..nvc {
        rc[i] = Vector::new(0i32);
    }
    let rd = def.execute(&ra, &rb, &rc);
    let mut out = Array::<i32>::new(elems_c);
    #[unroll]
    for i in 0..nvc {
        #[unroll]
        for e in 0..vs_c {
            out[i * vs_c + e] = rd[i].extract(e);
        }
    }
    out
}

/// Q8-mode GEMM on int8 tensor cores (`mma.m16n8k32` s8·s8 → s32; selected when the runtime reports
/// that configuration, see `launch`). A cube of 4 warps computes 64 rows × 64 tokens; warp
/// `(wr, wt)` = `(w / 2, w % 2)` owns rows `32·wr .. +32` and tokens `32·wt .. +32` (2 × 4
/// fragments of 16 × 8). K is staged [`GEMM_KC`] chunks at a time through shared memory exactly as
/// in [`qgemm_q8`] (packed signed bytes, rows padded to [`GEMM_MMA_STRIDE`] words). One mma covers
/// one 32-value chunk with a zero accumulator, so it yields the exact integer `isum` of that chunk;
/// then each lane applies `acc = fma(d_w·d_a, isum, acc)` to its outputs, chunks in order — the
/// documented GEMM order, bit for bit the same outputs as [`qgemm_q8`]. Launched unchecked with
/// 128 units (4 full warps; every lane reaches every mma): the same guards as [`qgemm_q8`].
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub fn qgemm_q8_mma(
    w: &Tensor<i32>,
    xq: &Tensor<i32>,
    xd: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    k: u32,
    tokens: u32,
    row_bytes: u32,
    group: u32,
    #[comptime] kind: u32,
) {
    let def = cmma::MmaDefinition::<i8, i8, i32>::new(16usize, 8usize, 32usize);
    let elems_c = def.elems_per_lane(MatrixIdent::Accumulator);
    let kc_n = comptime![GEMM_KC];
    let ms = comptime![GEMM_MMA_STRIDE];
    let bn = comptime![GEMM_MMA_TOKENS];
    let sub = (group / 32) as usize;
    let bb = (2 + group / 4) as usize;
    let rb = row_bytes as usize;
    let nu = CUBE_DIM_X as usize;
    let t0 = CUBE_POS_X as usize * bn;
    let r0 = CUBE_POS_Y as usize * comptime![GEMM_ROWS];
    let (rows, k, tokens) = (rows as usize, k as usize, tokens as usize);
    let kb = k / 32;
    let warp = UNIT_POS_X as usize / 32;
    let wrow = (warp / 2) * 32;
    let wtok = (warp % 2) * 32;
    let lane = UNIT_POS_PLANE;
    let mut wsh = Shared::<[i32]>::new_slice(comptime![GEMM_ROWS * GEMM_MMA_STRIDE]);
    let mut ash = Shared::<[i32]>::new_slice(comptime![GEMM_MMA_TOKENS * GEMM_MMA_STRIDE]);
    let mut wd = Shared::<[f32]>::new_slice(comptime![GEMM_ROWS * GEMM_KC]);
    let mut ad = Shared::<[f32]>::new_slice(comptime![GEMM_MMA_TOKENS * GEMM_KC]);
    let nacc = comptime!(8 * elems_c);
    let mut acc = Array::<f32>::new(nacc);
    #[unroll]
    for e in 0..nacc {
        acc[e] = 0.0f32;
    }
    let stages = kb.div_ceil(kc_n);
    for s in 0..stages {
        let c0 = s * kc_n;
        let mut idx = UNIT_POS_X as usize;
        while idx < comptime![GEMM_ROWS * GEMM_KC] {
            let rr = idx / kc_n;
            let kc = idx % kc_n;
            let r = r0 + rr;
            let c = c0 + kc;
            let dst = rr * ms + kc * 8;
            if r < rows && c < kb {
                if comptime![kind == KIND_AFFINE2] {
                    let blk = r * rb + (c / sub) * bb;
                    let off = blk + 2 + 8 * (c % sub);
                    let w0 = word_at_even(w, off);
                    let w1 = word_at_even(w, off + 4);
                    #[unroll]
                    for m in 0..4usize {
                        let sh = (8 * m) as u32;
                        wsh[dst + m] = i32::reinterpret(affine_byte_codes((w0 >> sh) & 0xFF));
                        wsh[dst + 4 + m] = i32::reinterpret(affine_byte_codes((w1 >> sh) & 0xFF));
                    }
                    wd[rr * kc_n + kc] = f16_at(w, blk);
                } else {
                    let blk = r * rb + c * 34;
                    #[unroll]
                    for m in 0..8usize {
                        wsh[dst + m] = i32::reinterpret(word_at_even(w, blk + 2 + 4 * m));
                    }
                    wd[rr * kc_n + kc] = f16_at(w, blk);
                }
            } else {
                #[unroll]
                for m in 0..8usize {
                    wsh[dst + m] = 0i32;
                }
                wd[rr * kc_n + kc] = 0.0f32;
            }
            idx += nu;
        }
        let mut idx = UNIT_POS_X as usize;
        while idx < comptime![GEMM_MMA_TOKENS * GEMM_KC * 8] {
            let tl = idx / comptime![GEMM_KC * 8];
            let q = idx % comptime![GEMM_KC * 8];
            let t = t0 + tl;
            let mut av = 0i32;
            if t < tokens && c0 + q / 8 < kb {
                av = xq[(t * kb + c0) * 8 + q];
            }
            ash[tl * ms + q] = av;
            idx += nu;
        }
        let mut idx = UNIT_POS_X as usize;
        while idx < comptime![GEMM_MMA_TOKENS * GEMM_KC] {
            let tl = idx / kc_n;
            let kc = idx % kc_n;
            let t = t0 + tl;
            let mut adv = 0.0f32;
            if t < tokens && c0 + kc < kb {
                adv = xd[t * kb + c0 + kc];
            }
            ad[tl * kc_n + kc] = adv;
            idx += nu;
        }
        sync_cube();
        #[unroll]
        for kc in 0..kc_n {
            if c0 + kc < kb {
                #[unroll]
                for fa in 0..2usize {
                    #[unroll]
                    for fb in 0..4usize {
                        let isum =
                            mma_chunk(&wsh, &ash, (wrow + 16 * fa) * ms, (wtok + 8 * fb) * ms, kc);
                        #[unroll]
                        for e in 0..elems_c {
                            let (row, col) =
                                def.position_of_nth(lane, e as u32, MatrixIdent::Accumulator);
                            let rl = wrow + 16 * fa + row as usize;
                            let tl = wtok + 8 * fb + col as usize;
                            let q = (fa * 4 + fb) * elems_c + e;
                            acc[q] = fma(
                                wd[rl * kc_n + kc] * ad[tl * kc_n + kc],
                                f32::cast_from(isum[e]),
                                acc[q],
                            );
                        }
                    }
                }
            }
        }
        sync_cube();
    }
    #[unroll]
    for fa in 0..2usize {
        #[unroll]
        for fb in 0..4usize {
            #[unroll]
            for e in 0..elems_c {
                let (row, col) = def.position_of_nth(lane, e as u32, MatrixIdent::Accumulator);
                let r = r0 + wrow + 16 * fa + row as usize;
                let t = t0 + wtok + 8 * fb + col as usize;
                if r < rows && t < tokens {
                    out[t * rows + r] = acc[(fa * 4 + fb) * elems_c + e];
                }
            }
        }
    }
}

/// Read-bandwidth probe (benches only): thread `i` of the grid sums 128-bit vectors
/// `i, i + n, i + 2n, …` (`n` threads in all, `per` loads each) and writes its sum.
#[cube(launch_unchecked)]
pub fn bw_probe_f4(
    x4: &Tensor<F4>,
    out: &mut Tensor<f32>,
    n: u32,
    off: u32,
    #[comptime] per: usize,
) {
    let i =
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM as usize + UNIT_POS as usize;
    let n = n as usize;
    let o = off as usize;
    let mut s = 0.0f32;
    #[unroll]
    for q in 0..per {
        let v = x4[o + i + q * n];
        s += v.extract(0usize) + v.extract(1usize) + v.extract(2usize) + v.extract(3usize);
    }
    out[i] = s;
}

/// [`bw_probe_f4`] with 32-bit scalar loads.
#[cube(launch_unchecked)]
pub fn bw_probe_u32(
    w: &Tensor<i32>,
    out: &mut Tensor<f32>,
    n: u32,
    off: u32,
    #[comptime] per: usize,
) {
    let i =
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM as usize + UNIT_POS as usize;
    let n = n as usize;
    let o = off as usize;
    let mut s = 0u32;
    #[unroll]
    for q in 0..per {
        s += u32::reinterpret(w[o + i + q * n]);
    }
    out[i] = f32::cast_from(s);
}
