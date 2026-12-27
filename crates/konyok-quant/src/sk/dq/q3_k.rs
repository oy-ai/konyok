// SPDX-License-Identifier: Apache-2.0

//! Task M4-D07 (H), template T-D: the decoder of `q3_k` ← `q:kq.rs:1334–1347` (host `more.rs:275–309`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q3_k`.
//!

use crate::cube::kernels::F4;
use crate::sk::fmt::Grid;
use crate::sk::step::{dot, half_at, signed_bytes, words_at};
use cubecl::prelude::*;
use konyok_backend::cubecl;

/// The 32-bit little-endian word starting at byte `off` (`off` even: one or two words read).
#[cube]
fn word_at_even(w: &Tensor<i32>, off: usize) -> u32 {
    let lo = u32::reinterpret(w[off / 4]);
    let mut out = lo;
    if !off.is_multiple_of(4) {
        let hi = u32::reinterpret(w[off / 4 + 1]);
        out = (lo >> 16) | (hi << 16);
    }
    out
}

/// IEEE f16 bits → f32 (exact; normals by re-biasing, subnormals as `m · 2⁻²⁴`).
#[cube]
fn f16_bits_to_f32(h: u32) -> f32 {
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

#[cube]
#[allow(unused_variables)]
pub(crate) fn ld(
    w: &Tensor<i32>,
    tab: &Tensor<i32>,
    b: usize,
    kb: usize,
    raw: &mut Array<u32>,
    o: usize,
    #[comptime] group: u32,
) {
    let n = kb / 128;
    let h0 = kb % 32;
    let q0 = 32 + 32 * n + h0;
    raw[o] = word_at_even(w, b + q0);
    raw[o + 1] = word_at_even(w, b + q0 + 4);
    raw[o + 2] = word_at_even(w, b + q0 + 8);
    raw[o + 3] = word_at_even(w, b + q0 + 12);
    raw[o + 4] = word_at_even(w, b + h0);
    raw[o + 5] = word_at_even(w, b + h0 + 4);
    raw[o + 6] = word_at_even(w, b + h0 + 8);
    raw[o + 7] = word_at_even(w, b + h0 + 12);
    raw[o + 8] = word_at_even(w, b + 96);
    raw[o + 9] = word_at_even(w, b + 100);
    raw[o + 10] = word_at_even(w, b + 104);
    raw[o + 11] = word_at_even(w, b + 108) & 0xFFFF;
}

#[cube]
#[allow(unused_variables)]
pub(crate) fn dc(
    raw: &Array<u32>,
    tab: &Tensor<i32>,
    o: usize,
    kb: usize,
    v: &mut Array<f32>,
    #[comptime] group: u32,
) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let kb = kb as u32;
    let n = kb / 128;
    let s = (kb % 128) / 32;
    let half = (kb / 16) % 2;
    let is = n * 8 + s * 2 + half;
    let shift = 2 * s;
    let bit = 4 * n + s;
    let d_all = f16_bits_to_f32(raw[o + 11] & 0xFFFF);
    let a0 = raw[o + 8];
    let a1 = raw[o + 9];
    let a2 = raw[o + 10];
    let aux0 = (a0 & KMASK2) | ((a2 & KMASK1) << 4);
    let aux1 = (a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4);
    let aux2 = ((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4);
    let aux3 = ((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4);
    let q4 = is / 4;
    let r4 = is % 4;
    let mut sel = aux3;
    if q4 == 0 {
        sel = aux0;
    }
    if q4 == 1 {
        sel = aux1;
    }
    if q4 == 2 {
        sel = aux2;
    }
    let sc = ((sel >> (8 * r4)) & 0xFF) as i32;
    let dl = d_all * f32::cast_from(sc - 32);
    #[unroll]
    for l in 0..16usize {
        let sh = (8 * (l % 4)) as u32;
        let qb = (raw[o + l / 4] >> sh) & 0xFF;
        let hb = (raw[o + 4 + l / 4] >> sh) & 0xFF;
        let q_code = (qb >> shift) & 3;
        let hm_set = (hb >> bit) & 1;
        let val = (q_code as i32) - 4 + 4 * (hm_set as i32);
        v[l] = dl * f32::cast_from(val);
    }
}

/// Byte `i` (< 12) of the three words `a`, `b`, `c`.
#[cube]
fn byte_of_three(a: u32, b: u32, c: u32, i: usize) -> u32 {
    let mut word = c;
    if i < 4 {
        word = a;
    } else if i < 8 {
        word = b;
    }
    (word >> ((8 * (i % 4)) as u32)) & 0xFF
}

/// The 6-bit scale `i` (0..16) of the block's 12 scale bytes (words `a`, `b`, `c`), minus 32.
#[cube]
fn scale_of(a: u32, b: u32, c: u32, i: usize) -> f32 {
    let byte = byte_of_three(a, b, c, i % 8);
    let mut low = byte & 0xF;
    if i >= 8 {
        low = byte >> 4;
    }
    let high = (byte_of_three(a, b, c, 8 + i % 4) >> ((2 * (i / 4)) as u32)) & 3;
    f32::cast_from(low | (high << 4)) - 32.0f32
}

/// The activations of step `u`: a run of `width / 4` values of each of the four bit planes, 32 apart.
#[cube]
fn input_of_planes(
    x: &Tensor<F4>,
    first: usize,
    u: usize,
    y: &mut Array<F4>,
    #[comptime] width: usize,
) {
    let start = if comptime![width == 64] {
        (u / 4) * 256 + ((u % 4) / 2) * 128 + (u % 2) * 16
    } else {
        (u / 8) * 256 + ((u % 8) / 4) * 128 + ((u % 4) / 2) * 16 + (u % 2) * 8
    };
    let run = comptime![width / 16];
    #[unroll]
    for plane in 0..4usize {
        #[unroll]
        for i in 0..run {
            y[run * plane + i] = x[first + (start + 32 * plane) / 4 + i];
        }
    }
}

/// Step `u` of the row, a half-block, a byte half of it and (32-value steps) a byte quarter: plane `j` is bits `2j` of the code bytes and bit `4 * half + j` of the mask
/// bytes; a value is `q - 4` where its mask bit is clear, as a signed byte `q | 0xFC`.
#[cube]
#[allow(unused_variables)]
fn dot_step(
    w: &Tensor<i32>,
    grid: &Grid<'_>,
    row: usize,
    u: usize,
    y: &Array<F4>,
    #[comptime] width: usize,
) -> f32 {
    let run = comptime![width / 16];
    let b = row + (u / comptime![256 / width]) * 110;
    let (half, side, quarter) = if comptime![width == 64] {
        ((u % 4) / 2, u % 2, 0usize)
    } else {
        ((u % 8) / 4, (u % 4) / 2, u % 2)
    };
    let mut codes = Array::<u32>::new(run);
    let mut masks = Array::<u32>::new(run);
    let mut scales = Array::<u32>::new(3usize);
    if comptime![width == 64] {
        words_at(w, b + 32 + 32 * half + 16 * side, &mut codes, run);
        words_at(w, b + 16 * side, &mut masks, run);
    } else {
        words_at(w, b + 32 + 32 * half + 16 * side + 8 * quarter, &mut codes, run);
        words_at(w, b + 16 * side + 8 * quarter, &mut masks, run);
    }
    words_at(w, b + 96, &mut scales, 3usize);
    let mut total = 0.0f32;
    #[unroll]
    for plane in 0..4usize {
        let bit = (4 * half + plane) as u32;
        let mut sum = 0.0f32;
        #[unroll]
        for i in 0..run {
            let clear = !(masks[i] >> bit) & 0x0101_0101u32;
            let values = ((codes[i] >> ((2 * plane) as u32)) & 0x0303_0303u32) | (clear * 0xFCu32);
            sum += dot(signed_bytes(values), y[run * plane + i]);
        }
        total += scale_of(scales[0], scales[1], scales[2], 8 * half + 2 * plane + side) * sum;
    }
    half_at(w, b + 108) * total
}

crate::sk::fmt::format_type! {
    /// Q3_K: `u8 high_bit[32]; u2 q[256]; u6 scale[16]; f16 d`, in steps of `WIDTH` values: 64 (a run
    /// of 16 values of each of a half-block's four bit planes, whose code bytes are read once) or 32
    /// (a run of 8, half the bytes per lane).
    Q3_K<const WIDTH> {
        name: "q3_k",
        values: 256,
        bytes: 110,
        load: ld(0u32),
        decode: dc(0u32),
        step: WIDTH as usize,
        input: input_of_planes(WIDTH as usize),
        dot: dot_step(WIDTH as usize),
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
