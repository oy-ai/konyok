// SPDX-License-Identifier: Apache-2.0

//! Task M4-D11 (H), template T-D: the decoder of `iq3_xxs` ← `q:kq.rs:1377–1390` (host `more.rs:365–382`; grid from `tab`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- iq3_xxs`.
//!

use crate::cube::kernels::F4;
use crate::sk::fmt::Grid;
use crate::sk::step::{dot_words, half_at, part_codes, with_parity, word_at};
use cubecl::prelude::*;
use konyok_backend::cubecl;

/// The little-endian 32 bits at byte `off` (any alignment): two aligned words, funnel-shifted
/// (`q:kq_gemv_iq.rs:189–198`; the `sh == 0` arm keeps every shift below 32).
#[cube]
fn ld32(w: &Tensor<i32>, off: usize) -> u32 {
    let wi = off / 4;
    let sh = ((off % 4) * 8) as u32;
    let a = u32::reinterpret(w[wi]);
    if sh == 0 {
        a
    } else {
        let b = u32::reinterpret(w[wi + 1]);
        (a >> sh) | (b << (32 - sh))
    }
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
    let ib32 = kb / 32;
    let half = (kb / 16) % 2;
    raw[o] = (u32::reinterpret(w[b / 4]) >> (((b % 4) * 8) as u32)) & 0xFFFF;
    raw[o + 1] = ld32(w, b + 2 + 8 * ib32 + 4 * half);
    raw[o + 2] = ld32(w, b + 66 + 4 * ib32);
    #[unroll]
    for i in 3..crate::sk::RAW {
        raw[o + i] = 0u32;
    }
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
    let half = (kb / 16) % 2;
    let d = crate::cube::kernels::f16_bits_to_f32(raw[o] & 0xFFFF);
    let aux = raw[o + 2];
    let db = d * (0.5f32 + f32::cast_from(aux >> 28)) * 0.5f32;
    let q4 = raw[o + 1];
    #[unroll]
    for h in 0..2usize {
        let l = 2 * half + h;
        let g1 = u32::reinterpret(tab[((q4 >> (16 * h) as u32) & 0xFF) as usize]);
        let g2 = u32::reinterpret(tab[((q4 >> (16 * h + 8) as u32) & 0xFF) as usize]);
        let s7 = (aux >> (7 * l) as u32) & 127;
        let mut p = s7;
        p = p ^ (p >> 16);
        p = p ^ (p >> 8);
        p = p ^ (p >> 4);
        p = p ^ (p >> 2);
        p = p ^ (p >> 1);
        let signs = s7 | ((p & 1) << 7);
        #[unroll]
        for j in 0..4usize {
            let mut s1 = 1.0f32;
            if (signs >> j as u32) & 1 != 0 {
                s1 = -1.0f32;
            }
            let mut s2 = 1.0f32;
            if (signs >> (j + 4) as u32) & 1 != 0 {
                s2 = -1.0f32;
            }
            v[8 * h + j] = db * f32::cast_from((g1 >> (8 * j) as u32) & 0xFF) * s1;
            v[8 * h + j + 4] = db * f32::cast_from((g2 >> (8 * j) as u32) & 0xFF) * s2;
        }
    }
}

/// Values `32u ..` of the row: eight grid entries, the scale once.
#[cube]
fn dot_step(w: &Tensor<i32>, grid: &Grid<'_>, row: usize, u: usize, y: &Array<F4>) -> f32 {
    let b = row + (u / 8) * 98;
    let part = u % 8;
    let (left, right) = part_codes(w, b, part);
    let packed = word_at(w, b + 66 + 4 * part);
    let first = with_parity(packed & 127);
    let second = with_parity((packed >> 7) & 127);
    let third = with_parity((packed >> 14) & 127);
    let last = with_parity((packed >> 21) & 127);
    let mut sum = dot_words(grid, left & 0xFF, (left >> 8) & 0xFF, first, y[0], y[1]);
    sum += dot_words(grid, (left >> 16) & 0xFF, left >> 24, second, y[2], y[3]);
    sum += dot_words(grid, right & 0xFF, (right >> 8) & 0xFF, third, y[4], y[5]);
    sum += dot_words(grid, (right >> 16) & 0xFF, right >> 24, last, y[6], y[7]);
    half_at(w, b) * (0.5f32 + f32::cast_from(packed >> 28)) * 0.5f32 * sum
}

crate::sk::fmt::grid_format! {
    /// IQ3_XXS: `f16 d; u8 grid[64]; (u28 signs; u4 scale)[8]`.
    IQ3_XXS { name: "iq3_xxs", bytes: 98, entry_words: 1 }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    crate::ggml_tables::IQ3XXS_GRID
        .iter()
        .map(|&v| v as i32)
        .collect()
}
