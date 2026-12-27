// SPDX-License-Identifier: Apache-2.0

//! Task M4-D12 (H), template T-D: the decoder of `iq3_s` ← `q:kq.rs:1391–1405` (host `more.rs:383–401`; grid from `tab`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- iq3_s`.
//!

use crate::cube::kernels::F4;
use crate::sk::fmt::Grid;
use crate::sk::step::{byte_at, dot_words, half_at, part_codes, word_at};
use cubecl::prelude::*;
use konyok_backend::cubecl;

/// Byte `i` (0..4) of `word`.
#[cube]
fn byte_of(word: u32, i: u32) -> u32 {
    (word >> (8 * i)) & 0xFF
}

/// The sign of value `j` from the sign byte `s`: bit `j` set → −1 (ggml `kmask_iq2xs` is `1 << j`).
#[cube]
fn sign_of(s: u32, j: u32) -> f32 {
    if (s >> j) & 1 != 0 { -1.0f32 } else { 1.0f32 }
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
    let l0 = (kb % 32) / 8;
    raw[o] = crate::cube::kernels::word_at_even(w, b) & 0xFFFF;
    raw[o + 1] = crate::cube::kernels::word_at_even(w, b + 2 + 8 * ib32 + 2 * l0);
    raw[o + 2] = byte_at(w, b + 66 + ib32);
    raw[o + 3] = crate::cube::kernels::word_at_even(w, b + 74 + 4 * ib32 + l0) & 0xFFFF;
    raw[o + 4] = byte_at(w, b + 106 + ib32 / 2);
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
    let ib32 = kb / 32;
    let l0 = (kb % 32) / 8;
    let d = crate::cube::kernels::f16_bits_to_f32(raw[o]);
    let sc = (raw[o + 4] >> (4 * ((ib32 % 2) as u32))) & 0xF;
    let db = d * f32::cast_from(1 + 2 * sc);
    let h = raw[o + 2];
    let qs = raw[o + 1];
    let sg = raw[o + 3];
    #[unroll]
    for t in 0..2usize {
        let g = l0 + t;
        let q1 = byte_of(qs, (2 * t) as u32);
        let q2 = byte_of(qs, (2 * t + 1) as u32);
        let g1 = u32::reinterpret(tab[(q1 | ((h << ((8 - 2 * g) as u32)) & 256)) as usize]);
        let g2 = u32::reinterpret(tab[(q2 | ((h << ((7 - 2 * g) as u32)) & 256)) as usize]);
        let s = byte_of(sg, t as u32);
        #[unroll]
        for j in 0..4u32 {
            v[8 * t + j as usize] = db * f32::cast_from((g1 >> (8 * j)) & 0xFF) * sign_of(s, j);
            v[8 * t + j as usize + 4] =
                db * f32::cast_from((g2 >> (8 * j)) & 0xFF) * sign_of(s, j + 4);
        }
    }
}

/// Values `32u ..` of the row: eight grid entries, the scale once.
#[cube]
fn dot_step(w: &Tensor<i32>, grid: &Grid<'_>, row: usize, u: usize, y: &Array<F4>) -> f32 {
    let b = row + (u / 8) * 110;
    let part = u % 8;
    let (left, right) = part_codes(w, b, part);
    let top = byte_at(w, b + 66 + part);
    let signs = word_at(w, b + 74 + 4 * part);
    let mut sum = dot_words(
        grid,
        (left & 0xFF) | ((top << 8) & 256),
        ((left >> 8) & 0xFF) | ((top << 7) & 256),
        signs,
        y[0],
        y[1],
    );
    sum += dot_words(
        grid,
        ((left >> 16) & 0xFF) | ((top << 6) & 256),
        (left >> 24) | ((top << 5) & 256),
        signs >> 8,
        y[2],
        y[3],
    );
    sum += dot_words(
        grid,
        (right & 0xFF) | ((top << 4) & 256),
        ((right >> 8) & 0xFF) | ((top << 3) & 256),
        signs >> 16,
        y[4],
        y[5],
    );
    sum += dot_words(
        grid,
        ((right >> 16) & 0xFF) | ((top << 2) & 256),
        (right >> 24) | ((top << 1) & 256),
        signs >> 24,
        y[6],
        y[7],
    );
    let scale = (byte_at(w, b + 106 + part / 2) >> ((4 * (part % 2)) as u32)) & 0xF;
    half_at(w, b) * f32::cast_from(1 + 2 * scale) * sum
}

crate::sk::fmt::grid_format! {
    /// IQ3_S: `f16 d; u8 grid[64]; u8 grid_high[8]; u8 signs[32]; u4 scale[8]`.
    IQ3_S { name: "iq3_s", bytes: 110, entry_words: 1 }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    crate::ggml_tables::IQ3S_GRID
        .iter()
        .map(|&v| v as i32)
        .collect()
}
