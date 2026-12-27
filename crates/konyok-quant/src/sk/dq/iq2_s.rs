// SPDX-License-Identifier: Apache-2.0

//! Task M4-D10 (H), template T-D: the decoder of `iq2_s` ← `q:kq.rs:1367–1376` (host `more.rs:345–364`; grid from `tab`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- iq2_s`.
//!

use crate::cube::kernels::F4;
use crate::sk::fmt::Grid;
use crate::sk::step::{byte_at, dot_pair, half_at, scale_halves, word_at};
use cubecl::prelude::*;
use konyok_backend::cubecl;

use crate::cube::kernels::f16_bits_to_f32;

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
    let ib = kb / 32;
    let l0 = (kb % 32) / 8;
    raw[o] = (u32::reinterpret(w[b / 4]) >> ((b % 4) * 8) as u32) & 0xFFFF;
    let qo = b + 2 + 4 * ib + l0;
    let so = b + 34 + 4 * ib + l0;
    raw[o + 1] = (u32::reinterpret(w[qo / 4]) >> ((qo % 4) * 8) as u32) & 0xFFFF;
    raw[o + 2] = (u32::reinterpret(w[so / 4]) >> ((so % 4) * 8) as u32) & 0xFFFF;
    let ho = b + 66 + ib;
    let co = b + 74 + ib;
    raw[o + 3] = (u32::reinterpret(w[ho / 4]) >> ((ho % 4) * 8) as u32) & 0xFF;
    raw[o + 4] = (u32::reinterpret(w[co / 4]) >> ((co % 4) * 8) as u32) & 0xFF;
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
    let d = f16_bits_to_f32(raw[o]);
    let l0 = (kb % 32) / 8;
    let qs = raw[o + 1];
    let signs = raw[o + 2];
    let qh = raw[o + 3];
    let sc = raw[o + 4];
    let mut db = d * (0.5 + f32::cast_from(sc & 0xF)) * 0.25;
    if l0 != 0 {
        db = d * (0.5 + f32::cast_from(sc >> 4)) * 0.25;
    }
    #[unroll]
    for t in 0..2usize {
        let l = l0 + t;
        let q = ((qs >> (8 * t as u32)) & 0xFF) as usize;
        let idx = q | ((qh << (8 - 2 * l) as u32) & 0x300) as usize;
        let lo = u32::reinterpret(tab[2 * idx]);
        let hi = u32::reinterpret(tab[2 * idx + 1]);
        let s = (signs >> (8 * t as u32)) & 0xFF;
        #[unroll]
        for j in 0..4usize {
            let g = f32::cast_from((lo >> (8 * j as u32)) & 0xFF);
            let mut sg = 1.0f32;
            if (s >> j as u32) & 1 != 0 {
                sg = -1.0f32;
            }
            v[8 * t + j] = db * g * sg;
        }
        #[unroll]
        for j in 0..4usize {
            let g = f32::cast_from((hi >> (8 * j as u32)) & 0xFF);
            let mut sg = 1.0f32;
            if (s >> (j as u32 + 4)) & 1 != 0 {
                sg = -1.0f32;
            }
            v[8 * t + 4 + j] = db * g * sg;
        }
    }
}

/// Values `32u ..` of the row: four grid entries, a scale per two.
#[cube]
fn dot_step(w: &Tensor<i32>, grid: &Grid<'_>, row: usize, u: usize, y: &Array<F4>) -> f32 {
    let b = row + (u / 8) * 82;
    let part = u % 8;
    let codes = word_at(w, b + 2 + 4 * part);
    let signs = word_at(w, b + 34 + 4 * part);
    let top = byte_at(w, b + 66 + part);
    let scales = byte_at(w, b + 74 + part);
    let low = dot_pair(grid, (codes & 0xFF) | ((top << 8) & 0x300), signs, y[0], y[1])
        + dot_pair(grid, ((codes >> 8) & 0xFF) | ((top << 6) & 0x300), signs >> 8, y[2], y[3]);
    let high = dot_pair(grid, ((codes >> 16) & 0xFF) | ((top << 4) & 0x300), signs >> 16, y[4], y[5])
        + dot_pair(grid, (codes >> 24) | ((top << 2) & 0x300), signs >> 24, y[6], y[7]);
    let d = half_at(w, b) * 0.25f32;
    d * scale_halves(scales, low, high)
}

crate::sk::fmt::grid_format! {
    /// IQ2_S: `f16 d; u8 grid[32]; u8 signs[32]; u8 grid_high[8]; u4 scale[16]`.
    IQ2_S { name: "iq2_s", bytes: 82, entry_words: 2 }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one. IQ2_S: ggml's `iq2s_grid` (1024 u64 entries) as word pairs, low word first.
pub(crate) fn tab() -> Vec<i32> {
    crate::ggml_tables::IQ2S_GRID
        .iter()
        .flat_map(|&v| [v as u32 as i32, (v >> 32) as u32 as i32])
        .collect()
}
