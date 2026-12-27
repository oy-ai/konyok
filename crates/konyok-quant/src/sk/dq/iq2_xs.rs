// SPDX-License-Identifier: Apache-2.0

//! Task M4-D09 (H), template T-D: the decoder of `iq2_xs` ← `q:kq.rs:1357–1366` (host `more.rs:326–344`; grid from `tab`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- iq2_xs`.
//!

use crate::cube::kernels::F4;
use crate::sk::fmt::Grid;
use crate::sk::step::{byte_at, dot_pair, half_at, part_codes, scale_halves, with_parity};
use cubecl::prelude::*;
use half::f16;
use konyok_backend::cubecl;

/// The little-endian 32 bits at byte `off` (any alignment): two aligned words, funnel-shifted (the
/// second word is read always: the upload pads two guard words). `q:kq_gemv_iq.rs` `ld32`.
#[cube]
fn ld32(w: &Tensor<i32>, off: usize) -> u32 {
    let wi = off / 4;
    let sh = ((off % 4) * 8) as u32;
    let a = u32::reinterpret(w[wi]);
    let b = u32::reinterpret(w[wi + 1]);
    (a >> sh) | ((b << 1) << (31 - sh))
}

/// The byte at `off`. `q:kq_gemv_iq.rs` `ld8`.
#[cube]
fn ld8(w: &Tensor<i32>, off: usize) -> u32 {
    (u32::reinterpret(w[off / 4]) >> (((off % 4) * 8) as u32)) & 0xFF
}

/// `ksigns_iq2xs[s7]`: the 7 stored sign bits and their parity as the 8th — the table's bit 7 is
/// the parity of bits 0..6, so `par8` reproduces it and `sign(signs, j)` becomes bit `j` of it
/// (`KMASK_IQ2XS[j]` = 1 << j). `q:kq_gemv_iq.rs` `par8`.
#[cube]
fn par8(s7: u32) -> u32 {
    s7 | ((s7.count_ones() & 1u32) << 7)
}

/// The unit's global reads (`g8_iq2xs` over its two 8-value codes): the f16 `d` bits at byte `b`
/// (`kq_h(b)`), the two u16 codes at `b + 2 + 8·ib + (kb % 32) / 4` (its
/// `kq_u16(b + 2 + 2·(4·ib + g))`, g = the unit's first l) and the unit's scale byte at
/// `b + 66 + ib` (one 4+4-bit scale per 16 values: both codes share it, `g < 2 ? sc & 0xF : sc >> 4`).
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
    raw[o] = (u32::reinterpret(w[b / 4]) >> (((b % 4) * 8) as u32)) & 0xFFFF;
    raw[o + 1] = ld32(w, b + 2 + 8 * ib + (kb % 32) / 4);
    raw[o + 2] = ld8(w, b + 66 + ib);
}

/// The 16 values of the unit (`g8_iq2xs`'s loop, twice, in the host's `dq_iq2xs` order):
/// `v[8·c + j]` = `db · g8(grid, j) · sign(signs, j)` for the code `q = (qs >> 16·c) & 0xFFFF` of
/// chunk `c` — grid entry `q & 511` from `tab` (two words per u64 entry, low first), signs
/// `par8(q >> 9)` — times the unit's scale `db = (d · (0.5 + nib)) · 0.25` (`nib` the low or high
/// half of the scale byte: the unit's two chunks share one `db[l / 2]`).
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
    let d = f32::cast_from(Vector::<f16, Const<2>>::reinterpret(raw[o]).extract(0usize));
    let qs = raw[o + 1];
    let mut nib = raw[o + 2] & 0xF;
    if (kb % 32) >= 16 {
        nib = raw[o + 2] >> 4;
    }
    let db = (d * (0.5f32 + f32::cast_from(nib))) * 0.25f32;
    #[unroll]
    for c in 0..2usize {
        let q = (qs >> ((16 * c) as u32)) & 0xFFFF;
        let idx = (q & 511) as usize;
        let lo = u32::reinterpret(tab[2 * idx]);
        let hi = u32::reinterpret(tab[2 * idx + 1]);
        let s8 = par8(q >> 9);
        #[unroll]
        for j in 0..8usize {
            let mut gw = lo;
            if j >= 4 {
                gw = hi;
            }
            let gv = f32::cast_from((gw >> ((8 * (j & 3)) as u32)) & 0xFF);
            let mut sgn = 1.0f32;
            if (s8 >> (j as u32)) & 1 != 0 {
                sgn = -1.0f32;
            }
            v[8 * c + j] = db * gv * sgn;
        }
    }
}

/// Values `32u ..` of the row: four grid entries, a scale per two.
#[cube]
fn dot_step(w: &Tensor<i32>, grid: &Grid<'_>, row: usize, u: usize, y: &Array<F4>) -> f32 {
    let b = row + (u / 8) * 74;
    let part = u % 8;
    let (left, right) = part_codes(w, b, part);
    let scales = byte_at(w, b + 66 + part);
    let first = left & 0xFFFF;
    let second = left >> 16;
    let third = right & 0xFFFF;
    let last = right >> 16;
    let low = dot_pair(grid, first & 511, with_parity(first >> 9), y[0], y[1])
        + dot_pair(grid, second & 511, with_parity(second >> 9), y[2], y[3]);
    let high = dot_pair(grid, third & 511, with_parity(third >> 9), y[4], y[5])
        + dot_pair(grid, last & 511, with_parity(last >> 9), y[6], y[7]);
    let d = half_at(w, b) * 0.25f32;
    d * scale_halves(scales, low, high)
}

crate::sk::fmt::grid_format! {
    /// IQ2_XS: `f16 d; (u9 grid; u7 signs)[32]; u4 scale[16]`.
    IQ2_XS { name: "iq2_xs", bytes: 74, entry_words: 2 }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one. IQ2_XS: `iq2xs_grid`'s 512 u64 entries as 1024 little-endian words, low
/// word first (`q:kq_gemv_iq.rs` `table_words` / `tab_len`).
pub(crate) fn tab() -> Vec<i32> {
    crate::ggml_tables::IQ2XS_GRID
        .iter()
        .flat_map(|&g| [g as u32 as i32, (g >> 32) as u32 as i32])
        .collect()
}
