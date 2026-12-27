// SPDX-License-Identifier: Apache-2.0

//! Task M4-D08 (H), template T-D: the decoder of `iq2_xxs` ← `q:kq.rs:1348–1356` (host `more.rs:310–325`; grid from `tab`, `q:kq_gemv_iq.rs:130–190, 242–267`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- iq2_xxs`.
//!

use crate::cube::kernels::F4;
use crate::sk::fmt::Grid;
use crate::sk::step::{dot_pair, half_at, with_parity, words_at};
use cubecl::prelude::*;
use half::f16;
use konyok_backend::cubecl;

/// The 66-byte ggml `block_iq2_xxs`: `d` f16 | `qs[32]` = eight 8-byte chunks of a 32-value
/// range: `a0` (four grid indices, one byte per 8-value group `l`) and `a1` (four 7-bit sign
/// indices + the scale bits `a1 >> 28`). The unit at `kb` is the two groups `l0 = (kb % 32) / 8`
/// and `l0 + 1` of chunk `kb / 32`; group `l`'s value `j` is
/// `d·(0.5 + (a1 >> 28))·0.25 · grid[j] · sign` with `grid = IQ2XXS_GRID[(a0 >> 8l) & 0xFF]` (a
/// u64 of eight bytes, in `tab` as two words, low first) and `sign` = bit `j` of
/// `ksigns_iq2xs[(a1 >> 7l) & 127]` = the 7 index bits plus their parity as the 8th bit (the
/// `par8` trick of `q:kq_gemv_iq.rs`; ggml's `KMASK_IQ2XS[j]` is `1 << j`, so no mask table).
///
/// raw: `[o]` = the f16 bits of `d`, `[o + 1]` = `a0`, `[o + 2]` = `a1`; the chunk's 8 bytes are
/// funnel-read from any word alignment (blocks start at multiples of 66 — the `ld_run` formula of
/// `q:kq_gemv_iq.rs`).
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
    let dw = u32::reinterpret(w[b / 4]);
    raw[o] = (dw >> (((b % 4) * 8) as u32)) & 0xFFFF;
    let off = b + 2 + 8 * (kb / 32);
    let wi = off / 4;
    let sh = ((off % 4) * 8) as u32;
    let p0 = u32::reinterpret(w[wi]);
    let p1 = u32::reinterpret(w[wi + 1]);
    let p2 = u32::reinterpret(w[wi + 2]);
    raw[o + 1] = (p0 >> sh) | ((p1 << 1) << (31 - sh));
    raw[o + 2] = (p1 >> sh) | ((p2 << 1) << (31 - sh));
}

/// The 16 values of the unit, with the host's expressions as written (unfused, left-associative:
/// bit-exact with `more.rs`'s `dq_iq2xxs`).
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
    let a0 = raw[o + 1];
    let a1 = raw[o + 2];
    let db = d * (0.5f32 + f32::cast_from(a1 >> 28)) * 0.25f32;
    let l0 = (kb % 32) / 8;
    #[unroll]
    for l in 0..2usize {
        let li = (l0 + l) as u32;
        let gi = ((a0 >> (8 * li)) & 0xFF) as usize;
        let s7 = (a1 >> (7 * li)) & 127;
        let signs = s7 | ((s7.count_ones() & 1u32) << 7);
        let lo = u32::reinterpret(tab[2 * gi]);
        let hi = u32::reinterpret(tab[2 * gi + 1]);
        #[unroll]
        for j in 0..4usize {
            let js = j as u32;
            v[8 * l + j] = db * f32::cast_from((lo >> (8 * js)) & 0xFF) * sgn(signs, js);
            v[8 * l + 4 + j] = db * f32::cast_from((hi >> (8 * js)) & 0xFF) * sgn(signs, js + 4);
        }
    }
}

/// The sign of value `j` of a group: bit `j` of the sign byte (−1 where set, +1 otherwise).
#[cube]
fn sgn(signs: u32, j: u32) -> f32 {
    if (signs >> j) & 1 != 0 {
        -1.0f32
    } else {
        1.0f32
    }
}

/// Values `32u ..` of the row: four grid entries, the scale once.
#[cube]
fn dot_step(w: &Tensor<i32>, grid: &Grid<'_>, row: usize, u: usize, y: &Array<F4>) -> f32 {
    let b = row + (u / 8) * 66;
    let mut codes = Array::<u32>::new(2usize);
    words_at(w, b + 2 + 8 * (u % 8), &mut codes, 2usize);
    let entries = codes[0];
    let signs = codes[1];
    let mut sum = dot_pair(grid, entries & 0xFF, with_parity(signs & 127), y[0], y[1]);
    sum += dot_pair(grid, (entries >> 8) & 0xFF, with_parity((signs >> 7) & 127), y[2], y[3]);
    sum += dot_pair(grid, (entries >> 16) & 0xFF, with_parity((signs >> 14) & 127), y[4], y[5]);
    sum += dot_pair(grid, entries >> 24, with_parity((signs >> 21) & 127), y[6], y[7]);
    half_at(w, b) * (0.5f32 + f32::cast_from(signs >> 28)) * 0.25f32 * sum
}

crate::sk::fmt::grid_format! {
    /// IQ2_XXS: `f16 d; (u8 grid[4]; u28 signs; u4 scale)[8]`.
    IQ2_XXS { name: "iq2_xxs", bytes: 66, entry_words: 2 }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one: the 256 u64 `IQ2XXS_GRID` entries as little-endian 32-bit word pairs (low
/// word first — `table_words` of `q:kq_gemv_iq.rs`), one grid entry per two words.
pub(crate) fn tab() -> Vec<i32> {
    crate::ggml_tables::IQ2XXS_GRID
        .iter()
        .flat_map(|&v| [(v & 0xFFFF_FFFF) as i32, ((v >> 32) as u32) as i32])
        .collect()
}
