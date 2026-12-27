// SPDX-License-Identifier: Apache-2.0

//! Task M4-D16 (H), template T-D: the decoder of `q4_0` ← `q:kq.rs:1428–1434` (host `more.rs:425–432`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q4_0`.
//!

use cubecl::prelude::*;
use konyok_backend::cubecl;

use crate::cube::kernels::{f16_bits_to_f32, word_at_even};

/// `q4_0`: 32 values per 18-byte block = f16 `d` | q i4[32] (`g8_q40`, host `dq_q4_0`). Both
/// 16-value units of a block read the same 16 quantisation bytes: the unit at `kb = 0` decodes the
/// low nibbles (`y[j] = (q[j] & 0xF − 8)·d`), the one at `kb = 16` the high ones
/// (`y[j + 16] = ((q[j] >> 4) − 8)·d`), so [`ld`] reads the scale word and the four quantisation
/// words of the block and [`dc`] picks the nibble half by `kb`.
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
    let sw = u32::reinterpret(w[b / 4]);
    raw[o] = (sw >> ((b % 4) * 8) as u32) & 0xFFFF;
    #[unroll]
    for q in 0..4usize {
        raw[o + 1 + q] = word_at_even(w, b + 2 + 4 * q);
    }
}

/// The 16 values of the unit at `kb` (`dq_q4_0`): `d` from [`ld`]'s raw word 0, then `(nib − 8)·d`
/// per byte, the nibble half (unit `kb = 0`: low, `kb = 16`: high) selected by `kb`.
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
    let hi = ((kb % 32) / 16) as u32;
    #[unroll]
    for q in 0..4usize {
        let word = raw[o + 1 + q];
        #[unroll]
        for e in 0..4u32 {
            let byte = (word >> (8 * e)) & 0xFF;
            let nib = (byte >> (4 * hi)) & 0xF;
            v[4 * q + e as usize] = f32::cast_from(nib as i32 - 8) * d;
        }
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one. `q4_0` has no grid: every value is `(q − 8)·d`.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
