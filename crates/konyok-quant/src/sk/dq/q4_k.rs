// SPDX-License-Identifier: Apache-2.0

//! Task M4-D03 (H), template T-D: the decoder of `q4_k` ← the Q4_K arm of `q:moe_cube.rs::{ld16, dc16}` (host `konyok-format-kquant/src/lib.rs`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q4_k`.
//!

use cubecl::prelude::*;
use konyok_backend::cubecl;

use crate::cube::kernels::f16_bits_to_f32;

/// Byte `i` (0..4) of `word`.
#[cube]
fn byte_of(word: u32, i: u32) -> u32 {
    (word >> (8 * i)) & 0xFF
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
    raw[o] = u32::reinterpret(w[b / 4]);
    raw[o + 1] = u32::reinterpret(w[b / 4 + 1]);
    raw[o + 2] = u32::reinterpret(w[b / 4 + 2]);
    raw[o + 3] = u32::reinterpret(w[b / 4 + 3]);
    let qo = (b + 16 + 32 * (kb / 64) + (kb % 32)) / 4;
    #[unroll]
    for q in 0..4usize {
        raw[o + 4 + q] = u32::reinterpret(w[qo + q]);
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
        #[unroll]
        for e in 0..4u32 {
            v[4 * q + e as usize] = d1 * f32::cast_from((word >> (8 * e + sh)) & 0xF) - m1;
        }
    }
}

crate::sk::fmt::format_type! {
    /// Q4_K: `f16 d, dmin; u8 scales[12]; u8 qs[128]`.
    Q4_K {
        name: "q4_k",
        values: 256,
        bytes: 144,
        load: ld(0u32),
        decode: dc(0u32),
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
