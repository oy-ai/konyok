// SPDX-License-Identifier: Apache-2.0

//! Task M4-D06 (H), template T-D: the decoder of `q2_k` ← `q:kq.rs:1326–1333` (host `konyok-format-kquant/src/more.rs:252–274`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q2_k`.
//!

use crate::cube::kernels::f16_bits_to_f32;
use cubecl::prelude::*;
use konyok_backend::cubecl;

/// The q2_K block (84 bytes, 4-aligned): `scales[16] | qs[64] | d f16 | dmin f16`. The 16 values
/// of the unit `u = kb / 16` are `(qs[32·(u/8) + 16·(u%2) + l] >> 2·((u/2)%4)) & 3`, scaled by
/// `d·(scales[u] & 0xF)` and shifted by `dmin·(scales[u] >> 4)` — the twin of `g8_q2k`
/// (`q:kq.rs:1326–1333`) over one 16-value unit. [`ld`] reads the unit's 16 qs bytes (word
/// aligned), the word holding its scale byte and the word holding d/dmin.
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
    let u = kb / 16;
    let qo = (b + 16 + 32 * (u / 8) + 16 * (u % 2)) / 4;
    #[unroll]
    for q in 0..4usize {
        raw[o + q] = u32::reinterpret(w[qo + q]);
    }
    raw[o + 4] = u32::reinterpret(w[(b + u) / 4]);
    raw[o + 5] = u32::reinterpret(w[(b + 80) / 4]);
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
    let u = kb / 16;
    let sc = (raw[o + 4] >> (((u % 4) * 8) as u32)) & 0xFF;
    let d = f16_bits_to_f32(raw[o + 5] & 0xFFFF);
    let min = f16_bits_to_f32(raw[o + 5] >> 16);
    let dl = d * f32::cast_from(sc & 0xF);
    let ml = min * f32::cast_from(sc >> 4);
    let sh = (2 * ((u / 2) % 4)) as u32;
    #[unroll]
    for q in 0..4usize {
        let word = raw[o + q];
        #[unroll]
        for e in 0..4u32 {
            v[4 * q + e as usize] = dl * f32::cast_from((word >> (8 * e + sh)) & 3) - ml;
        }
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
