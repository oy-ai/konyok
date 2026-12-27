// SPDX-License-Identifier: Apache-2.0

//! Task M4-D19 (H), template T-D: the decoder of `q5_1` ← `q:kq.rs:1450–1470` (host `more.rs:452–462`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q5_1`.
//!

use crate::cube::kernels::f16_bits_to_f32;
use cubecl::prelude::*;
use konyok_backend::cubecl;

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
    #[unroll]
    for i in 0..6usize {
        raw[o + i] = u32::reinterpret(w[b / 4 + i]);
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
    let d = f16_bits_to_f32(raw[o] & 0xFFFF);
    let m = f16_bits_to_f32(raw[o] >> 16);
    let qh = raw[o + 1];
    let sh = (kb / 4) as u32;
    #[unroll]
    for j in 0..16usize {
        let q = (raw[o + 2 + j / 4] >> ((j % 4) * 8) as u32) & 0xFF;
        let xh = ((qh >> ((j + kb) as u32)) & 1) << 4;
        v[j] = f32::cast_from(((q >> sh) & 0xF) | xh) * d + m;
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
