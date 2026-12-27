// SPDX-License-Identifier: Apache-2.0

//! Task M4-D18 (H), template T-D: the decoder of `q5_0` ← `q:kq.rs:1442–1449` (host `more.rs:441–451`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q5_0`.
//!

use cubecl::prelude::*;
use half::f16;
use konyok_backend::cubecl;

/// The unsigned byte at byte `off` of `w` (any alignment: the 22-byte blocks alternate word-aligned
/// and 2-mod-4).
#[cube]
fn byte_at(w: &Tensor<i32>, off: usize) -> u32 {
    let word = u32::reinterpret(w[off / 4]);
    (word >> (((off % 4) * 8) as u32)) & 0xFF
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
    #[unroll]
    for wi in 0..5usize {
        let mut word = 0u32;
        #[unroll]
        for k in 0..4usize {
            word |= byte_at(w, b + wi * 4 + k) << ((k * 8) as u32);
        }
        raw[o + wi] = word;
    }
    raw[o + 5] = byte_at(w, b + 20) | (byte_at(w, b + 21) << 8);
    #[unroll]
    for i in 6..crate::sk::RAW {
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
    let w0 = raw[o];
    let d = f32::cast_from(Vector::<f16, Const<2>>::reinterpret(w0 & 0xFFFF).extract(0usize));
    let qh = (w0 >> 16) | (raw[o + 1] << 16);
    let sh = (kb / 16) as u32 * 4;
    #[unroll]
    for j in 0..16usize {
        let word = raw[o + (6 + j) / 4];
        let byte = (word >> ((((6 + j) % 4) * 8) as u32)) & 0xFF;
        let code = ((byte >> sh) & 0xF) | (((qh >> ((kb + j) as u32)) & 1) << 4);
        v[j] = f32::cast_from(i32::cast_from(code) - 16) * d;
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one. `q5_0` has none: the f16 scale and the 5-bit codes are self-describing.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
