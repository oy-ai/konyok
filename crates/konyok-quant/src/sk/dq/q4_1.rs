// SPDX-License-Identifier: Apache-2.0

//! Task M4-D17 (H), template T-D: the decoder of `q4_1` ← `q:kq.rs:1435–1441` (host `more.rs:433–440`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q4_1`.
//!

use cubecl::prelude::*;
use konyok_backend::cubecl;

use crate::cube::kernels::f16_bits_to_f32;

/// The device twin of `g8_q41` (`q:kq.rs:1435–1441`) and of the host `dq_q4_1`
/// (`more.rs:433–440`): a q4_1 block is 20 bytes — f16 `d` at 0, f16 `m` at 2, 16 quantised
/// bytes at 4..20; value `j` of the block is the low nibble of byte `4 + j` (`j < 16`) or the
/// high nibble of byte `4 + j − 16` (`j ≥ 16`), and dequantises to `nibble · d + m` (the host
/// multiplies then adds; cube-cpu emits the pair uncontracted, so the bits match).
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
    let wb = b / 4;
    raw[o] = u32::reinterpret(w[wb]);
    #[unroll]
    for q in 0..4usize {
        raw[o + 1 + q] = u32::reinterpret(w[wb + 1 + q]);
    }
    #[unroll]
    for i in 5..crate::sk::RAW {
        raw[o + i] = 0u32;
    }
}

/// `v[i] = nibble · d + m` of the unit at `kb` (its 16 values are the low nibbles of the block's
/// quantised bytes for `kb = 0`, the high ones for `kb = 16`); `d`, `m` are the f16 halves of
/// the first raw word [`ld`] read.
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
    let hm = raw[o];
    let d = f16_bits_to_f32(hm & 0xFFFF);
    let m = f16_bits_to_f32(hm >> 16);
    let hi = kb >= 16;
    #[unroll]
    for i in 0..16usize {
        let word = raw[o + 1 + i / 4];
        let byte = (word >> ((i % 4) * 8) as u32) & 0xFF;
        let mut q = byte & 0xF;
        if hi {
            q = (byte >> 4) & 0xF;
        }
        v[i] = f32::cast_from(q) * d + m;
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
