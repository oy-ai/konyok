// SPDX-License-Identifier: Apache-2.0

//! Task M4-D21 (H), template T-D: the decoder of `f16` (file `dense_f16.rs`: `f32` is a type name) ← `q:plain.rs:265–281` (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- f16`.
//!

use cubecl::prelude::*;
use konyok_backend::cubecl;

/// One 16-value unit = 32 bytes = 8 words at byte `b + 2·kb` (word-aligned: a block is 32 bytes,
/// `kb` a multiple of 16); the rest of `raw[o .. o + RAW]` stays zero. [`dc`] extracts the halves.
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
    let base = (b + 2 * kb) / 4;
    #[unroll]
    for i in 0..8 {
        raw[o + i] = u32::reinterpret(w[base + i]);
    }
    #[unroll]
    for i in 8..crate::sk::RAW {
        raw[o + i] = 0u32;
    }
}

/// The unit's 16 f32 values: the cited `plain_at` f16 branch — `word = raw[o + i / 2]`,
/// `h = (word >> ((i % 2) * 16) as u32) & 0xFFFF`, `v[i] = f16_bits_to_f32(h)` (exact for every
/// f16 pattern, the reference of `formats::dec_f16`).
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
    #[unroll]
    for i in 0..16usize {
        let word = raw[o + i / 2];
        let h = (word >> ((i % 2) * 16) as u32) & 0xFFFF;
        v[i] = crate::cube::kernels::f16_bits_to_f32(h);
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
