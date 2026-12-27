// SPDX-License-Identifier: Apache-2.0

//! Task M4-D22 (H), template T-D: the decoder of `bf16` (file `dense_bf16.rs`: `f32` is a type name) ← `q:plain.rs:265–281` (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- bf16`.
//!

use cubecl::prelude::*;
use konyok_backend::cubecl;

/// The 8 words (16 bf16 values, 2 per word) of the unit at value `kb` of the block at byte `b`.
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
    let w0 = b / 4 + kb / 8;
    #[unroll]
    for i in 0..8usize {
        raw[o + i] = u32::reinterpret(w[w0 + i]);
    }
}

/// The 16 f32 values of the unit's 8 words, exactly as `plain_at` widens a bf16 (`q:plain.rs:265–281`).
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
        v[i] = f32::reinterpret(h << 16);
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
