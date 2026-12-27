// SPDX-License-Identifier: Apache-2.0

//! Task M4-D20 (H), template T-D: the decoder of `f32` (file `dense_f32.rs`: `f32` is a type name) ← `q:plain.rs:265–281` (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- f32`.
//!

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
    let base = b / 4 + kb;
    #[unroll]
    for i in 0..crate::sk::RAW {
        raw[o + i] = u32::reinterpret(w[base + i]);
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
    #[unroll]
    for i in 0..16usize {
        v[i] = f32::reinterpret(raw[o + i]);
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one. `f32` is dense: no grid.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
