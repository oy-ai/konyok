// SPDX-License-Identifier: Apache-2.0

//! Task M4-D01 (H), template T-D: the decoder of `affine2` ← `q:kernels.rs:250–260` (host `konyok-quant/src/formats.rs:159–170`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- affine2`.
//!

use crate::cube::kernels::{f16_bits_to_f32, word_at_even};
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
    let dw = u32::reinterpret(w[b / 4]);
    raw[o] = (dw >> ((b % 4) * 8) as u32) & 0xFFFF;
    raw[o + 1] = word_at_even(w, b + 2 + kb / 4);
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
    let d = f16_bits_to_f32(raw[o]);
    let cw = raw[o + 1];
    #[unroll]
    for i in 0..16usize {
        let q = ((cw >> ((2 * i) as u32)) & 3) as i32 - 1;
        v[i] = f32::cast_from(q) * d;
    }
}

crate::sk::fmt::format_type! {
    /// Affine 2-bit blocks of `GROUP` values: Q2_0 at 64, PQ2_0 at 128.
    AffineTwoBit<const GROUP> {
        name: if GROUP == 64 { "q2_0" } else { "pq2_0" },
        values: GROUP as usize,
        bytes: 2 + GROUP as usize / 4,
        load: ld(GROUP),
        decode: dc(GROUP),
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one — `affine2` has none (the 2-bit codes are the values; no i-quant grid).
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
