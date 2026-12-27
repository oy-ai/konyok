// SPDX-License-Identifier: Apache-2.0

//! Task M4-D14 (H), template T-D: the decoder of `iq4_nl` ← `q:kq.rs:1418–1422` (host `more.rs:402–409`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- iq4_nl`.
//!
//!
//! The block is 18 bytes — the f16 scale `d` (bytes 0..2) + 16 nibble bytes (bytes 2..18, host
//! `dq_iq4nl`: `y[j] = d · kvalues_iq4nl[b[2 + j] & 0xF]`, `y[j + 16] = d · kvalues_iq4nl[b[2 + j] >> 4]`).
//! Both 16-value units read the same bytes, so [`ld`] stages the 5 words covering `b .. b + 20`
//! (the `ld_run` idiom of `cube/kq_gemv_iq.rs`: n + 1 aligned loads, funnel-shifted pairwise; the
//! two bytes past the block are the next block's / the upload's guard) and [`dc`] picks the nibble
//! half by `kb` (the `g8_iq4nl` + `kq_nib8` twin reads `tab` through `kvalues_iq4nl`).

use cubecl::prelude::*;
use half::f16;
use konyok_backend::cubecl;

use crate::ggml_tables::KVALUES_IQ4NL;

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
    let wi = b / 4;
    let sh = ((b % 4) * 8) as u32;
    let mut prev = u32::reinterpret(w[wi]);
    #[unroll]
    for i in 0..5usize {
        let nx = u32::reinterpret(w[wi + i + 1]);
        raw[o + i] = (prev >> sh) | ((nx << 1) << (31 - sh));
        prev = nx;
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
    let d = f32::cast_from(Vector::<f16, Const<2>>::reinterpret(raw[o] & 0xFFFF).extract(0usize));
    let sh = ((kb / 16) * 4) as u32;
    #[unroll]
    for i in 0..16usize {
        let q = (raw[o + (2 + i) / 4] >> ((((2 + i) % 4) * 8) as u32)) & 0xFF;
        v[i] = d * f32::cast_from(tab[((q >> sh) & 0xF) as usize]);
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one: ggml's `kvalues_iq4nl` (16 signed values).
pub(crate) fn tab() -> Vec<i32> {
    KVALUES_IQ4NL.iter().map(|&v| v as i32).collect()
}
