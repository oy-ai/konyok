// SPDX-License-Identifier: Apache-2.0

//! Task M4-D13 (H), template T-D: the decoder of `iq4_xs` ← `q:kq.rs:1411–1417` (host `more.rs:410–424`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- iq4_xs`.
//!

use crate::cube::kernels::f16_bits_to_f32;
use cubecl::prelude::*;
use konyok_backend::cubecl;

/// The words one unit reads: `d | sh` (word 0), `sl[4]` (word 1) and the sub-block's 16
/// quantisation bytes (words 2..6 — both 16-value units of a 32-value sub-block share them;
/// `dc` picks the nibble half by `kb`). 136-byte blocks are 4-aligned: whole-word reads.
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
    let qo = b / 4 + 2 + 4 * (kb / 32);
    raw[o] = u32::reinterpret(w[b / 4]);
    raw[o + 1] = u32::reinterpret(w[b / 4 + 1]);
    #[unroll]
    for q in 0..4usize {
        raw[o + 2 + q] = u32::reinterpret(w[qo + q]);
    }
}

/// `dq_iq4xs` (host) / `g8_iq4xs` (device): `dl = d · (ls − 32)` with the 6-bit sub-scale
/// `ls` (low nibble of `sl[ib/2]`, high 2 bits of `sh`); `v[j] = dl · kvalues_iq4nl[nib]` —
/// the unit's 16 nibbles are one half of the sub-block's 16 quantisation bytes
/// (`(kb / 16) % 2` picks low / high).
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
    let sh = (w0 >> 16) & 0xFFFF;
    let ib = kb / 32;
    let ls = ((raw[o + 1] >> ((8 * (ib / 2) + 4 * (ib % 2)) as u32)) & 0xF)
        | (((sh >> ((2 * ib) as u32)) & 3) << 4);
    let dl = d * f32::cast_from(ls as i32 - 32);
    let nib_sh = (4 * ((kb / 16) % 2)) as u32;
    #[unroll]
    for j in 0..16usize {
        let byte = (raw[o + 2 + j / 4] >> ((8 * (j % 4)) as u32)) & 0xFF;
        let g = f32::cast_from(tab[((byte >> nib_sh) & 0xF) as usize]);
        v[j] = dl * g;
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    crate::ggml_tables::KVALUES_IQ4NL
        .iter()
        .map(|&v| i32::from(v))
        .collect()
}
