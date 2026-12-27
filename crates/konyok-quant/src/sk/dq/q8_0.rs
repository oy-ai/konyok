// SPDX-License-Identifier: Apache-2.0

//! Task M4-D02 (H), template T-D: the decoder of `q8_0` ← the Q8_0 arm of `q:moe_cube.rs::{ld16, dc16}` (host `formats.rs:118–153`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q8_0`.
//!

use crate::sk::fmt::Fmt;
use crate::sk::step::{half_at, signed_bytes};
use cubecl::prelude::*;
use konyok_backend::cubecl;

/// Byte `i` (0..4) of `word`.
#[cube]
fn byte_of(word: u32, i: u32) -> u32 {
    (word >> (8 * i)) & 0xFF
}

/// Sign-extended byte.
#[cube]
fn sext8(b: u32) -> i32 {
    let v = b as i32;
    let mut out = v;
    if v > 127 {
        out = v - 256;
    }
    out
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
    let dw = u32::reinterpret(w[b / 4]);
    raw[o] = (dw >> ((b % 4) * 8) as u32) & 0xFFFF;
    let qo = b + 2 + (kb % 32);
    #[unroll]
    for q in 0..4usize {
        raw[o + 1 + q] = crate::cube::kernels::word_at_even(w, qo + 4 * q);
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
    let d = crate::cube::kernels::f16_bits_to_f32(raw[o]);
    #[unroll]
    for q in 0..4usize {
        let word = raw[o + 1 + q];
        #[unroll]
        for e in 0..4u32 {
            v[4 * q + e as usize] = f32::cast_from(sext8(byte_of(word, e))) * d;
        }
    }
}

crate::sk::fmt::format_type! {
    /// Q8_0: `f16 d; i8 q[32]`.
    Q8_0 {
        name: "q8_0",
        values: 32,
        bytes: 34,
        load: ld(0u32),
        decode: dc(0u32),
    }
}

/// Q8_0 by its integer codes, for an op that sums `code * x` first and scales a unit once
/// ([`Fmt::unit_codes`]). The values are those of [`Q8_0`], whose loads the older kernels keep.
#[derive(Debug, Clone, Copy)]
pub struct ByteCodes;

#[cube]
impl Fmt for ByteCodes {
    const NAME: &'static str = "q8_0";
    const QK: usize = 32;
    const BB: usize = 34;
    const INT_DOT: bool = true;
    const SHIFTED: bool = false;

    /// Five aligned words hold the codes at any even byte; the first of them starts at the last
    /// aligned byte before the codes, so none lies past the block's last word.
    fn load(
        w: &Tensor<i32>,
        _tab: &Tensor<i32>,
        b: usize,
        kb: usize,
        raw: &mut Array<u32>,
        o: usize,
    ) {
        raw[o] = u32::reinterpret(half_at(w, b));
        let before = b + kb;
        let first = before / 4;
        let late = ((before % 4) * 8) as u32;
        let mut low = u32::reinterpret(w[first]);
        #[unroll]
        for i in 0..4usize {
            let high = u32::reinterpret(w[first + i + 1]);
            raw[o + 1 + i] = ((low >> 16) >> late) | (high << (16 - late));
            low = high;
        }
    }

    fn decode(raw: &Array<u32>, tab: &Tensor<i32>, o: usize, kb: usize, v: &mut Array<f32>) {
        Self::unit_codes(raw, tab, o, kb, v);
        let (scale, _shift) = Self::unit_scale(raw, o, kb);
        #[unroll]
        for i in 0..16usize {
            v[i] *= scale;
        }
    }

    fn unit_scale(raw: &Array<u32>, o: usize, _kb: usize) -> (f32, f32) {
        (f32::reinterpret(raw[o]), 0.0f32)
    }

    fn unit_codes(raw: &Array<u32>, _tab: &Tensor<i32>, o: usize, _kb: usize, c: &mut Array<f32>) {
        #[unroll]
        for q in 0..4usize {
            let four = signed_bytes(raw[o + 1 + q]);
            #[unroll]
            for e in 0..4usize {
                c[4 * q + e] = four.extract(e);
            }
        }
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
