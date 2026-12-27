// SPDX-License-Identifier: Apache-2.0

//! Task M4-D15 (H), template T-D: the decoder of `mxfp4` ← `q:kq.rs:1423–1427` (host `more.rs:463–508`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- mxfp4`.
//!

use crate::cube::kernels::F4;
use crate::sk::fmt::Grid;
use crate::sk::step::{byte_at, word_at};
use cubecl::prelude::*;
use half::f16;
use konyok_backend::cubecl;

/// ggml `kvalues_fp4`: the E2M1 nibble `n` -> `e = (n >> 1) & 3`, `m = n & 1` -> `m` when
/// `e == 0`, `(2 + m) << (e - 1)` else, negated for `n >= 8` - the i8 table values (the E2M1
/// values doubled), as `crate::ggml_tables::KVALUES_FP4`. MXFP4 has no grid (`tab` is `[0]`);
/// the table folds into the decoder, as dsk's GEMV ("E2M1 nibbles to f16 by bit placement, no
/// table").
#[cube]
fn fp4_val(n: u32) -> i32 {
    let e = (n >> 1) & 3;
    let m = n & 1;
    let v = if e == 0 {
        m as i32
    } else {
        ((2 + m) << (e - 1)) as i32
    };
    if n >= 8 { -v } else { v }
}

/// `ggml_e8m0_to_fp32_half` (`more.rs`): the block's E8M0 scale byte as f32.
#[cube]
fn e8m0_half(x: u32) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        (x - 1) << 23
    };
    f32::reinterpret(bits)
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
    let wi = b / 4;
    let sh = ((b % 4) * 8) as u32;
    let mut prev = u32::reinterpret(w[wi]);
    #[unroll]
    for k in 0..5usize {
        let nx = u32::reinterpret(w[wi + k + 1]);
        raw[o + k] = (prev >> sh) | ((nx << 1) << (31 - sh));
        prev = nx;
    }
    #[unroll]
    for k in 5..crate::sk::RAW {
        raw[o + k] = 0u32;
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
    let d = e8m0_half(raw[o] & 0xFF);
    let sh = ((kb / 16) * 4) as u32;
    #[unroll]
    for j in 0..16usize {
        let byte = (raw[o + (1 + j) / 4] >> (((1 + j) % 4) * 8) as u32) & 0xFF;
        v[j] = f32::cast_from(fp4_val((byte >> sh) & 0xF)) * d;
    }
}

/// Four E2M1 nibbles (bits 0-3 of each byte of `nibbles`) dotted with `y`: each nibble to f16 by bit
/// placement (value times 2^-14; code 1 is the 0.5 subnormal).
#[cube]
fn dot_nibbles(nibbles: u32, y: F4) -> f32 {
    let even = ((nibbles & 0x0007_0007u32) << 9) | ((nibbles & 0x0008_0008u32) << 12);
    let odd = ((nibbles & 0x0700_0700u32) << 1) | ((nibbles & 0x0800_0800u32) << 4);
    let even = Vector::<f16, Const<2>>::reinterpret(even);
    let odd = Vector::<f16, Const<2>>::reinterpret(odd);
    f32::cast_from(even.extract(0usize)) * y.extract(0usize)
        + f32::cast_from(odd.extract(0usize)) * y.extract(1usize)
        + f32::cast_from(even.extract(1usize)) * y.extract(2usize)
        + f32::cast_from(odd.extract(1usize)) * y.extract(3usize)
}

/// Block `u` of the row: byte `j`'s low nibble is value `j`, its high one `j + 16`; the block scale
/// `2^(e - 113)` after the dot.
#[cube]
#[allow(unused_variables)]
fn dot_step(w: &Tensor<i32>, grid: &Grid<'_>, row: usize, u: usize, y: &Array<F4>) -> f32 {
    let b = row + u * 17;
    let exponent = byte_at(w, b);
    let mut sum = 0.0f32;
    #[unroll]
    for i in 0..4usize {
        let codes = word_at(w, b + 1 + 4 * i);
        sum += dot_nibbles(codes & 0x0F0F_0F0Fu32, y[i]);
        sum += dot_nibbles((codes >> 4) & 0x0F0F_0F0Fu32, y[4 + i]);
    }
    f32::reinterpret((exponent + 14) << 23) * sum
}

crate::sk::fmt::format_type! {
    /// MXFP4: `e8m0 d; e2m1 low, high[16]`.
    MXFP4 {
        name: "mxfp4",
        values: 32,
        bytes: 17,
        load: ld(0u32),
        decode: dc(0u32),
        step: 32,
        dot: dot_step(),
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
