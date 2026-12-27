// SPDX-License-Identifier: Apache-2.0

//! Task M4-D05 (H), template T-D: the decoder of `q6_k` ← the Q6_K arm of `q:moe_cube.rs::{ld16, dc16}` (host `konyok-format-kquant/src/lib.rs`) (cites at `4c1df10`; lines
//! drifted, find them by symbol). [`ld`] = the global reads of one 16-value unit (the unit at
//! value `kb` of the block at byte `b`) into `raw[o .. o + RAW]`; [`dc`] = its 16 f32 values into `v`,
//! with ggml's dequantisation expressions. Accept `cargo test --features konyok-backend/cube-cpu -p
//! konyok-quant --test dq16 -- q6_k`.
//!

use crate::cube::kernels::{f16_bits_to_f32, word_at_even};
use cubecl::prelude::*;
use konyok_backend::cubecl;

/// Byte `i` (0..4) of `word` (`moe_cube.rs`' private helper, copied).
#[cube]
fn byte_of(word: u32, i: u32) -> u32 {
    (word >> (8 * i)) & 0xFF
}

/// Sign-extended byte (`moe_cube.rs`' private helper, copied).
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
    let n = kb / 128;
    let qt = (kb % 128) / 32;
    let l = kb % 32;
    let qlo = b + 64 * n + l + (qt % 2) * 32;
    let qho = b + 128 + 32 * n + l;
    #[unroll]
    for q in 0..4usize {
        raw[o + q] = word_at_even(w, qlo + 4 * q);
        raw[o + 4 + q] = word_at_even(w, qho + 4 * q);
    }
    let so = b + 192 + 8 * n + l / 16 + 2 * qt;
    raw[o + 8] = byte_of(u32::reinterpret(w[so / 4]), (so % 4) as u32);
    let dw = u32::reinterpret(w[(b + 208) / 4]);
    raw[o + 9] = (dw >> (((b + 208) % 4) * 8) as u32) & 0xFFFF;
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
    let qt = (kb % 128) / 32;
    let shl = ((qt / 2) * 4) as u32;
    let shh = (2 * qt) as u32;
    let ds = f16_bits_to_f32(raw[o + 9]) * f32::cast_from(sext8(raw[o + 8]));
    #[unroll]
    for q in 0..4usize {
        let lw = raw[o + q];
        let hw = raw[o + 4 + q];
        #[unroll]
        for e in 0..4u32 {
            let lo = (lw >> (8 * e + shl)) & 0xF;
            let hi = ((hw >> (8 * e + shh)) & 3) << 4;
            v[4 * q + e as usize] = ds * f32::cast_from((lo | hi) as i32 - 32);
        }
    }
}

/// The grid table `ld` / `dc` read through `tab` (host, uploaded once per format); `[0]` for a
/// format without one. Q6_K has none: 16 plain i8 scales per 256-value block.
pub(crate) fn tab() -> Vec<i32> {
    vec![0]
}
