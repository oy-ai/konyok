// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! ggml k-quant block formats (`QK_K = 256` super-blocks): Q4_K, Q5_K and Q6_K as [`QuantFormat`]
//! plugins, decoders bit-exact with ggml's `dequantize_row_q{4,5,6}_K` (`ggml/src/ggml-quants.c`,
//! layouts from `ggml-common.h`; checked against the Dory fork `brianchmielNV/llama.cpp@98a74c97`,
//! identical to upstream). Added for Dory1.0-4B's Q5_K_M GGUF (Q5_K + Q6_K + BF16), usable by any
//! GGUF that carries them.
//!
//! Codec: [`BlockCodec::KQuant`] — the reference kernel decodes them per call, konyok-quant's Metal MSL
//! kernels (`cube::kq`, `qmatmul_msl_kq`) run them on the GPU, and a model plugin that runs them in
//! `F32` elsewhere decodes them once at load (konyok-model-dory does). The ggml CPU dot
//! (`ggml_vec_dot_q5_K_q8_K`, activations in Q8_K) is **not** emulated: `GgmlCpu` /
//! `GgmlCuda` runs of these formats are `Unsupported` in the reference kernel (CpuDot has no k-quant
//! family yet; that is an konyok-quant change, not a format one).
//!
//! The float expressions are evaluated as written in C, unfused (`d1 * q - m1`; `(d * sc) * q`).
//!
//! Also the legacy ggml Q5_1 block (32 values, f16 `d` and `m`, 5-bit quants), which unsloth's
//! Gemma 4 UD files use for expert down projections (`dequantize_row_q5_1`).
//!
//! [`dense::KQuantDense`] (`qmatmul_kquant_dense`) is the `F32` / `TorchF32` fast path for these
//! formats: the weight is decoded once at load into konyok-quant's dense f32 layout and multiplied by
//! `qmatmul_dense` (threaded host GEMM; burn matmul under autodiff, so LoRA trains through it). The
//! file bytes stay a zero-copy view; the decoded copy costs 4 bytes per weight.

konyok_core::plugin_anchor!();

pub mod dense;
pub mod more;

use half::f16;
use konyok_core::{GgmlType, Plugin, Result, register};
use konyok_quant::formats::check_block;
use konyok_quant::{BlockCodec, KQuantKind, QuantFormat, QuantRegistry};

/// Values per super-block.
pub const QK_K: usize = 256;
/// `K_SCALE_SIZE`: packed 6-bit scales and mins of Q4_K / Q5_K.
const K_SCALE_SIZE: usize = 12;

fn f16_at(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

/// `get_scale_min_k4(j, q, &d, &m)`.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// `(d * scale, dmin * min)` of each sub-block of a Q4_K / Q5_K block.
fn sub_block_scales(b: &[u8]) -> impl Fn(usize) -> (f32, f32) {
    let (d, min) = (f16_at(b, 0), f16_at(b, 2));
    let scales = &b[4..4 + K_SCALE_SIZE];
    move |sub| {
        let (scale, offset) = scale_min_k4(sub, scales);
        (d * f32::from(scale), min * f32::from(offset))
    }
}

/// ggml Q4_K: `f16 d; f16 dmin; u8 scales[12]; u8 qs[128]`, 144 bytes (`dequantize_row_q4_K`).
#[derive(Debug)]
pub struct Q4K;

/// ggml Q5_K: `f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]`, 176 bytes
/// (`dequantize_row_q5_K`).
#[derive(Debug)]
pub struct Q5K;

/// ggml Q6_K: `u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d`, 210 bytes (`dequantize_row_q6_K`).
#[derive(Debug)]
pub struct Q6K;

/// ggml Q5_1 (Gemma 4 UD expert downs): the ggml-checked one in [`more`] (Metal `kq` codec).
pub use more::Q5_1;

/// GGUF type ids (`enum ggml_type`).
pub const Q5_1_GGML_TYPE: GgmlType = GgmlType(7);
pub const Q4_K_GGML_TYPE: GgmlType = GgmlType(12);
pub const Q5_K_GGML_TYPE: GgmlType = GgmlType(13);
pub const Q6_K_GGML_TYPE: GgmlType = GgmlType(14);

impl Plugin for Q4K {
    fn id(&self) -> &'static str {
        "q4_k"
    }
    fn description(&self) -> &'static str {
        "ggml Q4_K: 256 values, 8 x 32 with 6-bit scale/min, f16 d/dmin, 4-bit quants"
    }
}

impl Plugin for Q5K {
    fn id(&self) -> &'static str {
        "q5_k"
    }
    fn description(&self) -> &'static str {
        "ggml Q5_K: 256 values, 8 x 32 with 6-bit scale/min, f16 d/dmin, 5-bit quants"
    }
}

impl Plugin for Q6K {
    fn id(&self) -> &'static str {
        "q6_k"
    }
    fn description(&self) -> &'static str {
        "ggml Q6_K: 256 values, 16 x 16 with i8 scales, f16 d, 6-bit quants"
    }
}

impl QuantFormat for Q4K {
    fn ggml_type(&self) -> Option<GgmlType> {
        Some(Q4_K_GGML_TYPE)
    }
    fn block_elems(&self) -> usize {
        QK_K
    }
    fn block_bytes(&self) -> usize {
        4 + K_SCALE_SIZE + QK_K / 2
    }
    fn decode_block(&self, b: &[u8], out: &mut [f32]) -> Result<()> {
        check_block("q4_k", b, self.block_bytes(), out, QK_K)?;
        let scaled = sub_block_scales(b);
        let qs = &b[4 + K_SCALE_SIZE..];
        let mut y = 0usize;
        let mut is = 0usize;
        for j in (0..QK_K).step_by(64) {
            let q = &qs[j / 2..j / 2 + 32];
            let low = scaled(is);
            let high = scaled(is + 1);
            for &ql in q {
                out[y] = low.0 * f32::from(ql & 0xF) - low.1;
                y += 1;
            }
            for &ql in q {
                out[y] = high.0 * f32::from(ql >> 4) - high.1;
                y += 1;
            }
            is += 2;
        }
        Ok(())
    }
    fn codec(&self) -> BlockCodec {
        BlockCodec::KQuant(KQuantKind::Q4K)
    }
}

impl QuantFormat for Q5K {
    fn ggml_type(&self) -> Option<GgmlType> {
        Some(Q5_K_GGML_TYPE)
    }
    fn block_elems(&self) -> usize {
        QK_K
    }
    fn block_bytes(&self) -> usize {
        4 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2
    }
    fn decode_block(&self, b: &[u8], out: &mut [f32]) -> Result<()> {
        check_block("q5_k", b, self.block_bytes(), out, QK_K)?;
        let scaled = sub_block_scales(b);
        let qh = &b[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
        let qs = &b[4 + K_SCALE_SIZE + QK_K / 8..];
        let (mut u1, mut u2) = (1u8, 2u8);
        let mut y = 0usize;
        let mut is = 0usize;
        for j in (0..QK_K).step_by(64) {
            let ql = &qs[j / 2..j / 2 + 32];
            let low = scaled(is);
            let high = scaled(is + 1);
            for l in 0..32 {
                let q = (ql[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 };
                out[y] = low.0 * f32::from(q) - low.1;
                y += 1;
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                out[y] = high.0 * f32::from(q) - high.1;
                y += 1;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        Ok(())
    }
    fn codec(&self) -> BlockCodec {
        BlockCodec::KQuant(KQuantKind::Q5K)
    }
}

impl QuantFormat for Q6K {
    fn ggml_type(&self) -> Option<GgmlType> {
        Some(Q6_K_GGML_TYPE)
    }
    fn block_elems(&self) -> usize {
        QK_K
    }
    fn block_bytes(&self) -> usize {
        QK_K / 2 + QK_K / 4 + QK_K / 16 + 2
    }
    fn decode_block(&self, b: &[u8], out: &mut [f32]) -> Result<()> {
        check_block("q6_k", b, self.block_bytes(), out, QK_K)?;
        let ql_all = &b[..QK_K / 2];
        let qh_all = &b[QK_K / 2..QK_K / 2 + QK_K / 4];
        let sc_all = &b[QK_K / 2 + QK_K / 4..QK_K / 2 + QK_K / 4 + QK_K / 16];
        let d = f16_at(b, QK_K / 2 + QK_K / 4 + QK_K / 16);
        for n in 0..QK_K / 128 {
            let ql = &ql_all[n * 64..n * 64 + 64];
            let qh = &qh_all[n * 32..n * 32 + 32];
            let sc = &sc_all[n * 8..n * 8 + 8];
            let y = &mut out[n * 128..n * 128 + 128];
            let s = |k: usize| f32::from(sc[k] as i8);
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                y[l] = d * s(is) * f32::from(q1);
                y[l + 32] = d * s(is + 2) * f32::from(q2);
                y[l + 64] = d * s(is + 4) * f32::from(q3);
                y[l + 96] = d * s(is + 6) * f32::from(q4);
            }
        }
        Ok(())
    }
    fn codec(&self) -> BlockCodec {
        BlockCodec::KQuant(KQuantKind::Q6K)
    }
}

register!(QuantRegistry, Q4K);
register!(QuantRegistry, Q5K);
register!(QuantRegistry, Q6K);

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use konyok_quant::{decode_row, format_for_ggml};

    fn h(x: f32) -> [u8; 2] {
        f16::from_f32(x).to_le_bytes()
    }

    #[test]
    fn registered_under_their_ggml_types() {
        QuantRegistry::validate().unwrap();
        assert_eq!(format_for_ggml(GgmlType(12)).unwrap().id(), "q4_k");
        assert_eq!(format_for_ggml(GgmlType(13)).unwrap().id(), "q5_k");
        assert_eq!(format_for_ggml(GgmlType(14)).unwrap().id(), "q6_k");
        assert_eq!(Q4K.block_bytes(), 144);
        assert_eq!(Q5K.block_bytes(), 176);
        assert_eq!(Q6K.block_bytes(), 210);
        assert_eq!(format_for_ggml(GgmlType(7)).unwrap().id(), "q5_1");
        assert_eq!(Q5_1.block_bytes(), 24);
    }

    /// `dequantize_row_q5_1` restated per value: bit `v` of `qh` is the 5th bit of value `v`.
    #[test]
    fn q5_1_matches_an_independent_restatement() {
        let mut b = vec![0u8; 24];
        for (i, x) in b.iter_mut().enumerate() {
            *x = (i as u8).wrapping_mul(71).wrapping_add(29);
        }
        b[..2].copy_from_slice(&h(0.0625));
        b[2..4].copy_from_slice(&h(-0.5));
        let got = decode_row(&Q5_1, &b, 32).unwrap();
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        for (v, &g) in got.iter().enumerate() {
            let byte = b[8 + v % 16];
            let lo = if v < 16 { byte & 0xF } else { byte >> 4 };
            let hi = (qh >> v) & 1;
            let q = f32::from(lo) + 16.0 * hi as f32;
            assert_eq!(g.to_bits(), (q * 0.0625f32 - 0.5f32).to_bits(), "value {v}");
        }
    }

    /// Independent restatement of the C (index arithmetic written the other way round: value `v`
    /// of the block from the index of its own sub-block, 8 of 32 values) on a pseudo-random block.
    #[test]
    fn q5_k_matches_an_independent_restatement() {
        let mut b = vec![0u8; 176];
        for (i, x) in b.iter_mut().enumerate() {
            *x = (i as u8).wrapping_mul(97).wrapping_add(13);
        }
        b[..2].copy_from_slice(&h(0.03125));
        b[2..4].copy_from_slice(&h(0.0078125));
        let got = decode_row(&Q5K, &b, 256).unwrap();
        let sc = &b[4..16];
        let (qh, qs) = (&b[16..48], &b[48..176]);
        for (v, &g) in got.iter().enumerate() {
            let sub = v / 32;
            let l = v % 32;
            let (s, m) = scale_min_k4(sub, sc);
            let byte = qs[(sub / 2) * 32 + l];
            let lo = if sub % 2 == 0 { byte & 0xF } else { byte >> 4 };
            let hi = (qh[l] >> sub) & 1;
            let q = f32::from(lo + 16 * hi);
            let want = 0.03125f32 * f32::from(s) * q - 0.0078125f32 * f32::from(m);
            assert_eq!(g.to_bits(), want.to_bits(), "value {v}");
        }
    }

    /// Two halves of 128 values; the quarter of a half gives the `ql` offset, the nibble and the
    /// `qh` shift.
    #[test]
    fn q6_k_matches_an_independent_restatement() {
        let mut b = vec![0u8; 210];
        for (i, x) in b.iter_mut().enumerate() {
            *x = (i as u8).wrapping_mul(53).wrapping_add(7);
        }
        b[208..210].copy_from_slice(&h(-0.015625));
        let got = decode_row(&Q6K, &b, 256).unwrap();
        let (ql, qh, sc) = (&b[..128], &b[128..192], &b[192..208]);
        for (v, &g) in got.iter().enumerate() {
            let half = v / 128;
            let r = v % 128;
            let quarter = r / 32;
            let l = r % 32;
            let qlb = ql[half * 64 + l + if quarter % 2 == 1 { 32 } else { 0 }];
            let lo = if quarter < 2 { qlb & 0xF } else { qlb >> 4 };
            let hi = (qh[half * 32 + l] >> (2 * quarter)) & 3;
            let q = (lo | (hi << 4)) as i8 - 32;
            let s = sc[half * 8 + l / 16 + 2 * quarter] as i8;
            let want = -0.015625f32 * f32::from(s) * f32::from(q);
            assert_eq!(g.to_bits(), want.to_bits(), "value {v}");
        }
    }

    /// Sub-block 0 has scale 2 and min 3, sub-block 1 has zeros; the first quant byte holds 10 for
    /// sub-block 0 (low nibble) and 5 for sub-block 1.
    #[test]
    fn q4_k_known_values() {
        let mut b = vec![0u8; 144];
        b[..2].copy_from_slice(&h(0.5));
        b[2..4].copy_from_slice(&h(0.25));
        b[4] = 2;
        b[8] = 3;
        b[16] = 0x5A;
        let got = decode_row(&Q4K, &b, 256).unwrap();
        assert_eq!(got[0], 0.5 * 2.0 * 10.0 - 0.25 * 3.0);
        assert_eq!(got[1], -0.75);
        assert_eq!(got[32], 0.0);
    }

    #[test]
    fn wrong_sizes_are_errors() {
        let mut out = vec![0f32; 256];
        assert!(Q5K.decode_block(&[0u8; 175], &mut out).is_err());
        assert!(Q6K.decode_block(&[0u8; 210], &mut out[..255]).is_err());
    }
}
