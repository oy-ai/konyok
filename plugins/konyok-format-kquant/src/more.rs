// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions Copyright (c) 2023-2026 The ggml authors (ported from ggml / llama.cpp, MIT; see NOTICE)

//! The other ggml block formats of the MoE GGUF mixes (DeepSeek V4.1 Flash UD-IQ3_XXS: IQ2_XXS,
//! IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q3_K, MXFP4; Hy4 mix: IQ3_S, IQ4_XS; Gemma-4 UD-Q4_K_XL: Q5_1,
//! IQ4_NL; plus Q2_K, Q4_0, Q4_1, Q5_0 for completeness) as [`QuantFormat`] plugins.
//!
//! Each decoder is a line-by-line port of ggml's `dequantize_row_*` (`ggml/src/ggml-quants.c`,
//! llama.cpp 0.9.0, MIT) with the tables of `ggml-common.h` ([`konyok_quant::ggml_tables`]). The float
//! expressions are evaluated as written in C and unfused (`d * q - m` is a multiply then a
//! subtract): bit-exact with ggml built without FP contraction. With contraction (`clang -O3` on
//! arm64 contracts `x*d + m` into an FMA) only the formats with a min (Q2_K, Q4_1, Q5_1) can
//! differ, by one rounding (see `tests/ggml_golden.rs`).

use crate::{QK_K, f16_at};
use konyok_core::GgmlType;
use konyok_quant::ggml_tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
    KVALUES_FP4, KVALUES_IQ4NL,
};
use konyok_quant::{BlockCodec, KQuantKind, block_format};

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Byte `j` of a little-endian u64 grid entry.
fn g8(v: u64, j: usize) -> f32 {
    f32::from((v >> (8 * j)) as u8)
}

/// Byte `j` of a little-endian u32 grid entry.
fn g4(v: u32, j: usize) -> f32 {
    f32::from((v >> (8 * j)) as u8)
}

fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// `ggml_e8m0_to_fp32_half`.
pub fn e8m0_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        0x0020_0000 << x
    } else {
        u32::from(x - 1) << 23
    };
    f32::from_bits(bits)
}

macro_rules! fmt_plugin {
    ($ty:ident, $id:literal, $desc:literal, $ggml:literal, $elems:expr, $bytes:expr, $kind:ident, $decode:ident) => {
        block_format! {
            #[doc = $desc]
            $ty {
                id: $id,
                description: $desc,
                ggml_type: GgmlType($ggml),
                elems: $elems,
                bytes: $bytes,
                codec: BlockCodec::KQuant(KQuantKind::$kind),
                decode: $decode,
            }
        }
    };
}

fmt_plugin!(
    Q2K,
    "q2_k",
    "ggml Q2_K: 256 values, 16 x 16 with 4-bit scale/min, 2-bit quants",
    10,
    QK_K,
    84,
    Q2K,
    dq_q2k
);
fmt_plugin!(
    Q3K,
    "q3_k",
    "ggml Q3_K: 256 values, 16 x 16 with 6-bit scales, 3-bit quants",
    11,
    QK_K,
    110,
    Q3K,
    dq_q3k
);
fmt_plugin!(
    Iq2Xxs,
    "iq2_xxs",
    "ggml IQ2_XXS: 256 values, E8 grid of 256, 2.06 bpw",
    16,
    QK_K,
    66,
    Iq2Xxs,
    dq_iq2xxs
);
fmt_plugin!(
    Iq2Xs,
    "iq2_xs",
    "ggml IQ2_XS: 256 values, E8 grid of 512, 2.31 bpw",
    17,
    QK_K,
    74,
    Iq2Xs,
    dq_iq2xs
);
fmt_plugin!(
    Iq2S,
    "iq2_s",
    "ggml IQ2_S: 256 values, grid of 1024, explicit signs, 2.56 bpw",
    22,
    QK_K,
    82,
    Iq2S,
    dq_iq2s
);
fmt_plugin!(
    Iq3Xxs,
    "iq3_xxs",
    "ggml IQ3_XXS: 256 values, grid of 256 x 4, 3.06 bpw",
    18,
    QK_K,
    98,
    Iq3Xxs,
    dq_iq3xxs
);
fmt_plugin!(
    Iq3S,
    "iq3_s",
    "ggml IQ3_S: 256 values, grid of 512 x 4, explicit signs, 3.44 bpw",
    21,
    QK_K,
    110,
    Iq3S,
    dq_iq3s
);
fmt_plugin!(
    Iq4Nl,
    "iq4_nl",
    "ggml IQ4_NL: 32 values, non-linear 4-bit, 4.5 bpw",
    20,
    32,
    18,
    Iq4Nl,
    dq_iq4nl
);
fmt_plugin!(
    Iq4Xs,
    "iq4_xs",
    "ggml IQ4_XS: 256 values, non-linear 4-bit, 6-bit sub-scales, 4.25 bpw",
    23,
    QK_K,
    136,
    Iq4Xs,
    dq_iq4xs
);
fmt_plugin!(
    Q4_0,
    "q4_0",
    "ggml Q4_0: 32 values, f16 d, 4-bit (q - 8)",
    2,
    32,
    18,
    Q4_0,
    dq_q4_0
);
fmt_plugin!(
    Q4_1,
    "q4_1",
    "ggml Q4_1: 32 values, f16 d and m, 4-bit",
    3,
    32,
    20,
    Q4_1,
    dq_q4_1
);
fmt_plugin!(
    Q5_0,
    "q5_0",
    "ggml Q5_0: 32 values, f16 d, 5-bit (q - 16)",
    6,
    32,
    22,
    Q5_0,
    dq_q5_0
);
fmt_plugin!(
    Q5_1,
    "q5_1",
    "ggml Q5_1: 32 values, f16 d and m, 5-bit",
    7,
    32,
    24,
    Q5_1,
    dq_q5_1
);
fmt_plugin!(
    Mxfp4,
    "mxfp4",
    "ggml MXFP4: 32 values, E8M0 scale, E2M1 (doubled) values",
    39,
    32,
    17,
    Mxfp4,
    dq_mxfp4
);

fn dq_q2k(b: &[u8], y: &mut [f32]) {
    let (scales, qs) = (&b[..16], &b[16..80]);
    let (d, min) = (f16_at(b, 80), f16_at(b, 82));
    let mut is = 0;
    let mut o = 0;
    for n in 0..2 {
        let q = &qs[32 * n..32 * n + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for half in 0..2 {
                let sc = scales[is];
                is += 1;
                let (dl, ml) = (d * f32::from(sc & 0xF), min * f32::from(sc >> 4));
                for l in 0..16 {
                    y[o] = dl * f32::from((q[l + 16 * half] >> shift) & 3) - ml;
                    o += 1;
                }
            }
            shift += 2;
        }
    }
}

fn dq_q3k(b: &[u8], y: &mut [f32]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let (hm, qs) = (&b[..32], &b[32..96]);
    let d_all = f16_at(b, 108);
    let mut aux = [u32_at(b, 96), u32_at(b, 100), u32_at(b, 104), 0];
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let scale = |i: usize| (aux[i / 4] >> (8 * (i % 4))) as u8 as i8;
    let mut m = 1u8;
    let mut is = 0;
    let mut o = 0;
    for n in 0..2 {
        let q = &qs[32 * n..32 * n + 32];
        let mut shift = 0;
        for _ in 0..4 {
            for half in 0..2 {
                let dl = d_all * f32::from(i16::from(scale(is)) - 32);
                is += 1;
                for l in 0..16 {
                    let i = l + 16 * half;
                    let v = ((q[i] >> shift) & 3) as i8 - if hm[i] & m != 0 { 0 } else { 4 };
                    y[o] = dl * f32::from(v);
                    o += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
    }
}

fn dq_iq2xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for ib32 in 0..8 {
        let a0 = u32_at(b, 2 + 8 * ib32);
        let a1 = u32_at(b, 6 + 8 * ib32);
        let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[((a0 >> (8 * l)) & 0xFF) as usize];
            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = db * g8(grid, j) * sign(signs, j);
            }
        }
    }
}

fn dq_iq2xs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let scales = &b[66..74];
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + f32::from(scales[ib32] & 0xF)) * 0.25,
            d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let q = u16_at(b, 2 + 2 * (4 * ib32 + l));
            let grid = IQ2XS_GRID[usize::from(q & 511)];
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = db[l / 2] * g8(grid, j) * sign(signs, j);
            }
        }
    }
}

fn dq_iq2s(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
    for ib32 in 0..8 {
        let db = [
            d * (0.5 + f32::from(scales[ib32] & 0xF)) * 0.25,
            d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let idx =
                usize::from(qs[4 * ib32 + l]) | ((usize::from(qh[ib32]) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx];
            let s = signs[4 * ib32 + l];
            for j in 0..8 {
                y[32 * ib32 + 8 * l + j] = db[l / 2] * g8(grid, j) * sign(s, j);
            }
        }
    }
}

fn dq_iq3xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qs = &b[2..66];
    for ib32 in 0..8 {
        let aux = u32_at(b, 66 + 4 * ib32);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l])];
            let g2 = IQ3XXS_GRID[usize::from(qs[8 * ib32 + 2 * l + 1])];
            for j in 0..4 {
                y[32 * ib32 + 8 * l + j] = db * g4(g1, j) * sign(signs, j);
                y[32 * ib32 + 8 * l + j + 4] = db * g4(g2, j) * sign(signs, j + 4);
            }
        }
    }
}

fn dq_iq3s(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    for ib32 in 0..8 {
        let sc = scales[ib32 / 2] >> (4 * (ib32 % 2)) & 0xF;
        let db = d * f32::from(1 + 2 * sc);
        let h = usize::from(qh[ib32]);
        for l in 0..4 {
            let g1 = IQ3S_GRID[usize::from(qs[8 * ib32 + 2 * l]) | ((h << (8 - 2 * l)) & 256)];
            let g2 = IQ3S_GRID[usize::from(qs[8 * ib32 + 2 * l + 1]) | ((h << (7 - 2 * l)) & 256)];
            let s = signs[4 * ib32 + l];
            for j in 0..4 {
                y[32 * ib32 + 8 * l + j] = db * g4(g1, j) * sign(s, j);
                y[32 * ib32 + 8 * l + j + 4] = db * g4(g2, j) * sign(s, j + 4);
            }
        }
    }
}

fn dq_iq4nl(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for j in 0..16 {
        y[j] = d * f32::from(KVALUES_IQ4NL[usize::from(b[2 + j] & 0xF)]);
        y[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(b[2 + j] >> 4)]);
    }
}

fn dq_iq4xs(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let sh = u16_at(b, 2);
    let (sl, qs) = (&b[4..8], &b[8..136]);
    for ib in 0..8 {
        let ls = i32::from((sl[ib / 2] >> (4 * (ib % 2))) & 0xF)
            | (i32::from((sh >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            y[32 * ib + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(qs[16 * ib + j] & 0xF)]);
            y[32 * ib + j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(qs[16 * ib + j] >> 4)]);
        }
    }
}

fn dq_q4_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    for j in 0..16 {
        y[j] = (i32::from(b[2 + j] & 0xF) - 8) as f32 * d;
        y[j + 16] = (i32::from(b[2 + j] >> 4) - 8) as f32 * d;
    }
}

fn dq_q4_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (f16_at(b, 0), f16_at(b, 2));
    for j in 0..16 {
        y[j] = f32::from(b[4 + j] & 0xF) * d + m;
        y[j + 16] = f32::from(b[4 + j] >> 4) * d + m;
    }
}

fn dq_q5_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qh = u32_at(b, 2);
    for j in 0..16 {
        let xh0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
        y[j] = (i32::from((b[6 + j] & 0xF) | xh0) - 16) as f32 * d;
        y[j + 16] = (i32::from((b[6 + j] >> 4) | xh1) - 16) as f32 * d;
    }
}

fn dq_q5_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (f16_at(b, 0), f16_at(b, 2));
    let qh = u32_at(b, 4);
    for j in 0..16 {
        let xh0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
        y[j] = f32::from((b[8 + j] & 0xF) | xh0) * d + m;
        y[j + 16] = f32::from((b[8 + j] >> 4) | xh1) * d + m;
    }
}

fn dq_mxfp4(b: &[u8], y: &mut [f32]) {
    let d = e8m0_half(b[0]);
    for j in 0..16 {
        y[j] = f32::from(KVALUES_FP4[usize::from(b[1 + j] & 0xF)]) * d;
        y[j + 16] = f32::from(KVALUES_FP4[usize::from(b[1 + j] >> 4)]) * d;
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use konyok_core::GgmlType;
    use konyok_quant::format_for_ggml;

    #[test]
    fn registered_under_their_ggml_types() {
        konyok_quant::QuantRegistry::validate().unwrap();
        for (t, id, bytes) in [
            (10, "q2_k", 84),
            (11, "q3_k", 110),
            (16, "iq2_xxs", 66),
            (17, "iq2_xs", 74),
            (22, "iq2_s", 82),
            (18, "iq3_xxs", 98),
            (21, "iq3_s", 110),
            (20, "iq4_nl", 18),
            (23, "iq4_xs", 136),
            (2, "q4_0", 18),
            (3, "q4_1", 20),
            (6, "q5_0", 22),
            (7, "q5_1", 24),
            (39, "mxfp4", 17),
        ] {
            let f = format_for_ggml(GgmlType(t)).unwrap();
            assert_eq!((f.id(), f.block_bytes()), (id, bytes));
        }
    }

    #[test]
    fn e8m0_half_matches_ggml() {
        assert_eq!(super::e8m0_half(0).to_bits(), 0x0020_0000);
        assert_eq!(super::e8m0_half(1).to_bits(), 0x0040_0000);
        assert_eq!(super::e8m0_half(127), 0.5);
        assert_eq!(super::e8m0_half(128), 1.0);
    }
}
