// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O, konyok M4-C5): the skeleton kernels of M4b over one decoder per format
//! (`dq/<fmt>.rs`, template T-D). Formats are `u32` ids keyed on the codec ([`fmt_of`]), never on a
//! plugin id; a kernel takes `fmt` (and the affine group) as comptime parameters and reads a weight
//! through [`ld16`] / [`dc16`] in 16-value units. The GEMV reads it through the trait [`Fmt`]
//! instead, one type per format.
//!
//! Exact orders (device-independent, over virtual threads; the host twins are [`order`]):
//! - GEMV (`exact`): `q:kernels.rs:14–19` (MMVQ): virtual thread `tid` of `32·nwarps` takes the
//!   16-value units `tid, tid + 32·nwarps, ..` of the row, one FMA per element in unit order,
//!   warp partials into 32 lanes, xor butterfly 16, 8, 4, 2, 1.
//! - GEMM (`gemm_x`): per output, one FMA per element along K in order (`q:kernels.rs:20–23`).
//! - `-id`: the same per routed expert.
//!
//! Files: `mod.rs` is O; `dq/<fmt>.rs` are M4-D01..D22; `gemv.rs` M4-K01, `gemm_x.rs` K02,
//! `gemm_cmma.rs` K03, `moe_aux.rs` K04, `act_q8.rs` K05, `order.rs` K06, `shape.rs` K07; their
//! stubs fill zeros (`// STUB <id>`) or return `Error::not_yet`.
//!
//! Deviations from the m4.md sketch (C5): `qk_of` / `bb_of` take the group (affine 2-bit blocks
//! are 64 or 128 values); plain formats are 16-value blocks (`F_F32`: 64 bytes); `RAW` = 16 words
//! (an F32 unit is 16 words).

use crate::{BlockCodec, KQuantKind};

pub mod act_q8;
pub mod fmt;
pub mod gemm_cmma;
pub mod gemm_x;
pub mod gemv;
pub mod gemv_rounds;
pub(crate) mod kk_prelude;
pub mod moe_aux;
pub mod order;
pub mod rows;
pub mod shape;
pub(crate) mod step;

/// The decoders, one file per format (found by `build.rs`).
mod dq {
    include!(concat!(env!("OUT_DIR"), "/sk_dq.rs"));
}

pub use dq::affine2::AffineTwoBit;
pub use dq::iq2_s::IQ2_S;
pub use dq::iq2_xs::IQ2_XS;
pub use dq::iq2_xxs::IQ2_XXS;
pub use dq::iq3_s::IQ3_S;
pub use dq::iq3_xxs::IQ3_XXS;
pub use dq::mxfp4::MXFP4;
pub use dq::q3_k::Q3_K;
pub use dq::q4_k::Q4_K;
pub use dq::q8_0::{ByteCodes, Q8_0};
pub use fmt::Fmt;

pub const F_AFFINE2: u32 = 0;
pub const F_Q8_0: u32 = 1;
pub const F_Q4_K: u32 = 2;
pub const F_Q5_K: u32 = 3;
pub const F_Q6_K: u32 = 4;
pub const F_Q3_K: u32 = 5;
pub const F_Q2_K: u32 = 6;
pub const F_IQ2_XXS: u32 = 7;
pub const F_IQ2_XS: u32 = 8;
pub const F_IQ2_S: u32 = 9;
pub const F_IQ3_XXS: u32 = 10;
pub const F_IQ3_S: u32 = 11;
pub const F_IQ4_NL: u32 = 12;
pub const F_IQ4_XS: u32 = 13;
pub const F_Q4_0: u32 = 14;
pub const F_Q4_1: u32 = 15;
pub const F_Q5_0: u32 = 16;
pub const F_Q5_1: u32 = 17;
pub const F_MXFP4: u32 = 18;
pub const F_F32: u32 = 19;
pub const F_F16: u32 = 20;
pub const F_BF16: u32 = 21;

/// Every format id, in id order.
pub const FORMATS: [u32; 22] = [
    F_AFFINE2, F_Q8_0, F_Q4_K, F_Q5_K, F_Q6_K, F_Q3_K, F_Q2_K, F_IQ2_XXS, F_IQ2_XS, F_IQ2_S,
    F_IQ3_XXS, F_IQ3_S, F_IQ4_NL, F_IQ4_XS, F_Q4_0, F_Q4_1, F_Q5_0, F_Q5_1, F_MXFP4, F_F32, F_F16,
    F_BF16,
];

/// Raw words per 16-value unit ([`ld16`] → [`dc16`]).
pub const RAW: usize = 16;

/// The format id and affine group of a codec; `None` for `Opaque`.
pub fn fmt_of(codec: BlockCodec) -> Option<(u32, u32)> {
    use konyok_core::DType;
    Some(match codec {
        BlockCodec::Plain(DType::F32) => (F_F32, 0),
        BlockCodec::Plain(DType::F16) => (F_F16, 0),
        BlockCodec::Plain(DType::BF16) => (F_BF16, 0),
        BlockCodec::Plain(_) | BlockCodec::Opaque => return None,
        BlockCodec::SymInt8 { group: 32 } => (F_Q8_0, 0),
        BlockCodec::SymInt8 { .. } => return None,
        BlockCodec::Affine2Bit { group } => (F_AFFINE2, u32::try_from(group).ok()?),
        BlockCodec::KQuant(k) => (
            match k {
                KQuantKind::Q4K => F_Q4_K,
                KQuantKind::Q5K => F_Q5_K,
                KQuantKind::Q6K => F_Q6_K,
                KQuantKind::Q2K => F_Q2_K,
                KQuantKind::Q3K => F_Q3_K,
                KQuantKind::Iq2Xxs => F_IQ2_XXS,
                KQuantKind::Iq2Xs => F_IQ2_XS,
                KQuantKind::Iq2S => F_IQ2_S,
                KQuantKind::Iq3Xxs => F_IQ3_XXS,
                KQuantKind::Iq3S => F_IQ3_S,
                KQuantKind::Iq4Nl => F_IQ4_NL,
                KQuantKind::Iq4Xs => F_IQ4_XS,
                KQuantKind::Q4_0 => F_Q4_0,
                KQuantKind::Q4_1 => F_Q4_1,
                KQuantKind::Q5_0 => F_Q5_0,
                KQuantKind::Q5_1 => F_Q5_1,
                KQuantKind::Mxfp4 => F_MXFP4,
                KQuantKind::Mxfp8 => return None,
            },
            0,
        ),
    })
}

/// The quant-format plugin id of a format (`konyok_quant::QuantRegistry`; `affine2` is `q2_0` at
/// group 64, `pq2_0` at 128).
pub const fn name_of(fmt: u32) -> &'static str {
    match fmt {
        F_AFFINE2 => "affine2",
        F_Q8_0 => "q8_0",
        F_Q4_K => "q4_k",
        F_Q5_K => "q5_k",
        F_Q6_K => "q6_k",
        F_Q3_K => "q3_k",
        F_Q2_K => "q2_k",
        F_IQ2_XXS => "iq2_xxs",
        F_IQ2_XS => "iq2_xs",
        F_IQ2_S => "iq2_s",
        F_IQ3_XXS => "iq3_xxs",
        F_IQ3_S => "iq3_s",
        F_IQ4_NL => "iq4_nl",
        F_IQ4_XS => "iq4_xs",
        F_Q4_0 => "q4_0",
        F_Q4_1 => "q4_1",
        F_Q5_0 => "q5_0",
        F_Q5_1 => "q5_1",
        F_MXFP4 => "mxfp4",
        F_F32 => "f32",
        F_F16 => "f16",
        F_BF16 => "bf16",
        _ => "?",
    }
}

/// The grid table of `fmt` (the `tab` argument of [`ld16`] / [`dc16`]); `[0]` when it has none.
pub fn tab_of(fmt: u32) -> Vec<i32> {
    match fmt {
        F_AFFINE2 => dq::affine2::tab(),
        F_Q8_0 => dq::q8_0::tab(),
        F_Q4_K => dq::q4_k::tab(),
        F_Q5_K => dq::q5_k::tab(),
        F_Q6_K => dq::q6_k::tab(),
        F_Q3_K => dq::q3_k::tab(),
        F_Q2_K => dq::q2_k::tab(),
        F_IQ2_XXS => dq::iq2_xxs::tab(),
        F_IQ2_XS => dq::iq2_xs::tab(),
        F_IQ2_S => dq::iq2_s::tab(),
        F_IQ3_XXS => dq::iq3_xxs::tab(),
        F_IQ3_S => dq::iq3_s::tab(),
        F_IQ4_NL => dq::iq4_nl::tab(),
        F_IQ4_XS => dq::iq4_xs::tab(),
        F_Q4_0 => dq::q4_0::tab(),
        F_Q4_1 => dq::q4_1::tab(),
        F_Q5_0 => dq::q5_0::tab(),
        F_Q5_1 => dq::q5_1::tab(),
        F_MXFP4 => dq::mxfp4::tab(),
        F_F32 => dq::dense_f32::tab(),
        F_F16 => dq::dense_f16::tab(),
        F_BF16 => dq::dense_bf16::tab(),
        _ => vec![0],
    }
}

/// Values per block of `fmt` (`group` for the affine format).
pub const fn qk_of(fmt: u32, group: u32) -> usize {
    match fmt {
        F_AFFINE2 => group as usize,
        F_Q8_0 => 32,
        F_Q4_K => 256,
        F_Q5_K => 256,
        F_Q6_K => 256,
        F_Q3_K => 256,
        F_Q2_K => 256,
        F_IQ2_XXS => 256,
        F_IQ2_XS => 256,
        F_IQ2_S => 256,
        F_IQ3_XXS => 256,
        F_IQ3_S => 256,
        F_IQ4_NL => 32,
        F_IQ4_XS => 256,
        F_Q4_0 => 32,
        F_Q4_1 => 32,
        F_Q5_0 => 32,
        F_Q5_1 => 32,
        F_MXFP4 => 32,
        F_F32 => 16,
        F_F16 => 16,
        F_BF16 => 16,
        _ => 0,
    }
}

/// Bytes per block of `fmt` (`2 + group / 4` for the affine format).
pub const fn bb_of(fmt: u32, group: u32) -> usize {
    match fmt {
        F_AFFINE2 => 2 + group as usize / 4,
        F_Q8_0 => 34,
        F_Q4_K => 144,
        F_Q5_K => 176,
        F_Q6_K => 210,
        F_Q3_K => 110,
        F_Q2_K => 84,
        F_IQ2_XXS => 66,
        F_IQ2_XS => 74,
        F_IQ2_S => 82,
        F_IQ3_XXS => 98,
        F_IQ3_S => 110,
        F_IQ4_NL => 18,
        F_IQ4_XS => 136,
        F_Q4_0 => 18,
        F_Q4_1 => 20,
        F_Q5_0 => 22,
        F_Q5_1 => 24,
        F_MXFP4 => 17,
        F_F32 => 64,
        F_F16 => 32,
        F_BF16 => 32,
        _ => 0,
    }
}

konyok_backend::with_cube! {
    use konyok_backend::cubecl;
    use cubecl::prelude::*;

    /// The global reads of the 16 values `kb .. kb + 16` (a multiple of 16 inside the block) of the
    /// block at byte `b` of `w` into `raw[o .. o + RAW]` (`tab`: the format's grid table, or any
    /// tensor for formats without one).
    #[cube]
    #[allow(clippy::too_many_arguments)]
    pub fn ld16(w: &Tensor<i32>, tab: &Tensor<i32>, b: usize, kb: usize, raw: &mut Array<u32>, o: usize, #[comptime] fmt: u32, #[comptime] group: u32) {
    if comptime![fmt == F_AFFINE2] {
        dq::affine2::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q8_0] {
        dq::q8_0::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q4_K] {
        dq::q4_k::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q5_K] {
        dq::q5_k::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q6_K] {
        dq::q6_k::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q3_K] {
        dq::q3_k::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q2_K] {
        dq::q2_k::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_IQ2_XXS] {
        dq::iq2_xxs::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_IQ2_XS] {
        dq::iq2_xs::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_IQ2_S] {
        dq::iq2_s::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_IQ3_XXS] {
        dq::iq3_xxs::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_IQ3_S] {
        dq::iq3_s::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_IQ4_NL] {
        dq::iq4_nl::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_IQ4_XS] {
        dq::iq4_xs::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q4_0] {
        dq::q4_0::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q4_1] {
        dq::q4_1::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q5_0] {
        dq::q5_0::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_Q5_1] {
        dq::q5_1::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_MXFP4] {
        dq::mxfp4::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_F32] {
        dq::dense_f32::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_F16] {
        dq::dense_f16::ld(w, tab, b, kb, raw, o, group);
    }
    if comptime![fmt == F_BF16] {
        dq::dense_bf16::ld(w, tab, b, kb, raw, o, group);
    }
    }

    /// The 16 f32 values of [`ld16`]'s raw words (unit at `kb` of its block) into `v[0..16]`.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    pub fn dc16(raw: &Array<u32>, tab: &Tensor<i32>, o: usize, kb: usize, v: &mut Array<f32>, #[comptime] fmt: u32, #[comptime] group: u32) {
    if comptime![fmt == F_AFFINE2] {
        dq::affine2::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q8_0] {
        dq::q8_0::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q4_K] {
        dq::q4_k::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q5_K] {
        dq::q5_k::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q6_K] {
        dq::q6_k::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q3_K] {
        dq::q3_k::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q2_K] {
        dq::q2_k::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_IQ2_XXS] {
        dq::iq2_xxs::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_IQ2_XS] {
        dq::iq2_xs::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_IQ2_S] {
        dq::iq2_s::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_IQ3_XXS] {
        dq::iq3_xxs::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_IQ3_S] {
        dq::iq3_s::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_IQ4_NL] {
        dq::iq4_nl::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_IQ4_XS] {
        dq::iq4_xs::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q4_0] {
        dq::q4_0::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q4_1] {
        dq::q4_1::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q5_0] {
        dq::q5_0::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_Q5_1] {
        dq::q5_1::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_MXFP4] {
        dq::mxfp4::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_F32] {
        dq::dense_f32::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_F16] {
        dq::dense_f16::dc(raw, tab, o, kb, v, group);
    }
    if comptime![fmt == F_BF16] {
        dq::dense_bf16::dc(raw, tab, o, kb, v, group);
    }
    }
}
