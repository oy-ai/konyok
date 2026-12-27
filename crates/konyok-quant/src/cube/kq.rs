// SPDX-License-Identifier: Apache-2.0

//! `qmatmul_msl_kq`: hand-written MSL kernels on Metal for the ggml formats of the popular GGUF
//! mixes — Q4_K, Q5_K, Q6_K (`BlockCodec::KQuant`, `plugins/konyok-format-kquant`) and Q8_0
//! (`BlockCodec::SymInt8 { 32 }`) — so a standard Q4_K_M model (Q4_K + Q6_K + Q8_0, a few Q5_K)
//! runs every matmul in one kernel family and the mixed-format weight groups of one input
//! (gate + up, qkv + z, q + k + v) still go in one launch.
//!
//! * Decode (≤ [`GEMV_MAX_TOKENS`] tokens): a GEMV per format in the structure of llama.cpp's
//!   `kernel_mul_mv_{q8_0,q4_K,q5_K,q6_K}_f32` (MIT, ggml-org/llama.cpp 0.9.0,
//!   `ggml/src/ggml-metal/kernels/mul_mv.metal`): `NR` rows per simdgroup, the lanes split a row's
//!   blocks, f32 activations, f32 accumulation, `simd_sum` per row. Up to [`MAX_GROUPED`] weights
//!   of one input in one grid (the threadgroups' x index runs over the weights' row tiles in
//!   order), one grid layer (z) per token.
//! * Prefill: the matrix-unit GEMM of [`super::tensor_ops`] (`mpp::tensor_ops::matmul2d`): per K
//!   step a threadgroup dequantises its rows × `ks` weights into threadgroup memory as half
//!   (llama.cpp `kernel_mul_mm` does the same: the k-quant values `d·sc·q − dmin·m` are rounded to
//!   half) and multiplies them with the activations in the selected [`TopsMode`] (half by default,
//!   hi/lo for f32-accurate activations; the weights are half in both).
//!
//! Numerics: the `F32` / `TorchF32` profiles (Metal claims no summation order for F32 mode); the
//! kernels are checked against the f64-accumulated reference dot (tests at the end).

use super::kq_cube;
use super::kq_gemv_cube;
use super::plain::CubePlainQMatmul;
use super::tensor_ops::{self, MslKernel, PreparedX, TopsMode, TopsTile};
use super::{to_cube, to_cube_f, u32_of, upload_weight_words, upload_words};
use crate::{
    BlockCodec, KQuantKind, QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat, knobs, row_bytes,
};
use burn::tensor::{DType, Tensor};
use burn_cubecl::CubeBackend;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use cubecl::server::{KernelArguments, MetadataBindingInfo};
use konyok_backend::{burn_cubecl, cubecl};
use konyok_core::{Error, Plugin, Result, register};
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::{KernelCtx, KernelPlugin, PRIORITY_CUBE_TUNED};

/// Most tokens the GEMV takes; more go to the matrix-unit GEMM.
pub const GEMV_MAX_TOKENS: usize = 8;

/// Most weights in one launch.
pub const MAX_GROUPED: usize = 3;

/// The formats these kernels run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KqFmt {
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    /// Plain f32 weights (routers, small gates): GEMV in f32, the GEMM stages them as half
    /// (llama.cpp `kernel_mul_mm_f32_f32` does the same).
    F32,
    /// The formats below run through the generic 32-value-chunk kernels ([`GEN_FMTS`]).
    Q2K,
    Q3K,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq4Nl,
    Iq4Xs,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Mxfp4,
}

/// Every format, in [`KqFmt::id`] order.
pub const ALL_FMTS: [KqFmt; 19] = [
    KqFmt::Q8_0,
    KqFmt::Q4K,
    KqFmt::Q5K,
    KqFmt::Q6K,
    KqFmt::F32,
    KqFmt::Q2K,
    KqFmt::Q3K,
    KqFmt::Iq2Xxs,
    KqFmt::Iq2Xs,
    KqFmt::Iq2S,
    KqFmt::Iq3Xxs,
    KqFmt::Iq3S,
    KqFmt::Iq4Nl,
    KqFmt::Iq4Xs,
    KqFmt::Q4_0,
    KqFmt::Q4_1,
    KqFmt::Q5_0,
    KqFmt::Q5_1,
    KqFmt::Mxfp4,
];

impl KqFmt {
    pub fn of(f: &dyn QuantFormat) -> Option<KqFmt> {
        match f.codec() {
            BlockCodec::SymInt8 { group: 32 } => Some(KqFmt::Q8_0),
            BlockCodec::KQuant(KQuantKind::Q4K) => Some(KqFmt::Q4K),
            BlockCodec::KQuant(KQuantKind::Q5K) => Some(KqFmt::Q5K),
            BlockCodec::KQuant(KQuantKind::Q6K) => Some(KqFmt::Q6K),
            BlockCodec::Plain(konyok_core::DType::F32) if !plain_f32_off() => Some(KqFmt::F32),
            BlockCodec::KQuant(KQuantKind::Q2K) => Some(KqFmt::Q2K),
            BlockCodec::KQuant(KQuantKind::Q3K) => Some(KqFmt::Q3K),
            BlockCodec::KQuant(KQuantKind::Iq2Xxs) => Some(KqFmt::Iq2Xxs),
            BlockCodec::KQuant(KQuantKind::Iq2Xs) => Some(KqFmt::Iq2Xs),
            BlockCodec::KQuant(KQuantKind::Iq2S) => Some(KqFmt::Iq2S),
            BlockCodec::KQuant(KQuantKind::Iq3Xxs) => Some(KqFmt::Iq3Xxs),
            BlockCodec::KQuant(KQuantKind::Iq3S) => Some(KqFmt::Iq3S),
            BlockCodec::KQuant(KQuantKind::Iq4Nl) => Some(KqFmt::Iq4Nl),
            BlockCodec::KQuant(KQuantKind::Iq4Xs) => Some(KqFmt::Iq4Xs),
            BlockCodec::KQuant(KQuantKind::Q4_0) => Some(KqFmt::Q4_0),
            BlockCodec::KQuant(KQuantKind::Q4_1) => Some(KqFmt::Q4_1),
            BlockCodec::KQuant(KQuantKind::Q5_0) => Some(KqFmt::Q5_0),
            BlockCodec::KQuant(KQuantKind::Q5_1) => Some(KqFmt::Q5_1),
            BlockCodec::KQuant(KQuantKind::Mxfp4) => Some(KqFmt::Mxfp4),
            _ => None,
        }
    }
    /// The format of a ggml tensor type id (`ggml_type`), if a kernel here runs it.
    pub const fn from_ggml(ty: u32) -> Option<KqFmt> {
        Some(match ty {
            0 => KqFmt::F32,
            2 => KqFmt::Q4_0,
            3 => KqFmt::Q4_1,
            6 => KqFmt::Q5_0,
            7 => KqFmt::Q5_1,
            8 => KqFmt::Q8_0,
            10 => KqFmt::Q2K,
            11 => KqFmt::Q3K,
            12 => KqFmt::Q4K,
            13 => KqFmt::Q5K,
            14 => KqFmt::Q6K,
            16 => KqFmt::Iq2Xxs,
            17 => KqFmt::Iq2Xs,
            18 => KqFmt::Iq3Xxs,
            20 => KqFmt::Iq4Nl,
            21 => KqFmt::Iq3S,
            22 => KqFmt::Iq2S,
            23 => KqFmt::Iq4Xs,
            39 => KqFmt::Mxfp4,
            _ => return None,
        })
    }
    /// Values per block.
    pub const fn qk(self) -> usize {
        match self {
            KqFmt::Q8_0
            | KqFmt::F32
            | KqFmt::Iq4Nl
            | KqFmt::Q4_0
            | KqFmt::Q4_1
            | KqFmt::Q5_0
            | KqFmt::Q5_1
            | KqFmt::Mxfp4 => 32,
            _ => 256,
        }
    }
    pub const fn block_bytes(self) -> usize {
        match self {
            KqFmt::Q8_0 => 34,
            KqFmt::Q4K => 144,
            KqFmt::Q5K => 176,
            KqFmt::Q6K => 210,
            KqFmt::F32 => 128,
            KqFmt::Q2K => 84,
            KqFmt::Q3K => 110,
            KqFmt::Iq2Xxs => 66,
            KqFmt::Iq2Xs => 74,
            KqFmt::Iq2S => 82,
            KqFmt::Iq3Xxs => 98,
            KqFmt::Iq3S => 110,
            KqFmt::Iq4Nl => 18,
            KqFmt::Iq4Xs => 136,
            KqFmt::Q4_0 => 18,
            KqFmt::Q4_1 => 20,
            KqFmt::Q5_0 => 22,
            KqFmt::Q5_1 => 24,
            KqFmt::Mxfp4 => 17,
        }
    }
    pub const fn tag(self) -> &'static str {
        match self {
            KqFmt::Q8_0 => "q8",
            KqFmt::Q4K => "q4k",
            KqFmt::Q5K => "q5k",
            KqFmt::Q6K => "q6k",
            KqFmt::F32 => "f32",
            KqFmt::Q2K => "q2k",
            KqFmt::Q3K => "q3k",
            KqFmt::Iq2Xxs => "iq2xxs",
            KqFmt::Iq2Xs => "iq2xs",
            KqFmt::Iq2S => "iq2s",
            KqFmt::Iq3Xxs => "iq3xxs",
            KqFmt::Iq3S => "iq3s",
            KqFmt::Iq4Nl => "iq4nl",
            KqFmt::Iq4Xs => "iq4xs",
            KqFmt::Q4_0 => "q40",
            KqFmt::Q4_1 => "q41",
            KqFmt::Q5_0 => "q50",
            KqFmt::Q5_1 => "q51",
            KqFmt::Mxfp4 => "mxfp4",
        }
    }
    /// The staging switch's case number (the index in [`ALL_FMTS`]).
    pub const fn id(self) -> u32 {
        self as u32
    }
    /// Whether the format runs through the generic chunk kernels (`g8_<tag>` in [`GEN_SRC`]).
    pub(crate) const fn generic(self) -> bool {
        !matches!(
            self,
            KqFmt::Q8_0 | KqFmt::Q4K | KqFmt::Q5K | KqFmt::Q6K | KqFmt::F32
        )
    }
    /// Whether a generic-decoder format has a hand-ported GEMV body in [`GEMV_SHARED`] or
    /// [`GEMV_SHARED_TAIL`] (llama.cpp's `kernel_mul_mv_<type>_f32` structure) in place of
    /// the chunk GEMV.
    pub const fn hand_gemv(self) -> bool {
        matches!(self, KqFmt::Q3K)
    }
    /// Whether the GEMV splits a row tile's K blocks over the simdgroups of a threadgroup too
    /// (llama.cpp's Q8_0 layout: `NR` rows per threadgroup, partial sums reduced through
    /// threadgroup memory; `mv_<tag>_ks`) instead of one row tile per simdgroup.
    pub const fn ksplit(self) -> bool {
        matches!(self, KqFmt::Q8_0)
    }
    /// Whether the format's decode GEMV is the dedicated i-quant body ([`IQ_GEMV_SRC`]).
    pub const fn iq_gemv(self) -> bool {
        matches!(
            self,
            KqFmt::Iq2Xxs | KqFmt::Iq2Xs | KqFmt::Iq2S | KqFmt::Iq3Xxs | KqFmt::Iq3S
        )
    }
    /// GEMV rows per simdgroup (llama.cpp's `N_R0_*` for the hand-ported four; `KONYOK_KQ_NR_GEN`
    /// for the generic ones).
    pub fn nr(self) -> usize {
        match self {
            KqFmt::Q8_0 => knobs::kq::get().nr_q8 as usize,
            KqFmt::Q4K => knobs::kq::get().nr_q4k as usize,
            KqFmt::Q5K => knobs::kq::get().nr_q5k as usize,
            KqFmt::Q6K => knobs::kq::get().nr_q6k as usize,
            KqFmt::F32 => knobs::kq::get().nr_f32 as usize,
            KqFmt::Q3K => knobs::kq::get().nr_q3k as usize,
            KqFmt::Mxfp4 => knobs::kq::get().nr_mxfp4 as usize,
            _ => knobs::kq::get().nr_gen as usize,
        }
    }
}

/// `KONYOK_UNFUSED=kq_f32`: plain f32 weights stay on `qmatmul_plain_cube` (A/B).
fn plain_f32_off() -> bool {
    unfused("kq_f32")
}

/// `part` is in `fusion.disable` (`KONYOK_UNFUSED`).
fn unfused(part: &str) -> bool {
    konyok_config::section::<konyok_config::fixed::Fusion>()
        .disable
        .iter()
        .any(|p| p == part)
}

/// `KONYOK_KQ_Q8V`: the Q8_0 GEMV loads a lane's 8 quants as 4 half-words (1, the default) or 8
/// bytes (0); bit-identical.
fn q8_vec() -> bool {
    knobs::kq::get().q8v
}

/// `KONYOK_KQ_Q8U2=1`: the Q8_0 GEMV takes two blocks per iteration with all loads first (off by
/// default; same sums in the same order).
fn q8_u2() -> bool {
    knobs::kq::get().q8u2
}

/// GEMV simdgroups per threadgroup (`KONYOK_KQ_NSG`, default 2).
pub(crate) fn gemv_nsg() -> usize {
    knobs::kq::get().nsg as usize
}

/// GEMV simdgroups per threadgroup for a launch over `fmts`: `KONYOK_KQ_NSG_KS` (default 4, llama.cpp's
/// `N_SG_Q8_0`) when every format splits K over the simdgroups ([`KqFmt::ksplit`]), else
/// [`gemv_nsg`].
pub fn gemv_nsg_for(fmts: &[KqFmt]) -> usize {
    if !fmts.is_empty() && fmts.iter().all(|f| f.ksplit()) {
        knobs::kq::get().nsg_ks as usize
    } else {
        gemv_nsg()
    }
}

/// Row tiles (threadgroups) of a GEMV over `rows` rows of `f` with `nr` rows per simdgroup and
/// `nsg` simdgroups per threadgroup ([`KqFmt::ksplit`] formats: `nr` rows per threadgroup).
pub fn gemv_tiles(f: KqFmt, rows: usize, nr: usize, nsg: usize) -> usize {
    if f.ksplit() {
        rows.div_ceil(nr)
    } else {
        rows.div_ceil(nr * nsg)
    }
}

/// MSL of one row tile of a GEMV, for kernels built on [`gen_src`]: declares `r0` (the tile's
/// first row, from the threadgroup's tile index `ty`) and `res` (`nr` row sums), and runs the
/// format's body on weight `w` (row bytes `rb`, `rows` rows) and activations `y` (`k` values).
/// The kernel declares `threadgroup float kq_sh[KQ_SH];` and has `tiisg` / `sgitg`; rows are
/// written where [`gemv_lead`] holds. The tile's threads all take the same branch (K-split
/// bodies hold a threadgroup barrier).
pub fn gemv_tile(f: KqFmt, nr: usize, nsg: usize, ty: &str, a: &TileArgs<'_>) -> String {
    let TileArgs { w, rb, rows, y, k } = *a;
    let tag = f.tag();
    if f.ksplit() {
        format!(
            "const int r0 = ({ty}) * {nr};\n        float res[{nr}];\n        mv_{tag}_ks<{nr}, {nsg}>({w}, {rb}, {rows}, r0, {y}, {k}, tiisg, sgitg, kq_sh, res);\n"
        )
    } else {
        format!(
            "const int r0 = (({ty}) * {nsg} + (int)sgitg) * {nr};\n        float res[{nr}];\n        mv_{tag}<{nr}>({w}, {rb}, {rows}, r0, {y}, {k}, tiisg, res);\n"
        )
    }
}

/// The MSL expressions [`gemv_tile`] runs on: weight pointer, row bytes, rows, activations, K.
#[derive(Debug, Clone, Copy)]
pub struct TileArgs<'a> {
    pub w: &'a str,
    pub rb: &'a str,
    pub rows: &'a str,
    pub y: &'a str,
    pub k: &'a str,
}

/// The condition under which a thread writes its tile's row sums ([`gemv_tile`]).
pub fn gemv_lead(f: KqFmt) -> &'static str {
    if f.ksplit() {
        "tiisg == 0 && sgitg == 0"
    } else {
        "tiisg == 0"
    }
}

/// The GEMM tile (`KONYOK_KQ_TILE=ra,rt,sg[,ks[,db]]`); else with the pipelined staging 64 rows × 64
/// tokens, 4 simdgroups, K steps of 64 for every shape (AREX-2 pp512 1175 -> 1301 t/s over
/// [`TopsTile::for_shape`]'s 64/128 × 64 × 32; Qwen3-4B the same), [`TopsTile::for_shape`]'s
/// for the other stagings. Q8_0 takes 64 rows × 128 tokens (ggml's tensor tile): its weights are
/// twice the k-quants' bytes, and the taller token tile reads them half as often (M6, pp512
/// `gemm-kq/q8_0` 3790/1329/4156/6588 -> 3349/1221/3683/5847 µs, 0.97-1.10x -> 1.07-1.24x
/// ggml; the k-quants lose 13-50% on it).
pub(crate) fn gemm_tile(fmt: KqFmt, rows: usize, k: usize) -> TopsTile {
    static ENV: std::sync::OnceLock<Option<TopsTile>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| TopsTile::parse(knobs::kq::get().tile.as_deref()?));
    env.unwrap_or_else(|| match (stage_mode(), fmt) {
        (4, KqFmt::Q8_0) => TopsTile::new(64, 128, 4, 64, true),
        (4, _) => TopsTile::new(64, 64, 4, 64, true),
        _ => TopsTile::for_shape(rows, k),
    })
}

/// The plugin.
#[derive(Debug)]
pub struct MslKqMatmul;

impl MslKqMatmul {
    pub const ID: &'static str = "qmatmul_msl_kq";
}

impl Plugin for MslKqMatmul {
    fn id(&self) -> &'static str {
        Self::ID
    }
    fn description(&self) -> &'static str {
        "Metal MSL: Q4_K/Q5_K/Q6_K/Q8_0 GEMV (llama.cpp mul_mv structure) + matrix-unit GEMM (half weights)"
    }
}

impl KernelPlugin for MslKqMatmul {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        (ctx.caps.cubecl_kernels && ctx.caps.kind == konyok_backend::DeviceKind::Metal)
            .then_some(PRIORITY_CUBE_TUNED)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        matches!(profile, NumericsProfile::F32 | NumericsProfile::TorchF32)
    }
}

impl QMatmulKernel for MslKqMatmul {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        KqFmt::of(format).is_some_and(|f| f != KqFmt::F32)
    }

    fn prepare(&self, mut w: QWeight, device: &burn::tensor::Device) -> Result<QWeight> {
        if KqFmt::of(w.format).is_none() {
            return Err(Error::Unsupported(format!(
                "{}: {} does not handle {}",
                w.name,
                Self::ID,
                w.format.id()
            )));
        }
        w.device = Some(upload_weight_words(w.host.as_slice(), device));
        Ok(w)
    }

    fn matmul(&self, w: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        let mut v = run(&[w], x, ctx)?;
        v.pop()
            .ok_or_else(|| Error::Internal("qmatmul_msl_kq: no output".into()))
    }

    fn matmul_many_prepared(
        &self,
        ws: &[(&QWeight, Option<&Tensor<2>>)],
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Vec<Tensor<2>>> {
        let ws: Vec<&QWeight> = ws.iter().map(|(w, _)| *w).collect();
        run(&ws, x, ctx)
    }

    fn matmul_swiglu_prepared(
        &self,
        up: &QWeight,
        gate: &QWeight,
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Option<Tensor<2>>> {
        swiglu_gemv(up, gate, &x, ctx)
    }
}

register!(QMatmulRegistry, MslKqMatmul);

/// Plain f32 weights on the same MSL kernels (`KqFmt::F32`): f32 GEMV, half-staged matrix-unit
/// GEMM (llama.cpp's `kernel_mul_mm_f32_f32` precision class). The `F32` profile only, so
/// `TorchF32` keeps `qmatmul_dense` for its f32 weights. Its device words are the plain kernel's
/// (`upload_words`), so the GDN's fused gate GEMV still reads them.
#[derive(Debug)]
pub struct MslF32Matmul;

impl MslF32Matmul {
    pub const ID: &'static str = "qmatmul_msl_f32";

    /// Whether the kernels take the width of `x`: they read a row in groups of [`KqFmt::qk`]
    /// values. [`CubePlainQMatmul`] takes any width, on the same device words.
    fn whole_groups(x: &Tensor<2>) -> bool {
        x.dims()[1].is_multiple_of(KqFmt::F32.qk())
    }
}

impl Plugin for MslF32Matmul {
    fn id(&self) -> &'static str {
        Self::ID
    }
    fn description(&self) -> &'static str {
        "Metal MSL: plain F32 weights on the kq GEMV (f32) / matrix-unit GEMM (half staging)"
    }
}

impl KernelPlugin for MslF32Matmul {
    fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
        (ctx.caps.cubecl_kernels && ctx.caps.kind == konyok_backend::DeviceKind::Metal)
            .then_some(PRIORITY_CUBE_TUNED)
    }
    fn needs_cubecl(&self) -> bool {
        true
    }
    fn reproduces(&self, profile: NumericsProfile) -> bool {
        profile == NumericsProfile::F32
    }
}

impl QMatmulKernel for MslF32Matmul {
    fn supports(&self, format: &dyn QuantFormat) -> bool {
        KqFmt::of(format) == Some(KqFmt::F32)
    }

    fn prepare(&self, mut w: QWeight, device: &burn::tensor::Device) -> Result<QWeight> {
        if KqFmt::of(w.format) != Some(KqFmt::F32) {
            return Err(Error::Unsupported(format!(
                "{}: {} does not handle {}",
                w.name,
                Self::ID,
                w.format.id()
            )));
        }
        w.device = Some(upload_weight_words(w.host.as_slice(), device));
        Ok(w)
    }

    fn matmul(&self, w: &QWeight, x: Tensor<2>, ctx: &KernelCtx) -> Result<Tensor<2>> {
        if !Self::whole_groups(&x) {
            return CubePlainQMatmul.matmul(w, x, ctx);
        }
        let mut v = run(&[w], x, ctx)?;
        v.pop()
            .ok_or_else(|| Error::Internal("qmatmul_msl_f32: no output".into()))
    }

    fn matmul_many_prepared(
        &self,
        ws: &[(&QWeight, Option<&Tensor<2>>)],
        x: Tensor<2>,
        ctx: &KernelCtx,
    ) -> Result<Vec<Tensor<2>>> {
        if !Self::whole_groups(&x) {
            return CubePlainQMatmul.matmul_many_prepared(ws, x, ctx);
        }
        let ws: Vec<&QWeight> = ws.iter().map(|(w, _)| *w).collect();
        run(&ws, x, ctx)
    }
}

register!(QMatmulRegistry, MslF32Matmul);

struct Wt {
    words: CubeTensor,
    fmt: KqFmt,
    rows: usize,
    rb: usize,
}

/// The `#[cube]` GEMV format of `f`, `None` for the formats that stay on their hand kernels.
fn cube_gemv_format(f: KqFmt) -> Option<kq_gemv_cube::GemvFmt> {
    match f {
        KqFmt::Q8_0 => Some(kq_gemv_cube::GemvFmt::Q8_0),
        KqFmt::Q4K => Some(kq_gemv_cube::GemvFmt::Q4K),
        KqFmt::Q5K => Some(kq_gemv_cube::GemvFmt::Q5K),
        KqFmt::Q6K => Some(kq_gemv_cube::GemvFmt::Q6K),
        _ => None,
    }
}

/// `y_i = x · W_iᵀ` for every weight (each `[tokens, rows_i]`).
pub fn run(ws: &[&QWeight], x: Tensor<2>, ctx: &KernelCtx) -> Result<Vec<Tensor<2>>> {
    if !matches!(
        ctx.numerics,
        NumericsProfile::F32 | NumericsProfile::TorchF32
    ) {
        return Err(Error::Unsupported(format!(
            "{}: numerics {:?}",
            MslKqMatmul::ID,
            ctx.numerics
        )));
    }
    let [tokens, cols] = x.dims();
    let device = x.device();
    let mut wt = Vec::with_capacity(ws.len());
    for w in ws {
        let fmt = KqFmt::of(w.format).ok_or_else(|| {
            Error::Unsupported(format!(
                "{}: {} does not handle {}",
                w.name,
                MslKqMatmul::ID,
                w.format.id()
            ))
        })?;
        if w.cols != cols || cols == 0 || !cols.is_multiple_of(fmt.qk()) {
            return Err(Error::InvalidInput(format!(
                "{}: input has {cols} columns, weight {} x {} ({})",
                w.name,
                w.rows,
                w.cols,
                w.format.id()
            )));
        }
        let rb = row_bytes(w.format, cols)?;
        let need = rb
            .checked_mul(w.rows)
            .ok_or_else(|| Error::Format(format!("{}: size overflows", w.name)))?;
        if w.host.len() < need {
            return Err(Error::Format(format!(
                "{}: weight needs {need} bytes, have {}",
                w.name,
                w.host.len()
            )));
        }
        let words = match &w.device {
            Some(t) if t.device() == device => t.clone(),
            _ => upload_words(&w.host.as_slice()[..need], &device),
        };
        wt.push(Wt {
            words: into_contiguous(to_cube(words, &w.name)?),
            fmt,
            rows: w.rows,
            rb,
        });
    }
    if tokens == 0 || wt.iter().any(|w| w.rows == 0) {
        return Ok(ws
            .iter()
            .map(|w| Tensor::<2>::zeros([tokens, w.rows], &device))
            .collect());
    }
    let x = if x.dtype() == DType::F32 {
        x
    } else {
        x.cast(DType::F32)
    };
    let xt = into_contiguous(to_cube_f(x, "qmatmul_msl_kq")?);
    let client = xt.client.clone();
    if !tensor_ops::runs_msl(&client) {
        return Err(Error::Unsupported(format!(
            "{}: needs Metal with hand-written MSL",
            MslKqMatmul::ID
        )));
    }
    let shapes: Vec<burn::tensor::Shape> = wt.iter().map(|w| [tokens, w.rows].into()).collect();
    let mut outs =
        konyok_backend::kernel_outputs(client.clone(), xt.device.clone(), &shapes, DType::F32);
    if tokens <= GEMV_MAX_TOKENS {
        let cube_ok = kq_gemv_cube::plane_width(&client).is_some();
        let mut hand_w: Vec<Wt> = Vec::with_capacity(wt.len());
        let mut hand_o: Vec<CubeTensor> = Vec::with_capacity(wt.len());
        for (w, o) in wt.into_iter().zip(outs.iter_mut()) {
            match cube_gemv_format(w.fmt).filter(|f| cube_ok && kq_cube::gemv_on(f.cube_default()))
            {
                Some(f) => *o = kq_gemv_cube::gemv(f, &w.words, &xt, w.rows, cols, tokens)?,
                None => {
                    hand_w.push(w);
                    hand_o.push(o.clone());
                }
            }
        }
        for (ws, os) in hand_w.chunks(MAX_GROUPED).zip(hand_o.chunks(MAX_GROUPED)) {
            launch_gemv(&client, ws, &xt, os, cols, tokens)?;
        }
    } else {
        let mut hand: Vec<usize> = Vec::with_capacity(wt.len());
        for (i, w) in wt.iter().enumerate() {
            match (w.fmt == KqFmt::Q4K && kq_cube::on())
                .then(|| kq_cube::mma_for(&client, w.rows, cols))
                .flatten()
            {
                Some(mma) => outs[i] = kq_cube::gemm(mma, &w.words, &xt, w.rows, cols, tokens)?,
                None => hand.push(i),
            }
        }
        let wt: Vec<&Wt> = hand.iter().map(|&i| &wt[i]).collect();
        if !wt.is_empty() {
            let max_rows = wt.iter().map(|w| w.rows).max().unwrap_or(0);
            let mode = tensor_ops::mode_for_kq(max_rows, cols).unwrap_or(TopsMode::Half);
            let xp = prepare(&client, mode, &xt.handle, tokens, cols)?;
            let mut i = 0;
            while i < wt.len() {
                let tile = gemm_tile(wt[i].fmt, wt[i].rows, cols);
                let mut j = i + 1;
                while j < wt.len()
                    && j - i < MAX_GROUPED
                    && gemm_tile(wt[j].fmt, wt[j].rows, cols) == tile
                {
                    j += 1;
                }
                let os: Vec<CubeTensor> = hand[i..j].iter().map(|&q| outs[q].clone()).collect();
                launch_gemm(&client, &xp, tile, &wt[i..j], &os)?;
                i = j;
            }
        }
    }
    Ok(outs
        .into_iter()
        .map(Tensor::<2>::from_primitive::<CubeBackend>)
        .collect())
}

/// One Q4_K weight's prefill GEMM on raw buffers (tests, benches): `w` the weight words (row r
/// at byte `r·k/256·144`, from [`super::upload_words`]), `x` contiguous `[tokens, k]` f32;
/// returns `[tokens, rows]` f32. The hand-written MSL GEMM in `mode` (activations converted by
/// [`tensor_ops::prepare_x`], part of the call), or the `#[cube]` port where [`kq_cube::on`].
pub fn gemm_q4k_raw(
    client: &cubecl::client::Client,
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
    mode: TopsMode,
) -> Result<CubeTensor> {
    if k == 0 || !k.is_multiple_of(KqFmt::Q4K.qk()) || rows == 0 || tokens == 0 {
        return Err(Error::InvalidInput(format!(
            "Q4_K GEMM {rows} x {k}, {tokens} tokens"
        )));
    }
    if kq_cube::on()
        && let Some(mma) = kq_cube::mma_for(client, rows, k)
    {
        return kq_cube::gemm(mma, w, x, rows, k, tokens);
    }
    gemm_raw(client, KqFmt::Q4K, w, x, rows, k, tokens, mode)
}

/// One weight's hand-written MSL prefill GEMM on raw buffers, any [`KqFmt`] (benches): `w` the
/// weight words (row r at byte `r·k/qk·block_bytes`, from [`super::upload_words`]), `x`
/// contiguous `[tokens, k]` f32; returns `[tokens, rows]` f32 (activation conversion included).
#[allow(clippy::too_many_arguments)]
pub fn gemm_raw(
    client: &cubecl::client::Client,
    fmt: KqFmt,
    w: &CubeTensor,
    x: &CubeTensor,
    rows: usize,
    k: usize,
    tokens: usize,
    mode: TopsMode,
) -> Result<CubeTensor> {
    if k == 0 || !k.is_multiple_of(fmt.qk()) || rows == 0 || tokens == 0 {
        return Err(Error::InvalidInput(format!(
            "{fmt:?} GEMM {rows} x {k}, {tokens} tokens"
        )));
    }
    if !tensor_ops::runs_msl(client) {
        return Err(Error::Unsupported(
            "the hand-written k-quant GEMM needs Metal (MSL)".into(),
        ));
    }
    let out = konyok_backend::kernel_output(
        client.clone(),
        x.device.clone(),
        [tokens, rows].into(),
        DType::F32,
    );
    let xp = prepare(client, mode, &x.handle, tokens, k)?;
    let wt = Wt {
        words: w.clone(),
        fmt,
        rows,
        rb: k / fmt.qk() * fmt.block_bytes(),
    };
    launch_gemm(
        client,
        &xp,
        gemm_tile(fmt, rows, k),
        &[&wt],
        std::slice::from_ref(&out),
    )?;
    Ok(out)
}

/// Shared MSL: half loads, the k-quant scale/min unpacking and the 16-value dequantisers of the
/// GEMM's staging (bit-exact with `dequantize_row_*` up to the C compiler's contraction of
/// `d·q − m`).
pub(crate) const COMMON: &str = r#"
#include <metal_stdlib>
using namespace metal;
#define KQ_SH 64
#define KQ_Q8_LPB 2
static inline float kq_h(device const uchar* p) { return (float)as_type<half>(*(device const ushort*)p); }
static inline uchar2 kq_sm(int j, device const uchar* q) {
    return j < 4 ? uchar2(q[j] & 63, q[j + 4] & 63)
                 : uchar2((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}
static inline void dq16_q8(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 / 32) * 34;
    const float d = kq_h(b);
    device const char* q = (device const char*)(b + 2 + (k0 % 32));
    for (int i = 0; i < 16; i++) { v[i] = (float)q[i] * d; }
}
static inline void dq16_q4k(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 / 256) * 144;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uchar* q = b + 16 + 32 * (kb / 64) + (kb % 32);
    const int sh = (j & 1) * 4;
    for (int i = 0; i < 16; i++) { v[i] = d1 * (float)((q[i] >> sh) & 0xF) - m1; }
}
static inline void dq16_q5k(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 / 256) * 176;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uchar* q = b + 48 + 32 * (kb / 64) + (kb % 32);
    device const uchar* h = b + 16 + (kb % 32);
    const int sh = (j & 1) * 4;
    for (int i = 0; i < 16; i++) { v[i] = d1 * (float)(((q[i] >> sh) & 0xF) | (((h[i] >> j) & 1) << 4)) - m1; }
}
static inline void dq16_f32(device const uchar* w, int k0, thread float* v) {
    device const float4* p = (device const float4*)((device const float*)w + k0);
    for (int i = 0; i < 4; i++) { const float4 q = p[i]; v[4 * i] = q.x; v[4 * i + 1] = q.y; v[4 * i + 2] = q.z; v[4 * i + 3] = q.w; }
}
static inline void dq16_q6k(device const uchar* w, int k0, thread float* v) {
    device const uchar* b = w + (k0 / 256) * 210;
    const int kb = k0 % 256;
    const int n = kb / 128;
    const int qt = (kb % 128) / 32;
    const int l = kb % 32;
    device const uchar* ql = b + 64 * n + l + (qt & 1) * 32;
    device const uchar* qh = b + 128 + 32 * n + l;
    const int shl = (qt >> 1) * 4;
    const int shh = 2 * qt;
    const float ds = kq_h(b + 208) * (float)((device const char*)b)[192 + 8 * n + l / 16 + 2 * qt];
    for (int i = 0; i < 16; i++) { v[i] = ds * (float)((int)(((ql[i] >> shl) & 0xF) | (((qh[i] >> shh) & 3) << 4)) - 32); }
}
"#;
/// The GEMM staging's vectorised dequantisers (`KONYOK_KQ_STAGE=1`, the default): the same 16 values
/// and the same float expressions as `dq16_*`, but word loads (Q4_K / Q5_K: 4-byte, their blocks
/// are 16-byte multiples; Q8_0 / Q6_K: 2-byte, their blocks are even) and the nibble / 6-bit
/// extraction four values at a time, written to threadgroup memory as half4.
const STAGE16: &str = r#"
static inline uint kq_u32(device const ushort* p) { return (uint)p[0] | ((uint)p[1] << 16); }
static inline void st16_q8(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 32) * 34;
    const float d = kq_h(b);
    device const ushort* q = (device const ushort*)(b + 2 + (k0 % 32));
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const char4 c = as_type<char4>(kq_u32(q + 2 * i));
        *(threadgroup half4*)(dst + 4 * i) = half4(float4(c) * d);
    }
}
static inline void st16_q4k(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 256) * 144;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uint* q = (device const uint*)(b + 16 + 32 * (kb / 64) + (kb % 32));
    const uint sh = (j & 1) * 4;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uchar4 u = as_type<uchar4>((q[i] >> sh) & 0x0F0F0F0Fu);
        *(threadgroup half4*)(dst + 4 * i) = half4(d1 * float4(u) - m1);
    }
}
static inline void st16_q5k(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 256) * 176;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uint* q = (device const uint*)(b + 48 + 32 * (kb / 64) + (kb % 32));
    device const uint* h = (device const uint*)(b + 16 + (kb % 32));
    const uint sh = (j & 1) * 4;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uchar4 u = as_type<uchar4>(((q[i] >> sh) & 0x0F0F0F0Fu) | (((h[i] >> (uint)j) & 0x01010101u) << 4));
        *(threadgroup half4*)(dst + 4 * i) = half4(d1 * float4(u) - m1);
    }
}
static inline void st16_q6k(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 256) * 210;
    const int kb = k0 % 256;
    const int n = kb / 128;
    const int qt = (kb % 128) / 32;
    const int l = kb % 32;
    device const ushort* ql = (device const ushort*)(b + 64 * n + l + (qt & 1) * 32);
    device const ushort* qh = (device const ushort*)(b + 128 + 32 * n + l);
    const uint shl = (qt >> 1) * 4;
    const uint shh = 2 * qt;
    const float ds = kq_h(b + 208) * (float)((device const char*)b)[192 + 8 * n + l / 16 + 2 * qt];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint v = ((kq_u32(ql + 2 * i) >> shl) & 0x0F0F0F0Fu) | (((kq_u32(qh + 2 * i) >> shh) & 0x03030303u) << 4);
        *(threadgroup half4*)(dst + 4 * i) = half4(ds * (float4(as_type<uchar4>(v)) - 32.0f));
    }
}
struct KqRaw { uint q[4]; uint h[4]; ushort d; ushort m; uchar s0; uchar s1; uchar s2; };
static inline void ld_q8(device const uchar* w, int k0, thread KqRaw& r) {
    device const uchar* b = w + (k0 / 32) * 34;
    r.d = *(device const ushort*)b;
    device const ushort* q = (device const ushort*)(b + 2 + (k0 % 32));
    #pragma unroll
    for (int i = 0; i < 4; i++) { r.q[i] = kq_u32(q + 2 * i); }
}
static inline void dc_q8(thread const KqRaw& r, int k0, threadgroup half* dst) {
    const float d = (float)as_type<half>(r.d);
    #pragma unroll
    for (int i = 0; i < 4; i++) { *(threadgroup half4*)(dst + 4 * i) = half4(float4(as_type<char4>(r.q[i])) * d); }
}
static inline void ld_q4k(device const uchar* w, int k0, thread KqRaw& r) {
    device const uchar* b = w + (k0 / 256) * 144;
    const int kb = k0 % 256;
    const int j = kb / 32;
    r.d = ((device const ushort*)b)[0];
    r.m = ((device const ushort*)b)[1];
    r.s0 = b[4 + j];
    r.s1 = b[8 + j];
    r.s2 = b[4 + (j & 3)];
    device const uint* q = (device const uint*)(b + 16 + 32 * (kb / 64) + (kb % 32));
    #pragma unroll
    for (int i = 0; i < 4; i++) { r.q[i] = q[i]; }
}
static inline void dc_q4k(thread const KqRaw& r, int k0, threadgroup half* dst) {
    const int j = (k0 % 256) / 32;
    const uchar2 sm = j < 4 ? uchar2(r.s0 & 63, r.s1 & 63)
                            : uchar2((r.s1 & 0xF) | ((r.s2 >> 6) << 4), (r.s1 >> 4) | ((r.s0 >> 6) << 4));
    const float d1 = (float)as_type<half>(r.d) * (float)sm.x;
    const float m1 = (float)as_type<half>(r.m) * (float)sm.y;
    const uint sh = (j & 1) * 4;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uchar4 u = as_type<uchar4>((r.q[i] >> sh) & 0x0F0F0F0Fu);
        *(threadgroup half4*)(dst + 4 * i) = half4(d1 * float4(u) - m1);
    }
}
static inline void ld_q5k(device const uchar* w, int k0, thread KqRaw& r) {
    device const uchar* b = w + (k0 / 256) * 176;
    const int kb = k0 % 256;
    const int j = kb / 32;
    r.d = ((device const ushort*)b)[0];
    r.m = ((device const ushort*)b)[1];
    r.s0 = b[4 + j];
    r.s1 = b[8 + j];
    r.s2 = b[4 + (j & 3)];
    device const uint* q = (device const uint*)(b + 48 + 32 * (kb / 64) + (kb % 32));
    device const uint* h = (device const uint*)(b + 16 + (kb % 32));
    #pragma unroll
    for (int i = 0; i < 4; i++) { r.q[i] = q[i]; r.h[i] = h[i]; }
}
static inline void dc_q5k(thread const KqRaw& r, int k0, threadgroup half* dst) {
    const int j = (k0 % 256) / 32;
    const uchar2 sm = j < 4 ? uchar2(r.s0 & 63, r.s1 & 63)
                            : uchar2((r.s1 & 0xF) | ((r.s2 >> 6) << 4), (r.s1 >> 4) | ((r.s0 >> 6) << 4));
    const float d1 = (float)as_type<half>(r.d) * (float)sm.x;
    const float m1 = (float)as_type<half>(r.m) * (float)sm.y;
    const uint sh = (j & 1) * 4;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uchar4 u = as_type<uchar4>(((r.q[i] >> sh) & 0x0F0F0F0Fu) | (((r.h[i] >> (uint)j) & 0x01010101u) << 4));
        *(threadgroup half4*)(dst + 4 * i) = half4(d1 * float4(u) - m1);
    }
}
static inline void ld_q6k(device const uchar* w, int k0, thread KqRaw& r) {
    device const uchar* b = w + (k0 / 256) * 210;
    const int kb = k0 % 256;
    const int n = kb / 128;
    const int qt = (kb % 128) / 32;
    const int l = kb % 32;
    device const ushort* ql = (device const ushort*)(b + 64 * n + l + (qt & 1) * 32);
    device const ushort* qh = (device const ushort*)(b + 128 + 32 * n + l);
    r.d = *(device const ushort*)(b + 208);
    r.s0 = b[192 + 8 * n + l / 16 + 2 * qt];
    #pragma unroll
    for (int i = 0; i < 4; i++) { r.q[i] = kq_u32(ql + 2 * i); r.h[i] = kq_u32(qh + 2 * i); }
}
static inline void dc_q6k(thread const KqRaw& r, int k0, threadgroup half* dst) {
    const int qt = (k0 % 128) / 32;
    const uint shl = (qt >> 1) * 4;
    const uint shh = 2 * qt;
    const float ds = (float)as_type<half>(r.d) * (float)as_type<char>(r.s0);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint v = ((r.q[i] >> shl) & 0x0F0F0F0Fu) | (((r.h[i] >> shh) & 0x03030303u) << 4);
        *(threadgroup half4*)(dst + 4 * i) = half4(ds * (float4(as_type<uchar4>(v)) - 32.0f));
    }
}
static inline void st32_q8(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 32) * 34;
    const float d = kq_h(b);
    device const ushort* q = (device const ushort*)(b + 2);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const char4 c = as_type<char4>(kq_u32(q + 2 * i));
        *(threadgroup half4*)(dst + 4 * i) = half4(float4(c) * d);
    }
}
static inline void st32_q4k(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 256) * 144;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uint* q = (device const uint*)(b + 16 + 32 * (kb / 64));
    const uint sh = (j & 1) * 4;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const uchar4 u = as_type<uchar4>((q[i] >> sh) & 0x0F0F0F0Fu);
        *(threadgroup half4*)(dst + 4 * i) = half4(d1 * float4(u) - m1);
    }
}
static inline void st32_q5k(device const uchar* w, int k0, threadgroup half* dst) {
    device const uchar* b = w + (k0 / 256) * 176;
    const int kb = k0 % 256;
    const int j = kb / 32;
    const uchar2 sm = kq_sm(j, b + 4);
    const float d1 = kq_h(b) * (float)sm.x;
    const float m1 = kq_h(b + 2) * (float)sm.y;
    device const uint* q = (device const uint*)(b + 48 + 32 * (kb / 64));
    device const uint* h = (device const uint*)(b + 16);
    const uint sh = (j & 1) * 4;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const uchar4 u = as_type<uchar4>(((q[i] >> sh) & 0x0F0F0F0Fu) | (((h[i] >> (uint)j) & 0x01010101u) << 4));
        *(threadgroup half4*)(dst + 4 * i) = half4(d1 * float4(u) - m1);
    }
}
static inline void st32_q6k(device const uchar* w, int k0, threadgroup half* dst) {
    st16_q6k(w, k0, dst);
    st16_q6k(w, k0 + 16, dst + 16);
}
"#;
/// `KONYOK_KQ_STAGE`: 4 (default) the pipelined staging (the next step's weight loads in flight
/// during this step's matmul), 1 the vectorised staging, 0 the scalar `dq16_*` one, 2 a
/// diagnostic that stages a constant instead of the weights (wrong results: the GEMM's
/// matrix-unit bound), 3 the vectorised staging 32 values per thread.
fn stage_mode() -> u8 {
    knobs::kq::get().stage as u8
}
fn stage_vec() -> bool {
    stage_mode() != 0
}
/// The per-format GEMV bodies: `NR` rows from `r0` (clamped to `rows − 1` for reads, written only
/// below `rows`) of the weight `w` (row r at byte r·rb), activations `y` (K f32), output `out`.
/// Emitted as [`KQ_GEMV_Q8`] + [`GEMV_SHARED`] + [`KQ_MV_F32`] + [`GEMV_SHARED_TAIL`]; the two
/// shared parts are the same text `super::kq_gemv_dsk`'s prelude emits after its own mv_q8 head.
const KQ_GEMV_Q8: &str = r#"
#ifndef KQ_Q8V
#define KQ_Q8V 0
#endif
#ifndef KQ_Q8U2
#define KQ_Q8U2 0
#endif
template<int NR>
static inline void mv_q8(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) {
    const short ix = tiisg / 4;
    const short il = tiisg % 4;
    const int nb = K / 32;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
#if KQ_Q8U2
    int ib = ix;
    for (; ib + 8 < nb; ib += 16) {
        device const float4* ya = (device const float4*)(y + ib * 32 + il * 8);
        device const float4* yc = (device const float4*)(y + (ib + 8) * 32 + il * 8);
        const float4 a0 = ya[0], a1 = ya[1], c0 = yc[0], c1 = yc[1];
        uint qa[NR][2];
        uint qc[NR][2];
        ushort da[NR];
        ushort dc[NR];
        for (short r = 0; r < NR; r++) {
            device const uchar* ba = rp[r] + ib * 34;
            device const uchar* bc = ba + 8 * 34;
            device const ushort* pa = (device const ushort*)(ba + 2 + il * 8);
            device const ushort* pc = (device const ushort*)(bc + 2 + il * 8);
            qa[r][0] = (uint)pa[0] | ((uint)pa[1] << 16); qa[r][1] = (uint)pa[2] | ((uint)pa[3] << 16);
            qc[r][0] = (uint)pc[0] | ((uint)pc[1] << 16); qc[r][1] = (uint)pc[2] | ((uint)pc[3] << 16);
            da[r] = *(device const ushort*)ba;
            dc[r] = *(device const ushort*)bc;
        }
        const float ya8[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
        const float yc8[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
        for (short r = 0; r < NR; r++) {
            const char4 x0 = as_type<char4>(qa[r][0]), x1 = as_type<char4>(qa[r][1]);
            const char qs[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
            float sumq = 0.f;
            for (short i = 0; i < 8; i++) { sumq += (float)qs[i] * ya8[i]; }
            sumf[r] += sumq * (float)as_type<half>(da[r]);
            const char4 z0 = as_type<char4>(qc[r][0]), z1 = as_type<char4>(qc[r][1]);
            const char qt[8] = { z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w };
            float sumt = 0.f;
            for (short i = 0; i < 8; i++) { sumt += (float)qt[i] * yc8[i]; }
            sumf[r] += sumt * (float)as_type<half>(dc[r]);
        }
    }
    for (; ib < nb; ib += 8) {
#else
    for (int ib = ix; ib < nb; ib += 8) {
#endif
        float yl[8];
        device const float4* yb = (device const float4*)(y + ib * 32 + il * 8);
        const float4 y0 = yb[0];
        const float4 y1 = yb[1];
        yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
        yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + ib * 34;
#if KQ_Q8V
            device const ushort* q2 = (device const ushort*)(blk + 2 + il * 8);
            const char4 c0 = as_type<char4>((uint)q2[0] | ((uint)q2[1] << 16));
            const char4 c1 = as_type<char4>((uint)q2[2] | ((uint)q2[3] << 16));
            const char qs[8] = { c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w };
#else
            device const char* qs = (device const char*)(blk + 2) + il * 8;
#endif"#;
/// The first GEMV bodies shared verbatim with `super::kq_gemv_dsk`: mv_q8's tail (after its
/// KQ_Q8V load switch), mv_q4k, mv_q5k, kq_ld4 and the `template<int NR>` line the next body
/// hangs on. Ends without a trailing newline: the part after it opens with one.
pub(crate) const GEMV_SHARED: &str = r#"
            float sumq = 0.f;
            for (short i = 0; i < 8; i++) { sumq += (float)qs[i] * yl[i]; }
            sumf[r] += sumq * kq_h(blk);
        }
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
template<int NR>
static inline void mv_q4k(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) {
    constexpr ushort kmask1 = 0x3f3f;
    constexpr ushort kmask2 = 0x0f0f;
    constexpr ushort kmask3 = 0xc0c0;
    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int nb = K / 256;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float yl[16];
    float yh[16];
    float sumf[NR] = { 0.f };
    device const float* y4 = y + ix * 256 + 64 * iq + 8 * ir;
    ushort sc16[4];
    thread const uchar* sc8 = (thread const uchar*)sc16;
    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = { 0.f, 0.f, 0.f, 0.f };
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];   sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];  sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + (ulong)ib * 144;
            device const ushort* sc = (device const ushort*)(blk + 4) + iq;
            device const ushort* q1 = (device const ushort*)(blk + 16) + 16 * iq + 4 * ir;
            device const half* dh = (device const half*)blk;
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            device const ushort* q2 = q1 + 32;
            float4 acc1 = { 0.f, 0.f, 0.f, 0.f };
            float4 acc2 = { 0.f, 0.f, 0.f, 0.f };
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }
            sumf[r] += (float)dh[0] * ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                                       (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                                       (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                                       (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                       (float)dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        y4 += 4 * 256;
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
template<int NR>
static inline void mv_q5k(device const uchar* w, ulong rb, int rows, int r0, device const float* yy, int K, ushort tiisg, thread float* res) {
    constexpr ushort kmask1 = 0x3f3f;
    constexpr ushort kmask2 = 0x0f0f;
    constexpr ushort kmask3 = 0xc0c0;
    const short tid = tiisg / 4;
    const short ix = tiisg % 4;
    const short iq = tid / 4;
    const short ir = tid % 4;
    const short l0 = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;
    const uchar hm1 = 1u << (2 * iq);
    const uchar hm2 = hm1 << 1;
    const uchar hm3 = hm1 << 4;
    const uchar hm4 = hm2 << 4;
    const int nb = K / 256;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
    float yl[16];
    float yh[16];
    ushort sc16[4];
    thread const uchar* sc8 = (thread const uchar*)sc16;
    device const float* y1 = yy + ix * 256 + y_offset;
    for (int i = ix; i < nb; i += 4) {
        device const float* y2 = y1 + 128;
        float4 sumy = { 0.f, 0.f, 0.f, 0.f };
        for (short l = 0; l < 8; ++l) {
            yl[l + 0] = y1[l + 0];  sumy[0] += yl[l + 0];
            yl[l + 8] = y1[l + 32]; sumy[1] += yl[l + 8];
            yh[l + 0] = y2[l + 0];  sumy[2] += yh[l + 0];
            yh[l + 8] = y2[l + 32]; sumy[3] += yh[l + 8];
        }
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + (ulong)i * 176;
            device const uchar* q1 = blk + 48 + q_offset;
            device const uchar* qh = blk + 16 + l0;
            device const half* dh = (device const half*)blk;
            device const ushort* a = (device const ushort*)(blk + 4) + iq;
            device const uchar* q2 = q1 + 64;
            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
            float4 acc1 = { 0.f, 0.f, 0.f, 0.f };
            float4 acc2 = { 0.f, 0.f, 0.f, 0.f };
            for (short l = 0; l < 8; ++l) {
                const uchar h = qh[l];
                acc1[0] += yl[l + 0] * (q1[l] & 0x0F);
                acc1[1] += yl[l + 8] * (q1[l] & 0xF0);
                acc1[2] += yh[l + 0] * (q2[l] & 0x0F);
                acc1[3] += yh[l + 8] * (q2[l] & 0xF0);
                acc2[0] += h & hm1 ? yl[l + 0] : 0.f;
                acc2[1] += h & hm2 ? yl[l + 8] : 0.f;
                acc2[2] += h & hm3 ? yh[l + 0] : 0.f;
                acc2[3] += h & hm4 ? yh[l + 8] : 0.f;
            }
            sumf[r] += (float)dh[0] * (sc8[0] * (acc1[0] + 16.f * acc2[0]) +
                                       sc8[1] * (acc1[1] / 16.f + 16.f * acc2[1]) +
                                       sc8[4] * (acc1[2] + 16.f * acc2[2]) +
                                       sc8[5] * (acc1[3] / 16.f + 16.f * acc2[3])) -
                       (float)dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        y1 += 4 * 256;
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
static inline uint kq_ld4(device const uchar* p) {
    device const ushort* s = (device const ushort*)p;
    return (uint)s[0] | ((uint)s[1] << 16);
}
template<int NR>"#;
/// mv_f32: the plain f32 rows (no quantisation) of the GEMV, and the `template<int NR>` line
/// mv_q6k hangs on.
const KQ_MV_F32: &str = r#"
static inline void mv_f32(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) {
    device const float4* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = (device const float4*)(w + (ulong)min(r0 + r, rows - 1) * rb); }
    float sumf[NR] = { 0.f };
    device const float4* y4 = (device const float4*)y;
    const int n4 = K / 4;
    for (int i = tiisg; i < n4; i += 32) {
        const float4 yv = y4[i];
        for (short r = 0; r < NR; r++) { sumf[r] += dot(rp[r][i], yv); }
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
template<int NR>"#;
/// The last GEMV bodies shared verbatim with `super::kq_gemv_dsk`: mv_q6k, mv_q3k, mv_q8_ksl and
/// mv_q8_ks — the bodies after [`KQ_MV_F32`].
pub(crate) const GEMV_SHARED_TAIL: &str = r#"
static inline void mv_q6k(device const uchar* w, ulong rb, int rows, int r0, device const float* yy, int K, ushort tiisg, thread float* res) {
    const short ix = tiisg % 4;
    const short tid = tiisg / 4;
    const short ip = tid / 4;
    const short il = tid % 4;
    const short l0 = 8 * il;
    const short is = 8 * ip + il / 2;
    const short y_offset = 128 * ip + l0;
    const short q_offset_l = 64 * ip + l0;
    const short q_offset_h = 128 + 32 * ip + l0;
    const int nb = K / 256;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
    for (int i = ix; i < nb; i += 4) {
        device const float4* y = (device const float4*)(yy + i * 256 + y_offset);
        const float4 ya0 = y[0], ya1 = y[1];
        const float4 yb0 = y[8], yb1 = y[9];
        const float4 yc0 = y[16], yc1 = y[17];
        const float4 yd0 = y[24], yd1 = y[25];
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + (ulong)i * 210;
            const uchar4 q1a = as_type<uchar4>(kq_ld4(blk + q_offset_l));
            const uchar4 q1b = as_type<uchar4>(kq_ld4(blk + q_offset_l + 4));
            const uchar4 q2a = as_type<uchar4>(kq_ld4(blk + q_offset_l + 32));
            const uchar4 q2b = as_type<uchar4>(kq_ld4(blk + q_offset_l + 36));
            const uchar4 qha = as_type<uchar4>(kq_ld4(blk + q_offset_h));
            const uchar4 qhb = as_type<uchar4>(kq_ld4(blk + q_offset_h + 4));
            device const char* sc = (device const char*)(blk + 192) + is;
            const float d = kq_h(blk + 208);
            const float s0 = dot(ya0, float4(char4((q1a & 0xF) | ((qha & 0x03) << 4)) - 32)) + dot(ya1, float4(char4((q1b & 0xF) | ((qhb & 0x03) << 4)) - 32));
            const float s1 = dot(yb0, float4(char4((q2a & 0xF) | ((qha & 0x0C) << 2)) - 32)) + dot(yb1, float4(char4((q2b & 0xF) | ((qhb & 0x0C) << 2)) - 32));
            const float s2 = dot(yc0, float4(char4((q1a >> 4) | (qha & 0x30)) - 32)) + dot(yc1, float4(char4((q1b >> 4) | (qhb & 0x30)) - 32));
            const float s3 = dot(yd0, float4(char4((q2a >> 4) | ((qha & 0xC0) >> 2)) - 32)) + dot(yd1, float4(char4((q2b >> 4) | ((qhb & 0xC0) >> 2)) - 32));
            sumf[r] += d * (s0 * sc[0] + s1 * sc[2] + s2 * sc[4] + s3 * sc[6]);
        }
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
template<int NR>
static inline void mv_q3k(device const uchar* w, ulong rb, int rows, int r0, device const float* yy, int K, ushort tiisg, thread float* res) {
    const int nb = K / 256;
    const short tid = tiisg / 4;
    const short ix = tiisg % 4;
    const short ip = tid / 4;
    const short il = 2 * ((tid % 4) / 2);
    const short ir = tid % 2;
    const short l0 = 8 * ir;
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},
                           {0x0004, 0x0400, 0x0008, 0x0800},
                           {0x0010, 0x1000, 0x0020, 0x2000},
                           {0x0040, 0x4000, 0x0080, 0x8000}};
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};
    const ushort4 hm = mm[2 * ip + il / 2];
    const short shift = 2 * il;
    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;
    const ushort s_shift1 = 4 * ip;
    const ushort s_shift2 = s_shift1 + il;
    const short q_offset = 32 * ip + l0;
    const short y_offset = 128 * ip + 32 * il + l0;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    device const float* y1 = yy + ix * 256 + y_offset;
    float yl[32];
    uint scales32, aux32;
    thread ushort* scales16 = (thread ushort*)&scales32;
    thread const char* scales = (thread const char*)&scales32;
    float sumf1[NR] = { 0.f };
    float sumf2[NR] = { 0.f };
    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l + 0] = y1[l + 0];
            yl[l + 8] = y1[l + 16];
            yl[l + 16] = y1[l + 32];
            yl[l + 24] = y1[l + 48];
        }
        for (short r = 0; r < NR; ++r) {
            device const uchar* blk = rp[r] + (ulong)i * 110;
            device const ushort* q = (device const ushort*)(blk + 32 + q_offset);
            device const ushort* h = (device const ushort*)(blk + l0);
            device const ushort* a = (device const ushort*)(blk + 96);
            const float d_all = (float)*(device const half*)(blk + 108);
            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il + 0];
            scales16[1] = a[il + 1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;
            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int qs = q[l / 2];
                s1 += yl[l + 0] * (qs & qm[il / 2][0]);
                s2 += yl[l + 1] * (qs & qm[il / 2][1]);
                s3 += ((h[l / 2] & hm[0]) ? 0.f : yl[l + 0]) + ((h[l / 2] & hm[1]) ? 0.f : yl[l + 1]);
                s4 += yl[l + 16] * (qs & qm[il / 2][2]);
                s5 += yl[l + 17] * (qs & qm[il / 2][3]);
                s6 += ((h[l / 2] & hm[2]) ? 0.f : yl[l + 16]) + ((h[l / 2] & hm[3]) ? 0.f : yl[l + 17]);
            }
            float d1 = d_all * (s1 + 1.f / 256.f * s2 - s3 * v1);
            float d2 = d_all * (s4 + 1.f / 256.f * s5 - s6 * v2);
            sumf1[r] += d1 * (scales[0] - 32);
            sumf2[r] += d2 * (scales[2] - 32);
            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int qs = q[l / 2 + 8];
                s1 += yl[l + 8] * (qs & qm[il / 2][0]);
                s2 += yl[l + 9] * (qs & qm[il / 2][1]);
                s3 += ((h[l / 2 + 8] & hm[0]) ? 0.f : yl[l + 8]) + ((h[l / 2 + 8] & hm[1]) ? 0.f : yl[l + 9]);
                s4 += yl[l + 24] * (qs & qm[il / 2][2]);
                s5 += yl[l + 25] * (qs & qm[il / 2][3]);
                s6 += ((h[l / 2 + 8] & hm[2]) ? 0.f : yl[l + 24]) + ((h[l / 2 + 8] & hm[3]) ? 0.f : yl[l + 25]);
            }
            d1 = d_all * (s1 + 1.f / 256.f * s2 - s3 * v1);
            d2 = d_all * (s4 + 1.f / 256.f * s5 - s6 * v2);
            sumf1[r] += d1 * (scales[1] - 32);
            sumf2[r] += d2 * (scales[3] - 32);
        }
        y1 += 4 * 256;
    }
    for (short r = 0; r < NR; ++r) {
        res[r] = simd_sum((sumf1[r] + 0.25f * sumf2[r]) / (float)(1 << shift));
    }
}
template<int NR, int NSG, int LPB>
static inline void mv_q8_ksl(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, ushort sgitg, threadgroup float* sh, thread float* res) {
    constexpr short NQ = 32 / LPB;
    constexpr short BPS = 32 / LPB;
    const short ix = tiisg / LPB;
    const short il = tiisg % LPB;
    const int nb = K / 32;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
    for (int ib = sgitg * BPS + ix; ib < nb; ib += NSG * BPS) {
        device const float4* yb = (device const float4*)(y + ib * 32 + il * NQ);
        float4 yl[NQ / 4];
        for (short j = 0; j < NQ / 4; j++) { yl[j] = yb[j]; }
        for (short r = 0; r < NR; r++) {
            device const uchar* blk = rp[r] + ib * 34;
            device const ushort* qs = (device const ushort*)(blk + 2 + il * NQ);
            float sumq = 0.f;
            for (short j = 0; j < NQ / 4; j++) {
                const char4 q = as_type<char4>((uint)qs[2 * j] | ((uint)qs[2 * j + 1] << 16));
                sumq += dot(yl[j], float4(q));
            }
            sumf[r] += sumq * kq_h(blk);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short r = 0; r < NR; r++) {
        const float s = simd_sum(sumf[r]);
        if (tiisg == 0) { sh[r * NSG + sgitg] = s; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short r = 0; r < NR; r++) {
        float t = 0.f;
        for (short g = 0; g < NSG; g++) { t += sh[r * NSG + g]; }
        res[r] = t;
    }
}
template<int NR, int NSG>
static inline void mv_q8_ks(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, ushort sgitg, threadgroup float* sh, thread float* res) {
    mv_q8_ksl<NR, NSG, KQ_Q8_LPB>(w, rb, rows, r0, y, K, tiisg, sgitg, sh, res);
}
"#;
/// The generic formats' 8-value group decoders: `g8_<tag>(row, c, g, v)` writes the integer
/// levels of values `32·c + 8·g ..+8` of the row (signs applied) to `v` and returns `(s, m)` with
/// value = `s·v − m`, the arithmetic of ggml's `dequantize_row_*` (tables from `ggml-common.h`,
/// [`crate::ggml_tables::MSL`]). The GEMV and the GEMM staging are built on them ([`gen_src`]).
pub(crate) const GEN_SRC: &str = r#"
static inline uint kq_u16(device const uchar* p) { return (uint)p[0] | ((uint)p[1] << 8); }
static inline uint kq_u32(device const uchar* p) { return kq_u16(p) | (kq_u16(p + 2) << 16); }
static inline float kq_e8m0_half(uchar x) { return as_type<float>(x < 2 ? (0x00200000u << x) : ((uint)(x - 1) << 23)); }
static inline float2 g8_q2k(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + (c / 8) * 84;
    const int cc = c % 8, n = cc / 4, j = cc % 4, hf = g / 2;
    const uchar sc = b[2 * cc + hf];
    device const uchar* q = b + 16 + 32 * n + 16 * hf + 8 * (g % 2);
    for (int i = 0; i < 8; i++) { v[i] = (float)((q[i] >> (2 * j)) & 3); }
    return float2(kq_h(b + 80) * (float)(sc & 0xF), kq_h(b + 82) * (float)(sc >> 4));
}
static inline float2 g8_q3k(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + (c / 8) * 110;
    const int cc = c % 8, n = cc / 4, j = cc % 4, hf = g / 2;
    const int l0 = 16 * hf + 8 * (g % 2);
    const uchar m = (uchar)(1u << (4 * n + j));
    for (int i = 0; i < 8; i++) {
        const int l = l0 + i;
        v[i] = (float)((int)((b[32 + 32 * n + l] >> (2 * j)) & 3) - ((b[l] & m) ? 0 : 4));
    }
    const int is = 2 * cc + hf;
    const int lo = is < 8 ? (b[96 + is] & 0xF) : (b[96 + is - 8] >> 4);
    const int hi = (b[104 + is % 4] >> (2 * (is / 4))) & 3;
    return float2(kq_h(b + 108) * (float)((lo | (hi << 4)) - 32), 0.0f);
}
static inline float2 g8_iq2xxs(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + (c / 8) * 66;
    device const uchar* q = b + 2 + 8 * (c % 8);
    const uint aux = kq_u32(q + 4);
    const ulong grid = iq2xxs_grid[q[g]];
    const uchar signs = ksigns_iq2xs[(aux >> (7 * g)) & 127];
    for (int i = 0; i < 8; i++) { v[i] = (float)((grid >> (8 * i)) & 0xFF) * ((signs >> i) & 1 ? -1.0f : 1.0f); }
    return float2(kq_h(b) * (0.5f + (float)(aux >> 28)) * 0.25f, 0.0f);
}
static inline float2 g8_iq2xs(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + (c / 8) * 74;
    const int ib = c % 8;
    const uint q = kq_u16(b + 2 + 2 * (4 * ib + g));
    const ulong grid = iq2xs_grid[q & 511];
    const uchar signs = ksigns_iq2xs[q >> 9];
    for (int i = 0; i < 8; i++) { v[i] = (float)((grid >> (8 * i)) & 0xFF) * ((signs >> i) & 1 ? -1.0f : 1.0f); }
    const uchar sc = b[66 + ib];
    return float2(kq_h(b) * (0.5f + (float)(g < 2 ? (sc & 0xF) : (sc >> 4))) * 0.25f, 0.0f);
}
static inline float2 g8_iq2s(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + (c / 8) * 82;
    const int ib = c % 8;
    const uint idx = (uint)b[2 + 4 * ib + g] | (((uint)b[66 + ib] << (8 - 2 * g)) & 0x300);
    const ulong grid = iq2s_grid[idx];
    const uchar signs = b[34 + 4 * ib + g];
    for (int i = 0; i < 8; i++) { v[i] = (float)((grid >> (8 * i)) & 0xFF) * ((signs >> i) & 1 ? -1.0f : 1.0f); }
    const uchar sc = b[74 + ib];
    return float2(kq_h(b) * (0.5f + (float)(g < 2 ? (sc & 0xF) : (sc >> 4))) * 0.25f, 0.0f);
}
static inline float2 g8_iq3xxs(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + (c / 8) * 98;
    const int ib = c % 8;
    const uint aux = kq_u32(b + 66 + 4 * ib);
    device const uchar* qs = b + 2 + 8 * ib;
    const uint g1 = iq3xxs_grid[qs[2 * g]];
    const uint g2 = iq3xxs_grid[qs[2 * g + 1]];
    const uchar signs = ksigns_iq2xs[(aux >> (7 * g)) & 127];
    for (int i = 0; i < 4; i++) {
        v[i] = (float)((g1 >> (8 * i)) & 0xFF) * ((signs >> i) & 1 ? -1.0f : 1.0f);
        v[i + 4] = (float)((g2 >> (8 * i)) & 0xFF) * ((signs >> (i + 4)) & 1 ? -1.0f : 1.0f);
    }
    return float2(kq_h(b) * (0.5f + (float)(aux >> 28)) * 0.5f, 0.0f);
}
static inline float2 g8_iq3s(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + (c / 8) * 110;
    const int ib = c % 8;
    device const uchar* qs = b + 2 + 8 * ib;
    const uint qh = b[66 + ib];
    const uint g1 = iq3s_grid[(uint)qs[2 * g] | ((qh << (8 - 2 * g)) & 256)];
    const uint g2 = iq3s_grid[(uint)qs[2 * g + 1] | ((qh << (7 - 2 * g)) & 256)];
    const uchar signs = b[74 + 4 * ib + g];
    for (int i = 0; i < 4; i++) {
        v[i] = (float)((g1 >> (8 * i)) & 0xFF) * ((signs >> i) & 1 ? -1.0f : 1.0f);
        v[i + 4] = (float)((g2 >> (8 * i)) & 0xFF) * ((signs >> (i + 4)) & 1 ? -1.0f : 1.0f);
    }
    const int sc = (b[106 + ib / 2] >> (4 * (ib % 2))) & 0xF;
    return float2(kq_h(b) * (float)(1 + 2 * sc), 0.0f);
}
static inline void kq_nib8(device const uchar* qs, int g, constant char* tab, thread float* v) {
    device const uchar* q = qs + 8 * (g % 2);
    const int sh = (g / 2) * 4;
    for (int i = 0; i < 8; i++) { v[i] = (float)tab[(q[i] >> sh) & 0xF]; }
}
static inline float2 g8_iq4xs(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + (c / 8) * 136;
    const int ib = c % 8;
    kq_nib8(b + 8 + 16 * ib, g, kvalues_iq4nl, v);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((kq_u16(b + 2) >> (2 * ib)) & 3) << 4);
    return float2(kq_h(b) * (float)(ls - 32), 0.0f);
}
static inline float2 g8_iq4nl(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + c * 18;
    kq_nib8(b + 2, g, kvalues_iq4nl, v);
    return float2(kq_h(b), 0.0f);
}
static inline float2 g8_mxfp4(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + c * 17;
    kq_nib8(b + 1, g, kvalues_fp4, v);
    return float2(kq_e8m0_half(b[0]), 0.0f);
}
static inline float2 g8_q40(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + c * 18;
    device const uchar* q = b + 2 + 8 * (g % 2);
    const int sh = (g / 2) * 4;
    for (int i = 0; i < 8; i++) { v[i] = (float)((int)((q[i] >> sh) & 0xF) - 8); }
    return float2(kq_h(b), 0.0f);
}
static inline float2 g8_q41(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + c * 20;
    device const uchar* q = b + 4 + 8 * (g % 2);
    const int sh = (g / 2) * 4;
    for (int i = 0; i < 8; i++) { v[i] = (float)((q[i] >> sh) & 0xF); }
    return float2(kq_h(b), -kq_h(b + 2));
}
static inline float2 g8_q50(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + c * 22;
    const uint qh = kq_u32(b + 2);
    device const uchar* q = b + 6 + 8 * (g % 2);
    const int sh = (g / 2) * 4;
    for (int i = 0; i < 8; i++) { v[i] = (float)((int)(((q[i] >> sh) & 0xF) | (((qh >> (8 * g + i)) & 1) << 4)) - 16); }
    return float2(kq_h(b), 0.0f);
}
static inline float2 g8_q51(device const uchar* row, int c, int g, thread float* v) {
    device const uchar* b = row + c * 24;
    const uint qh = kq_u32(b + 4);
    device const uchar* q = b + 8 + 8 * (g % 2);
    const int sh = (g / 2) * 4;
    for (int i = 0; i < 8; i++) { v[i] = (float)(((q[i] >> sh) & 0xF) | (((qh >> (8 * g + i)) & 1) << 4)); }
    return float2(kq_h(b), -kq_h(b + 2));
}
"#;
/// Decode GEMV bodies of the DeepSeek i-quants (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S), in place of
/// the generic `g8_` path: one lane per 32-value chunk, `NR` rows per lane, activations as 8 float4
/// shared by the rows; grid entries from the `ggml-common.h` tables (`constant`), the sign bits
/// applied to the packed grid bytes as two's complement (`iq_sg4`: the grids have no zero byte),
/// ksigns' parity bit computed (`iq_par8` = `ksigns_iq2xs[s7]`), 16-bit loads, one f32 `dot` per 4
/// values and the chunk scale once per chunk (llama.cpp's factorisation `d·(sum)`). The values
/// are those of `dequantize_row_iq*` (bit-exact codecs); only the f32 summation order differs.
/// A row length that is not a multiple of 32 chunks (K = 2304: 72 chunks) spreads its last
/// partial round over (row, chunk) pairs, so no lane idles (ggml's kernel gives lanes 0–7 a
/// third chunk there).
pub(crate) const IQ_GEMV_SRC: &str = r#"
static inline uint iq_u16(device const uchar* p) { return (uint)*(device const ushort*)p; }
static inline uint iq_u32(device const uchar* p) { return iq_u16(p) | (iq_u16(p + 2) << 16); }
static inline float4 iq_sg4(uint g, uint s4) {
    const uint t = (s4 * 0x00204081u) & 0x01010101u;
    return float4(as_type<char4>((g ^ (t * 0xFFu)) + t));
}
static inline uint iq_par8(uint s7) { return s7 | ((popcount(s7) & 1u) << 7); }
static inline float iq_c_iq3xxs(device const uchar* row, int c, thread const float4* yv) {
    device const uchar* b = row + (c >> 3) * 98;
    const int ib = c & 7;
    device const uchar* qs = b + 2 + 8 * ib;
    const uint aux = iq_u32(b + 66 + 4 * ib);
    float s = 0.f;
    for (short l = 0; l < 4; l++) {
        const uint q = iq_u16(qs + 2 * l);
        const uint sg = iq_par8((aux >> (7 * l)) & 127u);
        s += dot(iq_sg4(iq3xxs_grid[q & 0xFF], sg & 0xF), yv[2 * l]);
        s += dot(iq_sg4(iq3xxs_grid[q >> 8], sg >> 4), yv[2 * l + 1]);
    }
    return kq_h(b) * (0.5f + (float)(aux >> 28)) * 0.5f * s;
}
static inline float iq_c_iq3s(device const uchar* row, int c, thread const float4* yv) {
    device const uchar* b = row + (c >> 3) * 110;
    const int ib = c & 7;
    device const uchar* qs = b + 2 + 8 * ib;
    const uint qh = b[66 + ib];
    const uint sg = iq_u32(b + 74 + 4 * ib);
    float s = 0.f;
    for (short l = 0; l < 4; l++) {
        const uint q = iq_u16(qs + 2 * l);
        const uint s8 = sg >> (8 * l);
        s += dot(iq_sg4(iq3s_grid[(q & 0xFF) | ((qh << (8 - 2 * l)) & 256)], s8 & 0xF), yv[2 * l]);
        s += dot(iq_sg4(iq3s_grid[(q >> 8) | ((qh << (7 - 2 * l)) & 256)], (s8 >> 4) & 0xF), yv[2 * l + 1]);
    }
    const int sc = (b[106 + ib / 2] >> (4 * (ib % 2))) & 0xF;
    return kq_h(b) * (float)(1 + 2 * sc) * s;
}
static inline float iq_g8(ulong gr, uint s8, thread const float4* yv) {
    return dot(iq_sg4((uint)gr, s8 & 0xF), yv[0]) + dot(iq_sg4((uint)(gr >> 32), (s8 >> 4) & 0xF), yv[1]);
}
static inline float iq_c_iq2xxs(device const uchar* row, int c, thread const float4* yv) {
    device const uchar* b = row + (c >> 3) * 66;
    device const uchar* q = b + 2 + 8 * (c & 7);
    const uint a0 = iq_u16(q), a1 = iq_u16(q + 2);
    const uint aux = iq_u32(q + 4);
    float s = iq_g8(iq2xxs_grid[a0 & 0xFF], iq_par8(aux & 127u), yv);
    s += iq_g8(iq2xxs_grid[a0 >> 8], iq_par8((aux >> 7) & 127u), yv + 2);
    s += iq_g8(iq2xxs_grid[a1 & 0xFF], iq_par8((aux >> 14) & 127u), yv + 4);
    s += iq_g8(iq2xxs_grid[a1 >> 8], iq_par8((aux >> 21) & 127u), yv + 6);
    return kq_h(b) * (0.5f + (float)(aux >> 28)) * 0.25f * s;
}
static inline float iq_c_iq2xs(device const uchar* row, int c, thread const float4* yv) {
    device const uchar* b = row + (c >> 3) * 74;
    const int ib = c & 7;
    device const uchar* q = b + 2 + 8 * ib;
    const uint sc = b[66 + ib];
    float s0 = 0.f, s1 = 0.f;
    for (short l = 0; l < 2; l++) {
        const uint v = iq_u16(q + 2 * l);
        s0 += iq_g8(iq2xs_grid[v & 511], iq_par8(v >> 9), yv + 2 * l);
    }
    for (short l = 2; l < 4; l++) {
        const uint v = iq_u16(q + 2 * l);
        s1 += iq_g8(iq2xs_grid[v & 511], iq_par8(v >> 9), yv + 2 * l);
    }
    const float d = kq_h(b) * 0.25f;
    return d * ((0.5f + (float)(sc & 0xF)) * s0 + (0.5f + (float)(sc >> 4)) * s1);
}
static inline float iq_c_iq2s(device const uchar* row, int c, thread const float4* yv) {
    device const uchar* b = row + (c >> 3) * 82;
    const int ib = c & 7;
    const uint qs = iq_u32(b + 2 + 4 * ib);
    const uint sg = iq_u32(b + 34 + 4 * ib);
    const uint qh = b[66 + ib];
    const uint sc = b[74 + ib];
    float s0 = 0.f, s1 = 0.f;
    for (short l = 0; l < 2; l++) {
        const uint idx = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
        s0 += iq_g8(iq2s_grid[idx], sg >> (8 * l), yv + 2 * l);
    }
    for (short l = 2; l < 4; l++) {
        const uint idx = ((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300);
        s1 += iq_g8(iq2s_grid[idx], sg >> (8 * l), yv + 2 * l);
    }
    const float d = kq_h(b) * 0.25f;
    return d * ((0.5f + (float)(sc & 0xF)) * s0 + (0.5f + (float)(sc >> 4)) * s1);
}
#define IQ_MV(TAG)                                                                                          \
template<int NR>                                                                                               \
static inline void mv_##TAG(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) { \
    const int nc = K / 32;                                                                                   \
    device const uchar* rp[NR];                                                                              \
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }                       \
    float sumf[NR];                                                                                          \
    for (short r = 0; r < NR; r++) { sumf[r] = 0.f; }                                                        \
    const int full = nc & ~31;                                                                               \
    for (int c = tiisg; c < full; c += 32) {                                                                 \
        float4 yv[8];                                                                                        \
        device const float4* y4 = (device const float4*)(y + 32 * c);                                        \
        for (short i = 0; i < 8; i++) { yv[i] = y4[i]; }                                                     \
        for (short r = 0; r < NR; r++) { sumf[r] += iq_c_##TAG(rp[r], c, yv); }                              \
    }                                                                                                        \
    const int rem = nc - full;                                                                               \
    if (rem > 0) {                                                                                           \
        for (int it = tiisg; it < NR * rem; it += 32) {                                                      \
            const int r = it / rem, c = full + it % rem;                                                     \
            float4 yv[8];                                                                                    \
            device const float4* y4 = (device const float4*)(y + 32 * c);                                    \
            for (short i = 0; i < 8; i++) { yv[i] = y4[i]; }                                                 \
            const float v = iq_c_##TAG(w + (ulong)min(r0 + r, rows - 1) * rb, c, yv);                        \
            for (short rr = 0; rr < NR; rr++) { sumf[rr] += rr == r ? v : 0.f; }                             \
        }                                                                                                    \
    }                                                                                                        \
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }                                           \
}
IQ_MV(iq3xxs)
IQ_MV(iq3s)
IQ_MV(iq2xxs)
IQ_MV(iq2xs)
IQ_MV(iq2s)
"#;
/// The GEMV body (`mv_<tag>`, the signature of [`GEMV_SHARED`]'s) and the staging dequantiser
/// (`dq16_<tag>`) of a generic format: one lane per 32-value chunk (ggml's i-quant GEMV layout),
/// `NR` rows per simdgroup, f32 accumulation, `simd_sum` per row.
pub(crate) const GEN_TEMPLATE: &str = r#"
template<int NR>
static inline void mv_TAG(device const uchar* w, ulong rb, int rows, int r0, device const float* y, int K, ushort tiisg, thread float* res) {
    const int nc = K / 32;
    device const uchar* rp[NR];
    for (short r = 0; r < NR; r++) { rp[r] = w + (ulong)min(r0 + r, rows - 1) * rb; }
    float sumf[NR] = { 0.f };
    for (int c = tiisg; c < nc; c += 32) {
        float yl[32];
        device const float4* y4 = (device const float4*)(y + 32 * c);
        float ys[4];
        for (short i = 0; i < 8; i++) {
            const float4 t = y4[i];
            yl[4 * i] = t.x; yl[4 * i + 1] = t.y; yl[4 * i + 2] = t.z; yl[4 * i + 3] = t.w;
        }
        for (short g = 0; g < 4; g++) {
            float s = 0.f;
            for (short i = 0; i < 8; i++) { s += yl[8 * g + i]; }
            ys[g] = s;
        }
        for (short r = 0; r < NR; r++) {
            float acc = 0.f;
            for (short g = 0; g < 4; g++) {
                float v[8];
                const float2 sm = g8_TAG(rp[r], c, g, v);
                float s = 0.f;
                for (short i = 0; i < 8; i++) { s += v[i] * yl[8 * g + i]; }
                acc += sm.x * s - sm.y * ys[g];
            }
            sumf[r] += acc;
        }
    }
    for (short r = 0; r < NR; r++) { res[r] = simd_sum(sumf[r]); }
}
"#;
/// The staging dequantiser (`dq16_<tag>`) of a generic format: 16 values from two `g8_<tag>` groups.
pub(crate) const GEN_DQ_TEMPLATE: &str = r#"
static inline void dq16_TAG(device const uchar* w, int k0, thread float* v) {
    const int c = k0 / 32;
    const int g0 = (k0 % 32) / 8;
    for (int gg = 0; gg < 2; gg++) {
        float t[8];
        const float2 sm = g8_TAG(w, c, g0 + gg, t);
        for (int i = 0; i < 8; i++) { v[8 * gg + i] = sm.x * t[i] - sm.y; }
    }
}
"#;
/// COMMON + the ggml tables + the generic formats' decoders, GEMV bodies and staging
/// dequantisers + the hand-ported GEMV bodies: the shared prefix of every kernel here (and the
/// one other kernels that call `mv_<tag>` / `dq16_<tag>` for any [`KqFmt`] must include, in
/// place of `COMMON` + the four GEMV-body parts).
/// MXFP4's own GEMV body and GEMM staging (`mv_mxfp4`, `dq16_mxfp4`): DeepSeek V4.1 Flash's
/// expert down projections (67 GiB). Tuned against llama.cpp's `kernel_mul_mv_mxfp4_f32` /
/// `kernel_mul_mv_id_mxfp4_f32` with `tools/mxfp4-bench` (device-timed, same buffers).
const MXFP4_SRC: &str = include_str!("mxfp4.metal");
/// Every format's GEMV body (`mv_<tag><NR>`) and staging decoder (`dq16_<tag>`), with the
/// ggml grid tables: the MSL prelude kernels outside this crate build on (deepseek41's Metal path).
pub fn gen_src() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| {
        let mut s = format!(
            "#define KQ_Q8V {}\n#define KQ_Q8U2 {}\n",
            u8::from(q8_vec()),
            u8::from(q8_u2())
        );
        s += COMMON;
        s += crate::ggml_tables::MSL;
        s += GEN_SRC;
        s += IQ_GEMV_SRC;
        for f in ALL_FMTS
            .iter()
            .filter(|f| f.generic() && **f != KqFmt::Mxfp4)
        {
            if !f.iq_gemv() {
                let t = GEN_TEMPLATE.replace("TAG", f.tag());
                s += &if f.hand_gemv() {
                    t.replace(&format!("mv_{}(", f.tag()), &format!("mv_{}_g8(", f.tag()))
                } else {
                    t
                };
            }
            s += &GEN_DQ_TEMPLATE.replace("TAG", f.tag());
        }
        s += MXFP4_SRC;
        s += KQ_GEMV_Q8;
        s += GEMV_SHARED;
        s += KQ_MV_F32;
        s += GEMV_SHARED_TAIL;
        s
    })
}
/// The GEMM staging switch over every format.
pub(crate) fn staging_switch() -> String {
    let mut s = String::from("                switch (wf) {\n");
    for f in ALL_FMTS {
        s += &format!(
            "                    case {}: dq16_{}(wr, k0, v); break;\n",
            f.id(),
            match f {
                KqFmt::Q8_0 => "q8",
                other => other.tag(),
            }
        );
    }
    s += "                    default: for (int i = 0; i < 16; i++) { v[i] = 0.0f; } break;\n                }";
    s
}
/// The GEMV kernel's source for `fmts` (one per weight of the launch). Buffers: w0.., x, out0..,
/// info; info: K, tokens, then per weight rows, row bytes, row tiles. Grid: (Σ tiles as x + gx·y, tokens as z).
fn gemv_source(fmts: &[KqFmt], nsg: usize) -> (String, String) {
    let nw = fmts.len();
    let tags: Vec<String> = fmts
        .iter()
        .map(|f| format!("{}r{}", f.tag(), f.nr()))
        .collect();
    let entry = format!("konyok_kq_gemv_s{nsg}_{}", tags.join("_"));
    let mut params = String::new();
    for i in 0..nw {
        params += &format!("    device const uchar* w{i} [[buffer({i})]],\n");
    }
    params += &format!("    device const float* x [[buffer({nw})]],\n");
    for i in 0..nw {
        params += &format!("    device float* out{i} [[buffer({})]],\n", nw + 1 + i);
    }
    params += &format!("    device const ulong* info [[buffer({})]],\n", 2 * nw + 1);
    let mut body = String::new();
    for (i, f) in fmts.iter().enumerate() {
        let nr = f.nr();
        body += &format!(
            "    if (ty < (int)info[{t}]) {{\n        const int rows = (int)info[{r}];\n        {tile}        device float* o = out{i} + (ulong)tok * (ulong)rows;\n        if ({lead}) {{ for (int r = 0; r < {nr}; r++) {{ if (r0 + r < rows) {{ o[r0 + r] = res[r]; }} }} }}\n        return;\n    }}\n    ty -= (int)info[{t}];\n",
            t = 4 + 3 * i,
            r = 2 + 3 * i,
            tile = gemv_tile(
                *f,
                nr,
                nsg,
                "ty",
                &TileArgs {
                    w: &format!("w{i}"),
                    rb: &format!("info[{}]", 3 + 3 * i),
                    rows: "rows",
                    y: "y",
                    k: "K"
                }
            ),
            lead = gemv_lead(*f),
        );
    }
    let src = format!(
        r#"{common}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
{params}    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tgs [[threadgroups_per_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float kq_sh[KQ_SH];
    const int K = (int)info[0];
    const int tok = (int)tg.z;
    int ty = (int)(tg.y * tgs.x + tg.x);
    device const float* y = x + (ulong)tok * (ulong)K;
{body}}}
"#,
        threads = 32 * nsg,
        common = gen_src(),
    );
    (entry, src)
}
fn launch_gemv(
    _client: &cubecl::client::Client,
    ws: &[Wt],
    x: &CubeTensor,
    outs: &[CubeTensor],
    k: usize,
    tokens: usize,
) -> Result<()> {
    let ws: Vec<KqW<'_>> = ws.iter().map(|w| (&w.words, w.fmt, w.rows, w.rb)).collect();
    let outs: Vec<&CubeTensor> = outs.iter().collect();
    kq_gemv_into(x, &ws, &outs, k, tokens)
}
/// The pipelined staging's (`KONYOK_KQ_STAGE=4`) code: the loads of step 0 before the K loop, the
/// dequantisation of the registers into the step's buffer, and the loads of the next step issued
/// before the step's matmul. Each thread owns `ra·(ks/16)/threads` 16-value items.
fn piped_stage(
    ra: usize,
    ks: usize,
    stride: usize,
    threads: usize,
    uniq: &[KqFmt],
    kend: &str,
) -> (String, String, String) {
    let ni = ra * (ks / 16) / threads;
    let per = ks / 16;
    let call = |pfx: &str, args: &str| {
        if uniq.len() == 1 {
            format!("{pfx}_{}({args});", uniq[0].tag())
        } else {
            let mut s = "switch (wf) { ".to_string();
            for f in uniq {
                s += &format!("case {}: {pfx}_{}({args}); break; ", f.id(), f.tag());
            }
            s + "}"
        }
    };
    let ld = call("ld", "w + (ulong)r * rb, k0, raw[u]");
    let dc = call("dc", "raw[u], k0, dst");
    let load = |lk: &str, ind: &str| {
        format!(
            "{ind}#pragma unroll\n{ind}for (int u = 0; u < {ni}; u++) {{\n{ind}    const int it = tid + u * {threads};\n{ind}    const int k0 = {lk} + 16 * (it % {per});\n{ind}    const int r = r0 + it / {per};\n{ind}    if (r < rows) {{ {ld} }}\n{ind}}}\n"
        )
    };
    let pre = format!("    KqRaw raw[{ni}];\n{}", load("kz0", "    "));
    let fill = format!(
        "        #pragma unroll\n        for (int u = 0; u < {ni}; u++) {{\n            const int it = tid + u * {threads};\n            const int c16 = it % {per};\n            const int k0 = lk + 16 * c16;\n            const int r = r0 + it / {per};\n            threadgroup half* dst = buf + (it / {per}) * {stride} + 16 * c16;\n            if (r < rows) {{ {dc} }} else {{\n                #pragma unroll\n                for (int i = 0; i < 4; i++) {{ *(threadgroup half4*)(dst + 4 * i) = half4(0.0h); }}\n            }}\n        }}\n"
    );
    let next = format!(
        "        if (lk + {ks} < {kend}) {{\n{}        }}\n",
        load(&format!("lk + {ks}"), "            ")
    );
    (pre, fill, next)
}
/// The GEMM kernel's source (see the module docs; the structure of `tensor_ops::gemm_source`
/// with the staging dequantiser chosen per weight). Buffers: w0.., xa, inv, out0.., info; info:
/// k, tokens, then per weight rows, row bytes, row tiles.
pub fn gemm_source(tile: TopsTile, mode: TopsMode, fmts: &[KqFmt]) -> (String, String) {
    gemm_source_with(tile, mode, fmts, false, false)
}
/// The simdgroup 8×8 layout of a [`TopsTile`] for [`gemm_source_with`]'s Metal 3 kernel: `sgr` ×
/// `sgt` simdgroups (`sgr · sgt = sg`), each with `fr` × `ft` 8×8 accumulators (`8·fr·sgr = ra`,
/// `8·ft·sgt = rt`); the most square split per simdgroup, more rows than tokens on a tie (the
/// layout of llama.cpp's `kernel_mul_mm`: 64 × 32 tiles, 2 × 2 simdgroups of 32 rows × 16 tokens).
/// At most 16 accumulators per simdgroup (32 spill: 10× slower on the M6). `None` when no
/// split divides the tile.
pub fn sg8_layout(tile: TopsTile) -> Option<(usize, usize, usize, usize)> {
    let (fa, fb) = (tile.ra / 8, tile.rt / 8);
    [1usize, 2, 4, 8]
        .into_iter()
        .filter(|&sgt| {
            tile.sg.is_multiple_of(sgt)
                && fb.is_multiple_of(sgt)
                && fa.is_multiple_of(tile.sg / sgt)
        })
        .map(|sgt| (tile.sg / sgt, sgt, fa / (tile.sg / sgt), fb / sgt))
        .filter(|&(_, _, fr, ft)| fr * ft <= 16)
        .min_by_key(|&(_, _, fr, ft)| (fr.abs_diff(ft), usize::MAX - fr))
}

/// [`gemm_source`], with the multiplies on Metal 4 tensor ops (`mpp::tensor_ops::matmul2d`,
/// `sg8 = false`) or on `simdgroup_matrix` 8×8 (`sg8`: the Metal 3 path, M1–M4 and wherever
/// [`tensor_ops::has_tensor_ops`] is false). The Metal 3 kernel stages the weights exactly as the
/// tensor-op one (same staging code, same half values) and the activations (half, `[rt][ks]`) next
/// to them, each simdgroup multiplies its `ft × fr` fragments ([`sg8_layout`]) per 8-wide K slice,
/// and stores full tiles straight to `out` (partial tiles and hi/lo through an 8×8 scratch per
/// simdgroup, bounds-checked and scaled).
/// `f32x` (Metal 3, `Half` only): `xa` holds the f32 activations, rounded to half while staged
/// ([`tensor_ops::raw_x`]).
pub fn gemm_source_with(
    tile: TopsTile,
    mode: TopsMode,
    fmts: &[KqFmt],
    sg8: bool,
    f32x: bool,
) -> (String, String) {
    gemm_source_split(tile, mode, fmts, sg8, f32x, false)
}
/// [`gemm_source_with`]; `split` (Metal 3 kernel only): split-K, threadgroup z takes K columns
/// `z · info[2 + 3 · nw] ..` and writes its partial sums to plane z of `out` (`[splits, N, rows]`,
/// summed by [`SPLITK_SUM_SRC`]).
fn gemm_source_split(
    tile: TopsTile,
    mode: TopsMode,
    fmts: &[KqFmt],
    sg8: bool,
    f32x: bool,
    split: bool,
) -> (String, String) {
    let split = split && sg8;
    let TopsTile { ra, rt, sg, ks, db } = tile;
    let threads = 32 * sg;
    let ld = ks + if sg8 { sg8_wpad_fit(tile, mode) } else { 0 };

    let has_f32 = !fmts
        .iter()
        .all(|f| matches!(f, KqFmt::Q8_0 | KqFmt::Q4K | KqFmt::Q5K | KqFmt::Q6K));
    let piped = !has_f32 && stage_mode() == 4 && (ra * (ks / 16)).is_multiple_of(threads);
    let db = db || piped;
    let hilo = mode == TopsMode::HiLo;
    let nb = if db { 2 } else { 1 };
    let nw = fmts.len();
    let tags: Vec<&str> = fmts.iter().map(|f| f.tag()).collect();
    let entry = format!(
        "konyok_kq_gemm_{ra}x{rt}s{sg}k{ks}{}_{}{}",
        if db { "d" } else { "" },
        tags.join("_"),
        if hilo { "_hilo" } else { "_half" }
    );
    let mut params = String::new();
    for i in 0..nw {
        params += &format!("    device const uchar* w{i} [[buffer({i})]],\n");
    }
    let f32x = f32x && sg8 && !hilo;
    params += &format!(
        "    device const {} * xa [[buffer({nw})]],\n    device const float* inv [[buffer({})]],\n",
        if f32x { "float" } else { "half" },
        nw + 1
    );
    for i in 0..nw {
        params += &format!("    device float* out{i} [[buffer({})]],\n", nw + 2 + i);
    }
    params += &format!("    device const ulong* info [[buffer({})]],\n", 2 * nw + 2);
    let mut select = format!(
        "    device const uchar* w = w0;\n    device float* out = out0;\n    int rows = (int)info[2];\n    ulong rb = info[3];\n    int wf = {};\n    int ty = (int)tg.y;\n",
        fmts[0].id()
    );
    let mut close = String::new();
    for (i, f) in fmts.iter().enumerate().skip(1) {
        select += &format!(
            "    if (ty >= (int)info[{t}]) {{ ty -= (int)info[{t}]; w = w{i}; out = out{i}; rows = (int)info[{r}]; rb = info[{b}]; wf = {id};\n",
            t = 4 + 3 * (i - 1),
            r = 2 + 3 * i,
            b = 3 + 3 * i,
            id = f.id(),
        );
        close += "    }";
    }
    if !close.is_empty() {
        select += &close;
        select += "\n";
    }
    let lo_run = if hilo {
        format!(
            "        auto tBl = tensor((device half*)xa + plane + lk + t0 * K, dextents<int32_t, 2>({ks}, N - t0), array<int, 2>({{1, K}}));\n        mm.run(tBl, tAv, cT);\n"
        )
    } else {
        String::new()
    };
    let scale = if hilo {
        "            const int t = t0 + id[1];\n            if (t < N) { cT[i] *= inv[t]; }\n"
    } else {
        ""
    };
    let buf = if db {
        format!("sa + (step & 1) * {ra} * {ld}")
    } else {
        "sa".to_string()
    };
    let cw = if stage_mode() == 3 && !has_f32 {
        32
    } else {
        16
    };
    let mut uniq: Vec<KqFmt> = fmts.to_vec();
    uniq.sort_by_key(|f| f.id());
    uniq.dedup();
    let stage = if stage_mode() == 2 {
        "            #pragma unroll\n            for (int i = 0; i < 4; i++) { *(threadgroup half4*)(dst + 4 * i) = half4((half)(r & 7) * 0.01h); }\n".to_string()
    } else if stage_vec() && !has_f32 {
        let call = |f: KqFmt| format!("st{cw}_{}(wr, k0, dst);", f.tag());
        let inner = if uniq.len() == 1 {
            format!("                {}\n", call(uniq[0]))
        } else {
            let mut s = "                switch (wf) {\n".to_string();
            for f in &uniq {
                s += &format!("                    case {}: {} break;\n", f.id(), call(*f));
            }
            s + "                }\n"
        };
        format!(
            "            if (r < rows) {{\n                device const uchar* wr = w + (ulong)r * rb;\n{inner}            }} else {{\n                #pragma unroll\n                for (int i = 0; i < {cw} / 4; i++) {{ *(threadgroup half4*)(dst + 4 * i) = half4(0.0h); }}\n            }}\n"
        )
    } else {
        format!(
            "            float v[16];
            if (r < rows) {{
                device const uchar* wr = w + (ulong)r * rb;
{}
            }} else {{
                for (int i = 0; i < 16; i++) {{ v[i] = 0.0f; }}
            }}
            #pragma unroll
            for (int i = 0; i < 4; i++) {{
                *(threadgroup half4*)(dst + 4 * i) = half4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
            }}
",
            staging_switch()
        )
    };
    let entry = format!("{entry}_s{}", stage_mode());
    let fill = format!(
        "        for (int it = tid; it < {ra} * ({ks} / {cw}); it += {threads}) {{
            const int row = it / ({ks} / {cw});
            const int c16 = it % ({ks} / {cw});
            const int k0 = lk + {cw} * c16;
            const int r = r0 + row;
            threadgroup half* dst = buf + row * {ld} + {cw} * c16;
{stage}        }}
"
    );
    let kend = if split { "kz1" } else { "K" };
    let (pre, fill, next) = if piped {
        piped_stage(ra, ks, ld, threads, &uniq, kend)
    } else {
        (String::new(), fill, String::new())
    };
    let krange = if split {
        format!(
            "    const int kz0 = (int)tg.z * (int)info[{zi}];\n    const int kz1 = min(K, kz0 + (int)info[{zi}]);\n    out += (ulong)tg.z * (ulong)N * (ulong)rows;\n",
            zi = 2 + 3 * nw
        )
    } else {
        "    const int kz0 = 0;\n    const int kz1 = K;\n".to_string()
    };
    let tail_barrier = if db {
        ""
    } else {
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    };
    if sg8 && let Some((sgr, _, fr, ft)) = sg8_layout(tile) {
        let np = if hilo { 2 } else { 1 };
        let xt = sg8_xt();
        let xs = rt + if xt { sg8_xpad() } else { 0 };
        let xl = if f32x {
            "half4(*(device const float4*)"
        } else {
            "(*(device const half4*)"
        };
        let xsz = if xt { ks * xs } else { rt * ld };
        let xbuf = if db {
            format!("sb + (step & 1) * {np} * {xsz}")
        } else {
            "sb".to_string()
        };
        let xstage = if xt {
            let mut s = format!(
                "        for (int it = tid; it < {rt} * ({ks} / 4); it += {threads}) {{\n            const int t = it % {rt};\n            const int c = it / {rt};\n"
            );
            for (p, off) in [(0, "0"), (1, "plane")].into_iter().take(np) {
                s += &format!(
                    "            {{ const half4 v = t0 + t < N ? {xl}(xa + {off} + (ulong)(t0 + t) * K + lk + 4 * c)) : half4(0.0h);\n              threadgroup half* d = xb + {p} * {xsz} + 4 * c * {xs} + t;\n              d[0] = v.x; d[{xs}] = v.y; d[2 * {xs}] = v.z; d[3 * {xs}] = v.w; }}\n"
                );
            }
            s + "        }\n"
        } else {
            let mut s = format!(
                "        for (int it = tid; it < {rt} * ({ks} / 4); it += {threads}) {{\n            const int t = it / ({ks} / 4);\n            const int c = it % ({ks} / 4);\n"
            );
            for (p, off) in [(0, "0"), (1, "plane")].into_iter().take(np) {
                s += &format!(
                    "            *(threadgroup half4*)(xb + {p} * {xsz} + t * {ld} + 4 * c) = t0 + t < N ? {xl}(xa + {off} + (ulong)(t0 + t) * K + lk + 4 * c)) : half4(0.0h);\n"
                );
            }
            s + "        }\n"
        };
        let mut mma = String::new();
        mma += &if xt {
            format!(
                "            #pragma unroll\n            for (int j = 0; j < {fr}; j++) {{ simdgroup_load(wf[j], buf + (sr * {fr} * 8 + 8 * j) * {ld} + kk, {ld}); }}\n"
            )
        } else {
            format!(
                "            #pragma unroll\n            for (int j = 0; j < {fr}; j++) {{ simdgroup_load(wf[j], buf + (sr * {fr} * 8 + 8 * j) * {ld} + kk, {ld}, ulong2(0, 0), true); }}\n"
            )
        };
        for p in 0..np {
            mma += &if xt {
                format!(
                    "            #pragma unroll\n            for (int i = 0; i < {ft}; i++) {{ simdgroup_load(xf[i], xb + {p} * {xsz} + kk * {xs} + st * {ft} * 8 + 8 * i, {xs}); }}\n"
                )
            } else {
                format!(
                    "            #pragma unroll\n            for (int i = 0; i < {ft}; i++) {{ simdgroup_load(xf[i], xb + {p} * {xsz} + (st * {ft} * 8 + 8 * i) * {ld} + kk, {ld}); }}\n"
                )
            };
            let prod = if xt { "wf[j], xf[i]" } else { "xf[i], wf[j]" };
            mma += &format!(
                "            #pragma unroll\n            for (int i = 0; i < {ft}; i++) {{\n                #pragma unroll\n                for (int j = 0; j < {fr}; j++) {{ simdgroup_multiply_accumulate(acc[i * {fr} + j], {prod}, acc[i * {fr} + j]); }}\n            }}\n"
            );
        }
        let tr = if xt { ", ulong2(0, 0), true" } else { "" };
        let scale = if hilo { "v *= inv[t]; " } else { "" };
        let direct = if hilo { "false" } else { "true" };
        let entry = format!(
            "{entry}_sg8{}{}x{}w{}{}",
            if xt { "t" } else { "" },
            if f32x { "f" } else { "" },
            xs - rt,
            ld - ks,
            if split { "_z" } else { "" }
        );
        let src = format!(
            r#"
{common}{STAGE16}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
{params}    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {{
    const int K = (int)info[0];
    const int N = (int)info[1];
{select}    const ulong plane = (ulong)N * (ulong)K;
{krange}    alignas(16) threadgroup half sa[{nb} * {ra} * {ld}];
    alignas(16) threadgroup half sb[{nb} * {np} * {xsz}];
    alignas(16) threadgroup float sc[{sg} * 64];
    const int r0 = ty * {ra};
    const int t0 = (int)tg.x * {rt};
    const int sr = (int)sgi % {sgr};
    const int st = (int)sgi / {sgr};
    simdgroup_float8x8 acc[{ft} * {fr}];
    #pragma unroll
    for (int i = 0; i < {ft} * {fr}; i++) {{ acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f); }}
{pre}    int step = 0;
    for (int lk = kz0; lk < kz1; lk += {ks}, step++) {{
        threadgroup half* buf = {buf};
        threadgroup half* xb = {xbuf};
{fill}{xstage}
        threadgroup_barrier(mem_flags::mem_threadgroup);
{next}        #pragma unroll
        for (int kk = 0; kk < {ks}; kk += 8) {{
            simdgroup_half8x8 xf[{ft}];
            simdgroup_half8x8 wf[{fr}];
{mma}        }}
{tail_barrier}    }}
    const int tb = t0 + st * {ft} * 8;
    const int rb0 = r0 + sr * {fr} * 8;
    if ({direct} && tb + {ft} * 8 <= N && rb0 + {fr} * 8 <= rows) {{
        #pragma unroll
        for (int i = 0; i < {ft}; i++) {{
            #pragma unroll
            for (int j = 0; j < {fr}; j++) {{ simdgroup_store(acc[i * {fr} + j], out + (ulong)(tb + 8 * i) * rows + rb0 + 8 * j, rows{tr}); }}
        }}
    }} else {{
        threadgroup float* scs = sc + (int)sgi * 64;
        for (int i = 0; i < {ft}; i++) {{
            for (int j = 0; j < {fr}; j++) {{
                simdgroup_store(acc[i * {fr} + j], scs, 8{tr});
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = lane; e < 64; e += 32) {{
                    const int t = tb + 8 * i + e / 8;
                    const int r = rb0 + 8 * j + e % 8;
                    float v = scs[e];
                    if (t < N && r < rows) {{ {scale}out[(ulong)t * rows + r] = v; }}
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}
}}
"#,
            common = gen_src(),
        );
        return (entry, src);
    }
    let src = format!(
        r#"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
{common}{STAGE16}
using namespace mpp::tensor_ops;
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
{params}    uint3 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {{
    const int K = (int)info[0];
    const int N = (int)info[1];
{select}    const ulong plane = (ulong)N * (ulong)K;
{krange}    alignas(16) threadgroup half sa[{nb} * {ra} * {ks}];
    const int r0 = ty * {ra};
    const int t0 = (int)tg.x * {rt};
    auto tB = tensor((device half*)xa, dextents<int32_t, 2>(K, N), array<int, 2>({{1, K}}));
    auto tA = tensor((threadgroup half*)sa, dextents<int32_t, 2>({ks}, {ra}), array<int, 2>({{1, {ks}}}));
    matmul2d<matmul2d_descriptor({rt}, {ra}, static_cast<int>(dynamic_extent), false, true, false,
             matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<{sg}>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{ cT[i] = 0.0f; }}
    }}
{pre}    int step = 0;
    for (int lk = 0; lk < K; lk += {ks}, step++) {{
        threadgroup half* buf = {buf};
{fill}        threadgroup_barrier(mem_flags::mem_threadgroup);
{next}        auto tAv = tensor((threadgroup half*)buf, dextents<int32_t, 2>({ks}, {ra}), array<int, 2>({{1, {ks}}}));
        auto tBv = tensor((device half*)xa + lk + t0 * K, dextents<int32_t, 2>({ks}, N - t0), array<int, 2>({{1, K}}));
        mm.run(tBv, tAv, cT);
{lo_run}{tail_barrier}    }}
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{
        if (cT.is_valid_element(i)) {{
            auto id = cT.get_multidimensional_index(i);
{scale}        }}
    }}
    auto tD = tensor(out, dextents<int32_t, 2>(rows, N), array<int, 2>({{1, rows}}));
    cT.store(tD.slice(r0, t0));
}}
"#,
        common = gen_src(),
    );
    (entry, src)
}
/// `KONYOK_KQ_SG_XT` (read once): `1` stages the Metal 3 GEMM's activations transposed and loads the
/// weights untransposed (`0`: the other way round).
/// `KONYOK_KQ_SG_XPAD` (read once; benches): halves of padding per row of the Metal 3 GEMM's
/// transposed activations (default 8: `gemm-kq` t512 1 % faster than 0 on the M6, 16 the same).
pub(crate) fn sg8_xpad() -> usize {
    knobs::kq::get()
        .sg_xpad
        .map(|p| p as usize)
        .filter(|p| p.is_multiple_of(8) && *p <= 64)
        .unwrap_or(8)
}
/// `KONYOK_KQ_SG_WPAD` (read once): halves of padding per staged weight row of the Metal 3 GEMM
/// (default 24: the k32 row is then 112 B instead of 64 B, and the 8-row transposed fragment loads
/// stop colliding in the threadgroup banks; `gemm-kq` t512 on the M5 Ultra with tensor ops off:
/// q4_K / q5_K / q6_K 0.94-0.99x ggml's classic `kernel_mul_mm` → 1.01-1.08x on the 27B ffn
/// shapes. Used only where the padded tile still fits 32 KiB).
pub(crate) fn sg8_wpad() -> usize {
    knobs::kq::get()
        .sg_wpad
        .map(|p| p as usize)
        .filter(|p| p.is_multiple_of(8) && *p <= 64)
        .unwrap_or(24)
}
fn sg8_xt() -> bool {
    knobs::kq::get().sg_xt
}
/// Threadgroup bytes of the Metal 3 GEMM for `tile` in `mode` (staged weights and activations,
/// double-buffered where the staging is, and the 8×8 scratch per simdgroup).
fn sg8_smem(tile: TopsTile, mode: TopsMode, piped: bool) -> usize {
    sg8_smem_pad(tile, mode, piped, sg8_wpad_fit(tile, mode))
}
/// [`sg8_wpad`] where the padded tile still fits 32 KiB of threadgroup memory, else 0.
fn sg8_wpad_fit(tile: TopsTile, mode: TopsMode) -> usize {
    let p = sg8_wpad();
    if p > 0 && sg8_smem_pad(tile, mode, true, p) > 32_768 {
        0
    } else {
        p
    }
}

fn sg8_smem_pad(tile: TopsTile, mode: TopsMode, piped: bool, wpad: usize) -> usize {
    let nb = if tile.db || piped { 2 } else { 1 };
    let np = if mode == TopsMode::HiLo { 2 } else { 1 };
    let ld = tile.ks + wpad;
    2 * nb * (ld * tile.ra + np * tile.ks * (tile.rt + sg8_xpad())) + 4 * 64 * tile.sg
}
/// Whether this thread's GEMMs on `client` take the Metal 3 kernel (also the MoE id GEMM's choice).
pub(crate) fn sg8_on(client: &cubecl::client::Client) -> bool {
    SG8.with(std::cell::Cell::get)
        .unwrap_or_else(|| !tensor_ops::has_tensor_ops(client))
}
/// The GEMM's activations ([`tensor_ops::prepare_x`]); `KONYOK_KQ_SG_F32X=1` (read once): on the
/// Metal 3 path in `Half` the f32 rows as they are, rounded in the kernel's staging like
/// llama.cpp's `kernel_mul_mm` (no `konyok_to_half` pass, but every row tile reads the activations
/// at twice the bytes: `gemm-kq` 5-8 % slower on the M6, so off).
fn prepare(
    client: &cubecl::client::Client,
    mode: TopsMode,
    x: &cubecl::server::Handle,
    tokens: usize,
    k: usize,
) -> Result<PreparedX> {
    let f32x = knobs::kq::get().sg_f32x;
    if f32x && mode == TopsMode::Half && sg8_on(client) {
        tensor_ops::raw_x(client, x, tokens, k)
    } else {
        tensor_ops::prepare_x(client, mode, x, tokens, k)
    }
}
thread_local! {
    /// Tests: this thread's choice of the Metal 3 GEMM in place of the device's.
    static SG8: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// Runs `f` with the Metal 3 (`simdgroup_matrix` 8×8) GEMM forced on or off on this thread
/// (tests: both kernels on one M5/M6).
pub fn with_sg8<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = SG8.with(|v| v.replace(Some(on)));
    let r = f();
    SG8.with(|v| v.set(prev));
    r
}
/// The Metal 3 GEMM's tile for `tokens`: `KONYOK_KQ_SG_TILE=ra,rt,sg[,ks[,db]]` (read once; benches)
/// or 32 rows × 128 tokens from 384 tokens on, 64 × 64 below; 4 simdgroups of 4 × 4 accumulators,
/// k32. Measured on the M6 with `CUBECL_METAL_TENSOR_OPS=0` (`gemm-kq`, t512, 16 shapes): 32 × 128
/// 1.02-1.18x ggml's classic `kernel_mul_mm`, 64 × 64 1.01-1.18x (1-3 % behind), llama.cpp's own
/// 64 × 32 0.65-0.84x (2 × 2 simdgroups of 4 × 2: too few accumulators per K slice); 2-simdgroup
/// tiles with 32 accumulators spill.
pub fn sg8_tile(tokens: usize) -> TopsTile {
    static ENV: std::sync::OnceLock<Option<TopsTile>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| {
        TopsTile::parse(knobs::kq::get().sg_tile.as_deref()?).filter(|t| sg8_layout(*t).is_some())
    });
    env.unwrap_or(if tokens >= 384 {
        TopsTile::new(32, 128, 4, 32, false)
    } else {
        TopsTile::new(64, 64, 4, 32, false)
    })
}
fn launch_gemm(
    client: &cubecl::client::Client,
    xp: &PreparedX,
    tile: TopsTile,
    ws: &[&Wt],
    outs: &[CubeTensor],
) -> Result<()> {
    let ws: Vec<KqW<'_>> = ws.iter().map(|w| (&w.words, w.fmt, w.rows, w.rb)).collect();
    let outs: Vec<&CubeTensor> = outs.iter().collect();
    kq_gemm_into(client, xp, tile, &ws, &outs)
}
/// K splits of a Metal 3 GEMM launch of `tgs` threadgroups over `k` columns: `KONYOK_KQ_SPLITK` (read
/// once) sets a count for launches under 1024 threadgroups with at least 4096 columns (Qwen3.6-27B
/// at 512 tokens: ffn_down / attn_output / ssm_out, 5120 rows -> 640 threadgroups of 32 x 128).
/// Off by default: on the 80-core M5 Ultra with tensor ops off, 2 splits measured within the run
/// noise (device time 913-1074 vs 972-982 ms per 512-token pass), and on the 16-20-core GPUs the
/// Metal 3 path is for (M1-M4) 640 threadgroups already fill the cores.
fn splitk(tgs: usize, k: usize, ks: usize) -> usize {
    let forced = knobs::kq::get().splitk.map(|v| v as usize);
    let s = match forced {
        Some(f) if tgs < 1024 && k >= 4096 => f,
        _ => 1,
    };
    s.clamp(1, (k / ks).max(1))
}
/// Sums the `splits` partial planes of a split-K GEMM (`[splits, n4]` float4) into `o`.
const SPLITK_SUM_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_kq_splitk_sum(
    device const float4* p [[buffer(0)]],
    device float4* o [[buffer(1)]],
    device const ulong* info [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 ng [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    const ulong n4 = info[0];
    const uint s = (uint)info[1];
    const ulong i = ((ulong)tg.y * ng.x + tg.x) * 256 + tid;
    if (i >= n4) { return; }
    float4 a = p[i];
    for (uint z = 1; z < s; z++) { a += p[(ulong)z * n4 + i]; }
    o[i] = a;
}
"#;
const ADD_NORM_THREADS: u32 = 256;
/// `s = a (+ b)`, `y = s · rsqrt(mean(s²) + eps) · w` per row of `n` (a multiple of 4): one
/// threadgroup per row, float4 loads, `simd_sum` + an 8-way threadgroup reduction (the CubeCL
/// `rms_norm_kernel` sums its 256 partials serially in every unit: ~18 us per 5120-wide decode
/// row on the M5 against ~3 us here). Buffers: a, b, w, s, y, info (n, has_b, eps bits).
const ADD_NORM_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void konyok_add_rms_norm(
    device const float4* a [[buffer(0)]],
    device const float4* b [[buffer(1)]],
    device const float4* w [[buffer(2)]],
    device float4* s [[buffer(3)]],
    device float4* y [[buffer(4)]],
    device const ulong* info [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 ng [[threadgroups_per_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgi [[simdgroup_index_in_threadgroup]]) {
    const uint n4 = (uint)info[0] / 4;
    const bool has_b = info[1] != 0;
    const float eps = as_type<float>((uint)info[2]);
    const ulong base = ((ulong)tg.y * ng.x + tg.x) * n4;
    threadgroup float red[8];
    float acc = 0.0f;
    for (uint i = tid; i < n4; i += 256) {
        float4 v = a[base + i];
        if (has_b) { v += b[base + i]; s[base + i] = v; }
        acc += dot(v, v);
    }
    acc = simd_sum(acc);
    if (lane == 0) { red[sgi] = acc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (ushort j = 0; j < 8; j++) { tot += red[j]; }
    const float scale = 1.0f / sqrt(tot / (float)(n4 * 4) + eps);
    for (uint i = tid; i < n4; i += 256) {
        float4 v = has_b ? s[base + i] : a[base + i];
        y[base + i] = v * scale * w[i];
    }
}
"#;
/// [`ADD_NORM_SRC`] on Metal (hand-written MSL): `Some((a + b when b, normed))`, `None` where it
/// does not run (another runtime, a width that is not a multiple of 4, non-f32 inputs).
pub fn add_rms_norm(
    a: &Tensor<2>,
    b: Option<&Tensor<2>>,
    w: &Tensor<1>,
    eps: f32,
) -> Result<Option<(Option<Tensor<2>>, Tensor<2>)>> {
    let [rows, n] = a.dims();
    if rows == 0
        || n == 0
        || !n.is_multiple_of(4)
        || w.dims() != [n]
        || a.dtype() != DType::F32
        || w.dtype() != DType::F32
        || b.is_some_and(|b| b.dims() != [rows, n] || b.dtype() != DType::F32)
        || unfused("add_norm")
    {
        return Ok(None);
    }

    let Ok(at) = to_cube_f(a.clone(), "add_rms_norm") else {
        return Ok(None);
    };
    let at = into_contiguous(at);
    let client = at.client.clone();
    if !tensor_ops::runs_msl(&client) {
        if unfused("add_norm_cube") || !super::moe_cube::runs_on(&client) {
            return Ok(None);
        }
        let bt = match b {
            Some(b) => Some(into_contiguous(to_cube_f(b.clone(), "add_rms_norm")?)),
            None => None,
        };
        let wt: CubeTensor =
            into_contiguous(w.clone().try_into_primitive::<CubeBackend>().map_err(|e| {
                Error::InvalidInput(format!("add_rms_norm: weight not a CubeCL tensor ({e:?})"))
            })?);
        let (s, y) = super::moe_cube::add_rms_norm(&at, bt.as_ref(), &wt, rows, n, eps)?;
        let wrap = Tensor::<2>::from_primitive::<CubeBackend>;
        return Ok(Some((s.map(wrap), wrap(y))));
    }
    let bt = match b {
        Some(b) => Some(into_contiguous(to_cube_f(b.clone(), "add_rms_norm")?)),
        None => None,
    };
    let wt: CubeTensor =
        into_contiguous(w.clone().try_into_primitive::<CubeBackend>().map_err(|e| {
            Error::InvalidInput(format!("add_rms_norm: weight not a CubeCL tensor ({e:?})"))
        })?);
    let shapes: Vec<burn::tensor::Shape> = if bt.is_some() {
        vec![[rows, n].into(), [rows, n].into()]
    } else {
        vec![[rows, n].into()]
    };
    let mut outs =
        konyok_backend::kernel_outputs(client.clone(), at.device.clone(), &shapes, DType::F32);
    let y = outs
        .pop()
        .ok_or_else(|| Error::Internal("add_rms_norm: outputs".into()))?;
    let s = outs.pop();
    add_rms_norm_into(
        [&at, bt.as_ref().unwrap_or(&at), &wt],
        [s.as_ref().unwrap_or(&y), &y],
        [rows, n],
        eps,
        bt.is_some(),
    )?;
    let wrap = Tensor::<2>::from_primitive::<CubeBackend>;
    Ok(Some((s.map(wrap), wrap(y))))
}
/// One token's `up` and `gate` GEMVs and the SwiGLU in one launch: each simdgroup computes the
/// same `NR` rows of both weights and writes `mid[r] = silu(gate[r])·up[r]` (`silu(g) = g / (1 +
/// exp(−g))`), so neither GEMV output nor a SwiGLU launch exists. Buffers: wu, wg, x, mid, info
/// (K, rows, up row bytes, gate row bytes).
fn swiglu_source(fu: KqFmt, fg: KqFmt, nr: usize, nsg: usize) -> (String, String) {
    let entry = format!("konyok_kq_swiglu_s{nsg}r{nr}_{}_{}", fu.tag(), fg.tag());
    let (tu, tg) = (fu.tag(), fg.tag());
    let ks = swiglu_ksplit(fu, fg);
    let calls = if ks {
        format!(
            "    const int r0 = (int)(tgp.y * ng.x + tgp.x) * {nr};\n    float ru[{nr}];\n    float rg[{nr}];\n    mv_{tu}_ks<{nr}, {nsg}>(wu, info[2], rows, r0, x, K, tiisg, sgitg, kq_sh, ru);\n    mv_{tg}_ks<{nr}, {nsg}>(wg, info[3], rows, r0, x, K, tiisg, sgitg, kq_sh, rg);\n"
        )
    } else {
        format!(
            "    const int r0 = ((int)(tgp.y * ng.x + tgp.x) * {nsg} + (int)sgitg) * {nr};\n    float ru[{nr}];\n    float rg[{nr}];\n    mv_{tu}<{nr}>(wu, info[2], rows, r0, x, K, tiisg, ru);\n    mv_{tg}<{nr}>(wg, info[3], rows, r0, x, K, tiisg, rg);\n"
        )
    };
    let lead = if ks {
        "tiisg == 0 && sgitg == 0"
    } else {
        "tiisg == 0"
    };
    let src = format!(
        r#"{common}
[[max_total_threads_per_threadgroup({threads})]] [[kernel]] void {entry}(
    device const uchar* wu [[buffer(0)]],
    device const uchar* wg [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* mid [[buffer(3)]],
    device const ulong* info [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint3 ng [[threadgroups_per_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]) {{
    threadgroup float kq_sh[KQ_SH];
    const int K = (int)info[0];
    const int rows = (int)info[1];
{calls}    if ({lead}) {{
        for (int r = 0; r < {nr}; r++) {{
            if (r0 + r < rows) {{ const float g = rg[r]; mid[r0 + r] = g / (1.0f + exp(-g)) * ru[r]; }}
        }}
    }}
}}
"#,
        threads = 32 * nsg,
        common = gen_src(),
    );
    (entry, src)
}
fn swiglu_ksplit(fu: KqFmt, fg: KqFmt) -> bool {
    fu.ksplit() && fg.ksplit()
}
/// `silu(x·Gᵀ) · (x·Uᵀ)` for one token on Metal (see [`swiglu_source`]); `None` where it does not
/// apply (more than one token, other formats or numerics, not MSL). `KONYOK_UNFUSED=kq_swiglu` off.
pub fn swiglu_gemv(
    up: &QWeight,
    gate: &QWeight,
    x: &Tensor<2>,
    ctx: &KernelCtx,
) -> Result<Option<Tensor<2>>> {
    let [tokens, cols] = x.dims();
    let device = x.device();
    let (Some(fu), Some(fg)) = (KqFmt::of(up.format), KqFmt::of(gate.format)) else {
        return Ok(None);
    };
    if tokens != 1
        || !matches!(
            ctx.numerics,
            NumericsProfile::F32 | NumericsProfile::TorchF32
        )
        || up.rows != gate.rows
        || up.cols != cols
        || gate.cols != cols
        || up.rows == 0
        || x.dtype() != DType::F32
        || unfused("kq_swiglu")
    {
        return Ok(None);
    }
    let words = |w: &QWeight| match &w.device {
        Some(t) if t.device() == device => Some(t.clone()),
        _ => None,
    };
    let (Some(wu), Some(wg)) = (words(up), words(gate)) else {
        return Ok(None);
    };
    let xt = into_contiguous(to_cube_f(x.clone(), "swiglu_gemv")?);
    let client = xt.client.clone();
    if !tensor_ops::runs_msl(&client) {
        return Ok(None);
    }
    let wu = into_contiguous(to_cube(wu, &up.name)?);
    let wg = into_contiguous(to_cube(wg, &gate.name)?);
    let mid = konyok_backend::kernel_output(
        client.clone(),
        xt.device.clone(),
        [1, up.rows].into(),
        DType::F32,
    );
    kq_swiglu_into(
        [&wu, &wg, &xt],
        [&mid],
        [fu, fg],
        [cols, up.rows],
        [row_bytes(up.format, cols)?, row_bytes(gate.format, cols)?],
    )?;
    Ok(Some(Tensor::<2>::from_primitive::<CubeBackend>(mid)))
}

/// One weight of a hand-MSL k-quant launch: `(words, fmt, rows, row bytes)` (the private `Wt`'s
/// fields, by reference).
pub(crate) type KqW<'a> = (&'a CubeTensor, KqFmt, usize, usize);
/// M4-S6a, `q.kq_gemv` (M4-L33), a = `[nsg, k, tokens, then per weight fmt.id(), rows, rb,
/// tiles]` (`nsg = gemv_nsg_for(fmts)`, `tiles = gemv_tiles(fmt, rows, fmt.nr(), nsg)`); moved
/// from `launch_gemv` (`crates/konyok-quant/src/cube/kq.rs:1732–1771`, the
/// `client.launch` at :1762; `client = x.client`). `ws` = 1..=[`MAX_GROUPED`] weights,
/// `outs[i]` = `[tokens, rows_i]` f32 (contiguous), `x` contiguous `[tokens, k]` f32.
/// `launch_gemv` becomes: build the [`KqW`] tuples from its `&[Wt]`, call this; `run`
/// (:500–545) unchanged.
pub(crate) fn kq_gemv_into(
    x: &CubeTensor,
    ws: &[KqW<'_>],
    outs: &[&CubeTensor],
    k: usize,
    tokens: usize,
) -> Result<()> {
    let fmts: Vec<KqFmt> = ws.iter().map(|w| w.1).collect();
    let nsg = gemv_nsg_for(&fmts);
    let mut a: Vec<u32> = vec![nsg as u32, k as u32, tokens as u32];
    for w in ws {
        a.extend([
            w.1.id(),
            w.2 as u32,
            w.3 as u32,
            gemv_tiles(w.1, w.2, w.1.nr(), nsg) as u32,
        ]);
    }
    let _t = konyok_backend::ltrace::scope("q.kq_gemv", &a);
    let (entry, source) = gemv_source(&fmts, nsg);
    let client = x.client.clone();
    let mut info = vec![k as u64, tokens as u64];
    let mut tiles_all = 0usize;
    for w in ws {
        let tiles = gemv_tiles(w.1, w.2, w.1.nr(), nsg);
        tiles_all += tiles;
        info.extend([w.2 as u64, w.3 as u64, tiles as u64]);
    }
    let mut args = KernelArguments::new();
    for w in ws {
        args = args.with_buffer(w.0.handle.clone().binding());
    }
    args = args.with_buffer(x.handle.clone().binding());
    for o in outs {
        args = args.with_buffer(o.handle.clone().binding());
    }
    let kernel = MslKernel {
        name: "konyok_kq_gemv",
        entry,
        source,
        threads: u32_of(32 * nsg, "threads")?,
    };
    let gx = tiles_all.min(32_768);
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(gx, "row tiles")?,
            u32_of(tiles_all.div_ceil(gx), "row tiles")?,
            u32_of(tokens, "tokens")?,
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}
/// M4-S6b, `q.kq_gemm` (M4-L35), a = `[tile.ra, tile.rt, tile.sg, tile.ks, tile.db, mode, sg8,
/// f32x, split, k, tokens, then per weight fmt.id(), rows, rb, then splits]` (`tile`, `split`,
/// `splits` as the body settles them; `mode = xp.mode`, `f32x = xp.f32x`); moved from
/// `launch_gemm` (`crates/konyok-quant/src/cube/kq.rs:2212–2297`: the tile
/// settling, split-K, `gemm_source_split`, the `konyok_kq_gemm` launch at :2277 and the
/// `konyok_kq_splitk_sum` launches at :2283–2294 — one scope covers both kernels; the split partial
/// planes stay allocated inside, as now: `KONYOK_KQ_SPLITK` is off by default). `xp` from
/// `prepare` (:2177; its `konyok_to_half` / `konyok_split_hilo` launch is M4-S6e's
/// `tensor_ops::tops_x_into`), `outs[i]` = `[tokens, rows_i]` f32. `launch_gemm` becomes: the
/// tuples + this; `gemm_raw` and `run` unchanged.
pub(crate) fn kq_gemm_into(
    client: &cubecl::client::Client,
    xp: &PreparedX,
    tile: TopsTile,
    ws: &[KqW<'_>],
    outs: &[&CubeTensor],
) -> Result<()> {
    let (k, tokens) = (xp.k, xp.tokens);

    let sg8 = sg8_on(client);
    let mut tile = if sg8 { sg8_tile(tokens) } else { tile };
    while !k.is_multiple_of(tile.ks) {
        tile.ks /= 2;
    }
    if !tile.valid() || tile.ks < 16 {
        return Err(Error::InvalidInput(format!(
            "kq GEMM tile {tile:?} for k {k}"
        )));
    }
    let tiles_t = tokens.div_ceil(tile.rt);
    let tiles: Vec<usize> = ws.iter().map(|w| w.2.div_ceil(tile.ra)).collect();
    let tiles_r: usize = tiles.iter().sum();
    if tiles_t > 65_535 || tiles_r > 65_535 || ws.iter().any(|w| i32::try_from(w.2).is_err()) {
        return Err(Error::InvalidInput(format!(
            "kq GEMM too large: {tiles_r} row tiles x {k} x {tokens}"
        )));
    }
    let fmts: Vec<KqFmt> = ws.iter().map(|w| w.1).collect();
    if sg8 && sg8_smem(tile, xp.mode, true) > 32_768 {
        tile = TopsTile::new(64, 64, 4, 32, false);
    }
    if sg8 && sg8_layout(tile).is_none() {
        return Err(Error::InvalidInput(format!(
            "kq GEMM tile {tile:?}: no simdgroup 8x8 layout"
        )));
    }
    let splits = if sg8 {
        splitk(tiles_t * tiles_r, k, tile.ks)
    } else {
        1
    };
    let kz = k.div_ceil(splits).next_multiple_of(tile.ks);
    let splits = k.div_ceil(kz);
    let split = splits > 1
        && outs
            .iter()
            .zip(ws)
            .all(|(_, w)| (w.2 * tokens).is_multiple_of(4));
    let mode_id = match xp.mode {
        TopsMode::HiLo => 0,
        TopsMode::Half => 1,
        TopsMode::Int8 => 2,
    };
    let mut a: Vec<u32> = vec![
        tile.ra as u32,
        tile.rt as u32,
        tile.sg as u32,
        tile.ks as u32,
        u32::from(tile.db),
        mode_id,
        u32::from(sg8),
        u32::from(xp.f32x),
        u32::from(split),
        k as u32,
        tokens as u32,
    ];
    for w in ws {
        a.extend([w.1.id(), w.2 as u32, w.3 as u32]);
    }
    a.push(splits as u32);
    let _t = konyok_backend::ltrace::scope("q.kq_gemm", &a);
    let (entry, source) = gemm_source_split(tile, xp.mode, &fmts, sg8, xp.f32x, split);
    if xp.f32x && !(sg8 && xp.mode == TopsMode::Half) {
        return Err(Error::Internal(
            "kq GEMM: raw f32 activations need the Metal 3 half GEMM".into(),
        ));
    }
    if let Some(dir) = &knobs::kq::get().dump_msl {
        let _ = std::fs::write(
            std::path::Path::new(&dir).join(format!("{entry}.metal")),
            &source,
        );
    }
    let mut args = KernelArguments::new();
    for w in ws {
        args = args.with_buffer(w.0.handle.clone().binding());
    }
    args = args
        .with_buffer(xp.xa.clone().binding())
        .with_buffer(xp.inv.clone().binding());
    let parts: Vec<CubeTensor> = if split {
        let shapes: Vec<burn::tensor::Shape> =
            ws.iter().map(|w| [splits, tokens, w.2].into()).collect();
        konyok_backend::kernel_outputs(client.clone(), outs[0].device.clone(), &shapes, DType::F32)
    } else {
        outs.iter().map(|&o| o.clone()).collect()
    };
    for o in &parts {
        args = args.with_buffer(o.handle.clone().binding());
    }
    let mut info = vec![k as u64, tokens as u64];
    for (w, t) in ws.iter().zip(&tiles) {
        info.extend([w.2 as u64, w.3 as u64, *t as u64]);
    }
    if split {
        info.push(kz as u64);
    }
    let kernel = MslKernel {
        name: "konyok_kq_gemm",
        entry,
        source,
        threads: u32_of(32 * tile.sg, "threads")?,
    };
    client.launch(
        Box::new(kernel),
        CubeCount::Static(
            u32_of(tiles_t, "token tiles")?,
            u32_of(tiles_r, "row tiles")?,
            if split { u32_of(splits, "splits")? } else { 1 },
        ),
        args.with_info(MetadataBindingInfo::custom(info)),
    );
    if split {
        for ((p, o), w) in parts.iter().zip(outs).zip(ws) {
            let n4 = w.2 * tokens / 4;
            let groups = n4.div_ceil(256);
            let (gx, gy) = (groups.min(65_535), groups.div_ceil(65_535));
            let args = KernelArguments::new()
                .with_buffer(p.handle.clone().binding())
                .with_buffer(o.handle.clone().binding());
            let kernel = MslKernel {
                name: "konyok_kq_splitk_sum",
                entry: "konyok_kq_splitk_sum".into(),
                source: SPLITK_SUM_SRC.into(),
                threads: 256,
            };
            client.launch(
                Box::new(kernel),
                CubeCount::Static(u32_of(gx, "sum groups")?, u32_of(gy, "sum groups")?, 1),
                args.with_info(MetadataBindingInfo::custom(vec![n4 as u64, splits as u64])),
            );
        }
    }
    Ok(())
}
/// M4-S6c, `q.kq_swiglu` (M4-L36), a = `[fu.id(), fg.id(), nr, nsg, k, rows, rb[0], rb[1],
/// ksplit]` (`nsg = gemv_nsg_for(&[fu, fg])`, `nr = fu.nr().min(fg.nr())`, `ksplit =
/// swiglu_ksplit(fu, fg)`: it picks the grid); moved from `swiglu_gemv` (
/// `crates/konyok-quant/src/cube/kq.rs:2508–2555`: `swiglu_source` .. the `client.launch` at :2541;
/// `client = x.client`). `ins = [wu, wg, x]` (contiguous words; `x` one f32 token `[1, k]`),
/// `outs = [mid]` (`[1, rows]` f32); `rb = [up, gate]` = `row_bytes(<format>, k)`.
/// `swiglu_gemv` keeps every check, `into_contiguous` and the `mid` allocation.
pub(crate) fn kq_swiglu_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 1],
    [fu, fg]: [KqFmt; 2],
    [k, rows]: [usize; 2],
    rb: [usize; 2],
) -> Result<()> {
    let [wu, wg, x] = ins;
    let [mid] = outs;
    let nsg = gemv_nsg_for(&[fu, fg]);
    let nr = fu.nr().min(fg.nr());
    let a = vec![
        fu.id(),
        fg.id(),
        nr as u32,
        nsg as u32,
        k as u32,
        rows as u32,
        rb[0] as u32,
        rb[1] as u32,
        u32::from(swiglu_ksplit(fu, fg)),
    ];
    let _t = konyok_backend::ltrace::scope("q.kq_swiglu", &a);
    let client = x.client.clone();
    let (entry, source) = swiglu_source(fu, fg, nr, nsg);
    let info = vec![k as u64, rows as u64, rb[0] as u64, rb[1] as u64];
    let kernel = MslKernel {
        name: "konyok_kq_swiglu",
        entry,
        source,
        threads: u32_of(32 * nsg, "threads")?,
    };
    client.launch(
        Box::new(kernel),
        super::exact_count(
            if swiglu_ksplit(fu, fg) {
                rows.div_ceil(nr)
            } else {
                rows.div_ceil(nr * nsg)
            },
            "swiglu row tiles",
        )?,
        KernelArguments::new()
            .with_buffer(wu.handle.clone().binding())
            .with_buffer(wg.handle.clone().binding())
            .with_buffer(x.handle.clone().binding())
            .with_buffer(mid.handle.clone().binding())
            .with_info(MetadataBindingInfo::custom(info)),
    );
    Ok(())
}
/// M4-S6d, `q.add_rms_norm` (M4-L37), a = `[n, has_b, eps, rows]` (the info words, then the
/// grid's row count); moved from the MSL branch of `add_rms_norm` (
/// `crates/konyok-quant/src/cube/kq.rs:2383–2457`, the `client.launch` at :2440–2452; `client =
/// a.client`). `ins = [a, b, w]` (`b` = `a` when `!has_b`, unread), `outs = [s, y]` (`s` = `y`
/// when `!has_b`, unwritten), all f32 contiguous `[rows, n]` (`w` `[n]`). `add_rms_norm` keeps
/// its checks, the portable branch (`moe_cube::add_rms_norm`, S7) and the allocations.
pub(crate) fn add_rms_norm_into(
    ins: [&CubeTensor; 3],
    outs: [&CubeTensor; 2],
    [rows, n]: [usize; 2],
    eps: f32,
    has_b: bool,
) -> Result<()> {
    let _t = konyok_backend::ltrace::scope(
        "q.add_rms_norm",
        &[n as u32, u32::from(has_b), eps.to_bits(), rows as u32],
    );
    let [a, b, w] = ins;
    let [s, y] = outs;
    let client = a.client.clone();
    let kernel = MslKernel {
        name: "konyok_add_rms_norm",
        entry: "konyok_add_rms_norm".into(),
        source: ADD_NORM_SRC.into(),
        threads: ADD_NORM_THREADS,
    };
    let b_bind = b.handle.clone().binding();
    let s_bind = s.handle.clone().binding();
    client.launch(
        Box::new(kernel),
        super::exact_count(rows, "add_rms_norm rows")?,
        KernelArguments::new()
            .with_buffer(a.handle.clone().binding())
            .with_buffer(b_bind)
            .with_buffer(w.handle.clone().binding())
            .with_buffer(s_bind)
            .with_buffer(y.handle.clone().binding())
            .with_info(MetadataBindingInfo::custom(vec![
                n as u64,
                u64::from(has_b),
                u64::from(eps.to_bits()),
            ])),
    );
    Ok(())
}
#[cfg(test)]
#[path = "kq_s6_tests.rs"]
mod s6_tests;
#[cfg(test)]
mod msl_dump {
    /// `KONYOK_KQ_DUMP_MSL=<dir>`: writes a GEMV and a GEMM source per format for an offline
    /// compile check (no device needed).
    #[test]
    fn dump_sources() {
        let Some(dir) = crate::knobs::kq::get()
            .dump_msl
            .as_ref()
            .map(|d| d.display().to_string())
        else {
            return;
        };
        std::fs::create_dir_all(&dir).unwrap_or(());
        std::fs::write(format!("{dir}/kq_prelude.metal"), super::gen_src()).unwrap_or(());

        use super::KqFmt::{Q3K, Q6K, Q8_0};
        for (e, s) in [
            super::swiglu_source(Q8_0, Q8_0, 2, 4),
            super::swiglu_source(Q8_0, Q6K, 1, 2),
            super::gemv_source(&[Q8_0, Q6K, Q3K], 2),
        ] {
            std::fs::write(format!("{dir}/{e}.metal"), s).unwrap_or(());
        }
        std::fs::write(format!("{dir}/gen_src.metal"), super::gen_src()).unwrap_or(());
        for f in super::ALL_FMTS {
            let (e, s) = super::gemv_source(&[f], 2);
            std::fs::write(format!("{dir}/{e}.metal"), s).unwrap_or(());
            let tile = super::TopsTile::for_shape(256, 1024);
            let (e, s) = super::gemm_source(tile, super::TopsMode::Half, &[f]);
            std::fs::write(format!("{dir}/{e}.metal"), s).unwrap_or(());
        }
    }
}
#[cfg(test)]
mod sg8_tests {
    use super::*;
    use crate::cube::kq_gemv_cube::{GemvFmt, dequant_row, random_weight};
    use burn::tensor::{Int, Tensor as BTensor, TensorData};
    use burn_cubecl::CubeBackend;
    /// The Metal 3 GEMM (simdgroup 8×8) against the f64 dot of the staged (half) weights, per
    /// format, full and partial tiles, half and hi/lo activations: within the activations' half
    /// rounding (half), f32-accurate (hi/lo; up to the staging's own rounding of `d·q − m`). Where the
    /// device has tensor ops, also against the tensor-op GEMM.
    #[test]
    fn sg8_gemm_matches_the_reference() {
        let Some(dev) = konyok_backend::open(&"metal:0".parse().unwrap()).ok() else {
            return;
        };
        let probe = BTensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
        let client = probe.try_into_primitive::<CubeBackend>().unwrap().client;
        if !tensor_ops::runs_msl(&client) {
            eprintln!("no MSL device: skipped");
            return;
        }
        let tops = tensor_ops::has_tensor_ops(&client);
        let mut rng = konyok_kernel::Rng(11);
        let read = |t: CubeTensor| {
            BTensor::<2>::from_primitive::<CubeBackend>(t)
                .into_data()
                .try_into_vec_as::<f32>()
                .unwrap()
        };
        for (kf, gf) in [
            (KqFmt::Q8_0, GemvFmt::Q8_0),
            (KqFmt::Q4K, GemvFmt::Q4K),
            (KqFmt::Q5K, GemvFmt::Q5K),
            (KqFmt::Q6K, GemvFmt::Q6K),
        ] {
            for (rows, k, tokens) in [
                (128usize, 512usize, 64usize),
                (200, 768, 77),
                (64, 256, 9),
                (96, 4352, 33),
            ] {
                let bytes = random_weight(&mut rng, gf, rows, k);
                let x = rng.activations(tokens * k);
                let w: CubeTensor = super::super::upload_words(&bytes, &dev)
                    .try_into_primitive::<CubeBackend>()
                    .unwrap();
                let xt: CubeTensor =
                    BTensor::<2>::from_data(TensorData::new(x.clone(), [tokens, k]), &dev)
                        .try_into_primitive::<CubeBackend>()
                        .unwrap();
                let rb = bytes.len() / rows;
                let wd: Vec<Vec<f64>> = (0..rows)
                    .map(|r| {
                        dequant_row(gf, &bytes[r * rb..(r + 1) * rb])
                            .into_iter()
                            .map(|v| f64::from(half::f16::from_f64(v).to_f32()))
                            .collect()
                    })
                    .collect();
                for mode in [TopsMode::Half, TopsMode::HiLo] {
                    let got = read(
                        with_sg8(true, || {
                            gemm_raw(&client, kf, &w, &xt, rows, k, tokens, mode)
                        })
                        .unwrap(),
                    );
                    let tol = if mode == TopsMode::Half { 2e-3 } else { 2e-6 };
                    let mut worst = 0f64;
                    for t in 0..tokens {
                        for r in 0..rows {
                            let (mut e, mut m) = (0f64, 0f64);
                            for c in 0..k {
                                let p = wd[r][c] * f64::from(x[t * k + c]);
                                e += p;
                                m += p.abs();
                            }
                            worst =
                                worst.max((f64::from(got[t * rows + r]) - e).abs() / m.max(1e-30));
                        }
                    }
                    assert!(
                        worst < tol,
                        "{kf:?} {rows}x{k} t{tokens} {mode:?}: rel error {worst:.2e}"
                    );
                    if tops {
                        let want = read(
                            with_sg8(false, || {
                                gemm_raw(&client, kf, &w, &xt, rows, k, tokens, mode)
                            })
                            .unwrap(),
                        );
                        let d = got
                            .iter()
                            .zip(&want)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max);
                        eprintln!(
                            "{kf:?} {rows}x{k} t{tokens} {mode:?}: rel {worst:.1e}, max |sg8 - tops| {d:.1e}"
                        );
                    }
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// Writes the generated GEMM / GEMV sources to `KONYOK_KQ_MSL_OUT` (for an offline compile check;
    /// no device needed). Without the variable it only checks that the generation runs.
    #[test]
    fn kq_sources_generate() {
        let out = crate::knobs::kq::get().msl_out.clone();
        let fmts: [&[KqFmt]; 3] = [
            &[KqFmt::Q4K],
            &[KqFmt::Q8_0, KqFmt::Q6K, KqFmt::Q4K],
            &[KqFmt::Q5K, KqFmt::Q6K],
        ];
        for f in fmts {
            for tile in [
                TopsTile::new(64, 64, 4, 32, false),
                TopsTile::new(128, 64, 4, 32, false),
                TopsTile::new(64, 64, 4, 64, true),
            ] {
                for mode in [TopsMode::Half, TopsMode::HiLo] {
                    let (entry, src) = gemm_source(tile, mode, f);
                    assert!(src.contains(&entry));
                    if let Some(d) = &out {
                        std::fs::write(
                            std::path::Path::new(d).join(format!("{entry}.metal")),
                            &src,
                        )
                        .unwrap();
                    }
                }
            }
            let (entry, src) = gemv_source(f, 2);
            if let Some(d) = &out {
                std::fs::write(std::path::Path::new(d).join(format!("{entry}.metal")), &src)
                    .unwrap();
            }
            assert!(src.contains(&entry));
        }
    }
}