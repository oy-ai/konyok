// SPDX-License-Identifier: Apache-2.0

//! Group `quant.kq` (Appendix A): the k-quant Metal kernels and their `#[cube]` ports
//! (`cube/{kq, kq_cube, kq_gemv_cube, kq_gemv_iq}.rs`).

use konyok_config::Knobs;
use std::path::PathBuf;

/// k-quant GEMV / GEMM shapes and kernel choice.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "quant.kq")]
pub struct Kq {
    /// Directory the generated GEMM sources are written to (offline compile check).
    #[knob(legacy = "KONYOK_KQ_DUMP_MSL", rule = "parse")]
    pub dump_msl: Option<PathBuf>,
    /// Directory for the generated sources of the `kq_sources_generate` test.
    #[knob(env_only, legacy = "KONYOK_KQ_MSL_OUT", rule = "parse")]
    pub msl_out: Option<PathBuf>,
    /// GEMV rows per simdgroup, F32.
    #[knob(default = 2, range = 1..=8, legacy = "KONYOK_KQ_NR_F32", rule = "parse")]
    pub nr_f32: u32,
    /// GEMV rows per simdgroup, the generic formats.
    #[knob(default = 2, range = 1..=8, legacy = "KONYOK_KQ_NR_GEN", rule = "parse")]
    pub nr_gen: u32,
    /// GEMV rows per simdgroup, MXFP4.
    #[knob(default = 2, range = 1..=8, legacy = "KONYOK_KQ_NR_MXFP4", rule = "parse")]
    pub nr_mxfp4: u32,
    /// GEMV rows per simdgroup, Q3_K.
    #[knob(default = 2, range = 1..=8, legacy = "KONYOK_KQ_NR_Q3K", rule = "parse")]
    pub nr_q3k: u32,
    /// GEMV rows per simdgroup, Q4_K.
    #[knob(default = 2, range = 1..=8, legacy = "KONYOK_KQ_NR_Q4K", rule = "parse")]
    pub nr_q4k: u32,
    /// GEMV rows per simdgroup, Q5_K.
    #[knob(default = 1, range = 1..=8, legacy = "KONYOK_KQ_NR_Q5K", rule = "parse")]
    pub nr_q5k: u32,
    /// GEMV rows per simdgroup, Q6_K.
    #[knob(default = 1, range = 1..=8, legacy = "KONYOK_KQ_NR_Q6K", rule = "parse")]
    pub nr_q6k: u32,
    /// GEMV rows per simdgroup, Q8_0.
    #[knob(default = 1, range = 1..=8, legacy = "KONYOK_KQ_NR_Q8", rule = "parse")]
    pub nr_q8: u32,
    /// GEMV simdgroups per threadgroup.
    #[knob(default = 2, range = 1..=8, legacy = "KONYOK_KQ_NSG", rule = "parse")]
    pub nsg: u32,
    /// GEMV simdgroups per threadgroup for K-split formats.
    #[knob(default = 4, range = 1..=8, legacy = "KONYOK_KQ_NSG_KS", rule = "parse")]
    pub nsg_ks: u32,
    /// Q8_0 GEMV: two blocks per iteration, all loads first.
    #[knob(default = false, legacy = "KONYOK_KQ_Q8U2", rule = "is1")]
    pub q8u2: bool,
    /// Q8_0 GEMV loads a lane's quants as half-words (`false`: bytes).
    #[knob(default = true, legacy = "KONYOK_KQ_Q8V", rule = "not0")]
    pub q8v: bool,
    /// Metal 3 half GEMM reads raw f32 activations.
    #[knob(default = false, legacy = "KONYOK_KQ_SG_F32X", rule = "is1")]
    pub sg_f32x: bool,
    /// Metal 3 GEMM tile (`TopsTile::parse`).
    #[knob(legacy = "KONYOK_KQ_SG_TILE", rule = "parse")]
    pub sg_tile: Option<String>,
    /// Halves of padding per staged weight row of the Metal 3 GEMM (multiple of 8; unset = 24).
    #[knob(range = 0..=64, legacy = "KONYOK_KQ_SG_WPAD", rule = "parse")]
    pub sg_wpad: Option<u32>,
    /// Halves of padding per transposed activation row of the Metal 3 GEMM (multiple of 8; unset = 8).
    #[knob(range = 0..=64, legacy = "KONYOK_KQ_SG_XPAD", rule = "parse")]
    pub sg_xpad: Option<u32>,
    /// Metal 3 GEMM transposes the activations.
    #[knob(default = true, legacy = "KONYOK_KQ_SG_XT", rule = "not0")]
    pub sg_xt: bool,
    /// Forced K splits of the Metal 3 GEMM on small grids (unset = 1).
    #[knob(range = 1..=65536, legacy = "KONYOK_KQ_SPLITK", rule = "parse")]
    pub splitk: Option<u32>,
    /// Weight staging of the GEMM: 0 scalar, 1 vectorised, 2 constant (diagnostic), 3 vectorised
    /// 32 per thread, 4 the default.
    #[knob(default = 4, range = 0..=4, legacy = "KONYOK_KQ_STAGE", rule = "parse")]
    pub stage: u32,
    /// GEMM tile (`TopsTile::parse`).
    #[knob(legacy = "KONYOK_KQ_TILE", rule = "parse")]
    pub tile: Option<String>,
    /// `#[cube]` ports: `true` every one, `false` none (hand MSL); unset = each path's default.
    #[knob(legacy = "KONYOK_KQ_CUBE", rule = "map", map = [("1", "true"), ("0", "false")])]
    pub cube: Option<bool>,
    /// Double-buffered stages of the `#[cube]` Q4_K GEMM where they fit.
    #[knob(default = false, legacy = "KONYOK_KQ_CUBE_DB", rule = "is1")]
    pub cube_db: bool,
    /// Forced `#[cube]` GEMV config (`GemvCfg::parse`).
    #[knob(legacy = "KONYOK_KQ_GEMV", rule = "parse")]
    pub gemv: Option<String>,
    /// DeepSeek GEMV tables in Metal `constant` memory.
    #[knob(default = true, legacy = "KONYOK_DSK_CONST", rule = "not0")]
    pub dsk_const: bool,
    /// Forced DeepSeek GEMV config (`DskCfg::parse`).
    #[knob(legacy = "KONYOK_DSK_GEMV", rule = "parse")]
    pub dsk_gemv: Option<String>,
}

/// The process's `quant.kq` (read once).
pub fn get() -> &'static Kq {
    static S: std::sync::OnceLock<&'static Kq> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Kq>)
}
