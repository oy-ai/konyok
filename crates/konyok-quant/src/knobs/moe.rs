// SPDX-License-Identifier: Apache-2.0

//! Group `quant.moe` (Appendix A): the MoE GEMV / GEMM-id kernels (`cube/{moe, moe_cube}.rs`).

use konyok_config::Knobs;

/// MoE kernel choice and tiles.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "quant.moe")]
pub struct Moe {
    /// Cap of the GEMM-id token-tile grid width (0 or unset = every tile).
    #[knob(legacy = "KONYOK_MOE_GRIDX", rule = "parse")]
    pub gridx: Option<usize>,
    /// The portable MoE kernels where the MSL ones would run.
    #[knob(default = false, legacy = "KONYOK_MOE_PORTABLE", rule = "is1")]
    pub portable: bool,
    /// Token tile rows of the GEMM-id (unset = by the expected count).
    #[knob(legacy = "KONYOK_MOE_RT", rule = "parse")]
    pub rt: Option<usize>,
    /// Metal 3 GEMM-id tile, `ra,rt,sg[,ks]` (`TopsTile::parse`).
    #[knob(legacy = "KONYOK_MOE_SG_TILE", rule = "parse")]
    pub sg_tile: Option<String>,
    /// GEMM-id tile (`TopsTile::parse`).
    #[knob(legacy = "KONYOK_MOE_TILE", rule = "parse")]
    pub tile: Option<String>,
    /// Portable GEMM-id tile, `T,R,pt,pr,ks[,m,n,k]` (`GemmShape::parse`).
    #[knob(legacy = "KONYOK_MOE_CTILE", rule = "parse")]
    pub ctile: Option<String>,
    /// Portable GEMV launch shape, `groups,rpc` (the site keeps its parser; unset = 4,2).
    #[knob(legacy = "KONYOK_MOE_GEMV", rule = "parse")]
    pub gemv: Option<String>,
    /// Down GEMV with the slots in parallel: rows per cube 1, 2, 4 (0 or unset = off).
    #[knob(range = 0..=4, legacy = "KONYOK_MOE_GEMV_PS", rule = "parse")]
    pub gemv_ps: Option<u32>,
    /// Down GEMV slots per load step: 1, 2, 4, 8 (unset = 1).
    #[knob(range = 1..=8, legacy = "KONYOK_MOE_GEMV_SU", rule = "parse")]
    pub gemv_su: Option<u32>,
    /// GEMM-id on int8 dots (unset = on Vulkan only; `false` = the exact half GEMM).
    #[knob(legacy = "KONYOK_MOE_INT8", rule = "map", map = [("1", "true"), ("0", "false")])]
    pub int8: Option<bool>,
    /// Q8S GEMM-id shapes `t,tm[,t2,tm2]`, or `0` = off (the site keeps its parser).
    #[knob(legacy = "KONYOK_MOE_Q8S", rule = "parse")]
    pub q8s: Option<String>,
    /// Q8S GEMM-id stages one 256-value block at a time for K = 512.
    #[knob(default = false, legacy = "KONYOK_MOE_Q8S_BPS", rule = "is1")]
    pub q8s_bps: bool,
    /// 128-bit weight staging of the int8 GEMM-id where blocks are aligned.
    #[knob(default = true, legacy = "KONYOK_MOE_Q8VEC", rule = "not0")]
    pub q8vec: bool,
    /// Int8 GEMM-id tile `T,R,ks[,tm]` (the site keeps its parser).
    #[knob(legacy = "KONYOK_MOE_QTILE", rule = "parse")]
    pub qtile: Option<String>,
    /// Portable dense Q8_0 GEMM tile (`GemmShape::parse`).
    #[knob(legacy = "KONYOK_Q8_CTILE", rule = "parse")]
    pub q8_ctile: Option<String>,
    /// Dense Q8_0 GEMM stores fragments straight to the output (`false`: through shared memory).
    #[knob(default = true, legacy = "KONYOK_Q8_DIRECT", rule = "not0")]
    pub q8_direct: bool,
}

/// The process's `quant.moe` (read once).
pub fn get() -> &'static Moe {
    static S: std::sync::OnceLock<&'static Moe> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Moe>)
}
