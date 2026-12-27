// SPDX-License-Identifier: Apache-2.0

//! Group `quant.gemv` (Appendix A): the decode GEMV launch shape (`cube/mod.rs`).

use konyok_config::Knobs;

/// Decode GEMV kernel choice and launch shape.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "quant.gemv")]
pub struct Gemv {
    /// Forced GEMV kernel (`GemvKernel::parse`; unset or not understood = auto).
    #[knob(legacy = "KONYOK_QGEMV", rule = "parse")]
    pub force: Option<String>,
    /// Pair steps per loop iteration of the pair GEMV (1, 2, 4, 8, 16; unset = 1).
    #[knob(range = 1..=16, legacy = "KONYOK_QGEMV_DEPTH", rule = "parse")]
    pub depth: Option<u32>,
    /// K slices per row group of the pair GEMV (1, 2, 4, 8, 16; unset = by shape).
    #[knob(range = 1..=16, legacy = "KONYOK_QGEMV_KSPLIT", rule = "parse")]
    pub ksplit: Option<u32>,
    /// Two weight loads plus a scale shuffle per row and pair step (`lv`).
    #[knob(default = true, legacy = "KONYOK_QGEMV_LV", rule = "not0")]
    pub lv: bool,
    /// Rolling prefetch in the multi-weight pair GEMV.
    #[knob(default = false, legacy = "KONYOK_QGEMV_PF_M", rule = "is1")]
    pub pf_m: bool,
    /// Rolling prefetch in the single-weight pair GEMV.
    #[knob(default = true, legacy = "KONYOK_QGEMV_PF_S", rule = "not0")]
    pub pf_s: bool,
    /// Planes per cube of the pair GEMV (1, 2, 4, 8, 16; unset = 2).
    #[knob(range = 1..=16, legacy = "KONYOK_QGEMV_PLANES", rule = "parse")]
    pub planes: Option<u32>,
    /// Rows from which the pair GEMV takes the reference rows per plane.
    #[knob(default = 32768, legacy = "KONYOK_QGEMV_RPW4_FROM", rule = "parse")]
    pub rpw4_from: usize,
    /// Rows per plane of the multi-weight pair GEMV below `rpw4_from` (1, 2, 4, 8; unset = 4).
    #[knob(range = 1..=8, legacy = "KONYOK_QGEMV_RPW_MID_M", rule = "parse")]
    pub rpw_mid_m: Option<u32>,
    /// Rows per plane of the single-weight pair GEMV below `rpw4_from` (1, 2, 4, 8; unset = 4).
    #[knob(range = 1..=8, legacy = "KONYOK_QGEMV_RPW_MID_S", rule = "parse")]
    pub rpw_mid_s: Option<u32>,
    /// Rows per plane of the pair GEMV for several tokens (1, 2, 4, 8; unset = 2).
    #[knob(range = 1..=8, legacy = "KONYOK_QGEMV_RPW_VERIFY", rule = "parse")]
    pub rpw_verify: Option<u32>,
    /// 32-lane segments of wider planes run the plane GEMV.
    #[knob(default = true, legacy = "KONYOK_QGEMV_SEG32", rule = "not0")]
    pub seg32: bool,
}

/// The process's `quant.gemv` (read once).
pub fn get() -> &'static Gemv {
    static S: std::sync::OnceLock<&'static Gemv> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Gemv>)
}
