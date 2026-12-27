// SPDX-License-Identifier: Apache-2.0

//! Group `quant.plain` (Appendix A): plain-weight kernels and the portable Q8_0 / universal
//! paths (`cube/{plain, mmq, q8f, skinny, universal}.rs`). `KONYOK_GEMV_Q8`, `KONYOK_PLAIN_GEMV`
//! and `KONYOK_PLAIN_ACC` are read by konyok-ops / konyok-gdn too: they live in `ops.kernels`.

use konyok_config::Knobs;

/// Plain-weight, Q8_0 fast-mode and universal kernel choice.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "quant.plain")]
pub struct Plain {
    /// Plain GEMM path: `cubek`, `exact` / `f64`, `tiled`, `tiled16`, `reg` (unset = by runtime).
    #[knob(legacy = "KONYOK_PLAIN_GEMM", rule = "parse")]
    pub gemm: Option<String>,
    /// Several plain weights in one launch.
    #[knob(default = true, legacy = "KONYOK_PLAIN_MANY", rule = "not0")]
    pub many: bool,
    /// Q8_0 fast-mode GEMV shape (`Q8fShape::parse`).
    #[knob(legacy = "KONYOK_Q8F", rule = "parse")]
    pub q8f: Option<String>,
    /// Prefill GEMM on int8 activations (unset = on CUDA with the int8 MMA, and in place of the universal GEMM on Metal 4 tensor ops; `exact` = off).
    #[knob(legacy = "KONYOK_GEMM_Q8", rule = "map", map = [("1", "true"), ("on", "true"), ("q8", "true"),
           ("0", "false"), ("off", "false"), ("exact", "false")])]
    pub gemm_q8: Option<bool>,
    /// Int8 MMA GEMM launch shape (`MmqShape::parse`).
    #[knob(legacy = "KONYOK_MMQ", rule = "parse")]
    pub mmq: Option<String>,
    /// The skinny GEMM for few tokens.
    #[knob(default = true, legacy = "KONYOK_SKINNY", rule = "not0")]
    pub skinny: bool,
    /// Universal kernel selection (`UniSelect::parse`; unset = auto).
    #[knob(legacy = "KONYOK_UNIVERSAL", rule = "parse")]
    pub universal: Option<String>,
    /// Universal kernels use hardware f16 where supported (`false`: the int path).
    #[knob(default = true, legacy = "KONYOK_UNI_F16", rule = "map", map = [("int", "false")])]
    pub uni_f16: bool,
    /// Forced universal GEMM shape (`GemmShape::parse`).
    #[knob(legacy = "KONYOK_UNI_GEMM", rule = "parse")]
    pub uni_gemm: Option<String>,
    /// Forced universal GEMV shape (`GemvShape::parse`).
    #[knob(legacy = "KONYOK_UNI_GEMV", rule = "parse")]
    pub uni_gemv: Option<String>,
    /// The universal kernels' shapes are tuned.
    #[knob(default = true, legacy = "KONYOK_UNI_TUNE", rule = "not0")]
    pub uni_tune: bool,
}

/// The process's `quant.plain` (read once).
pub fn get() -> &'static Plain {
    static S: std::sync::OnceLock<&'static Plain> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Plain>)
}
