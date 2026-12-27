// SPDX-License-Identifier: Apache-2.0

//! Group `gdn.kernels` (Appendix A): the GDN kernels (`cube_kernels/imp.rs`).

use konyok_config::Knobs;

/// GDN kernel choice and launch shape.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "gdn.kernels")]
pub struct Kernels {
    /// Gate GEMV issues every load up front (`false`: a load per pair).
    #[knob(default = true, legacy = "KONYOK_GDN_GATE_PRELOAD", rule = "not0")]
    pub gate_preload: bool,
    /// Wide-plane GDN step kernels.
    #[knob(default = true, legacy = "KONYOK_GDN_WIDE", rule = "not0")]
    pub wide: bool,
    /// Chunked step tile `w,r,tl`, or `0` / `off` (the site keeps its parser; unset = 4,8,16).
    #[knob(legacy = "KONYOK_GDN_TILE", rule = "parse")]
    pub tile: Option<String>,
    /// Planes per cube of the decode step: 1..32, powers of 2 (unset = the most that fit).
    #[knob(legacy = "KONYOK_GDN_DECODE_PLANES", rule = "parse")]
    pub decode_planes: Option<usize>,
    /// Fused conv + QKV split.
    #[knob(default = true, legacy = "KONYOK_CONV_QKV", rule = "not0")]
    pub conv_qkv: bool,
}

/// The process's `gdn.kernels` (read once).
pub fn get() -> &'static Kernels {
    static S: std::sync::OnceLock<&'static Kernels> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Kernels>)
}
