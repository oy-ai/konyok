// SPDX-License-Identifier: Apache-2.0

//! Group `ops.kernels` (Appendix A): the fused norm / producer kernels of `cube.rs` and `q8.rs`,
//! and the switches konyok-ops shares with konyok-quant and konyok-gdn (`KONYOK_GEMV_Q8`, `KONYOK_PLAIN_GEMV`,
//! `KONYOK_PLAIN_ACC`: one knob each, read by every crate that needs it).

use konyok_config::Knobs;

/// Fused norm / producer kernels and the shared plain / Q8_0 GEMV switches.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "ops.kernels")]
pub struct Kernels {
    /// Norm prefetch: the column-prefetch depth (0-3; unset = 3), and `1` also issues every load
    /// of the Hadamard norm up front (each site keeps its reading).
    #[knob(legacy = "KONYOK_NORM_PF", rule = "parse")]
    pub norm_pf: Option<String>,
    /// Hadamard blocks per cube of the norm + Hadamard kernel (unset = by rows).
    #[knob(legacy = "KONYOK_NORM_HAD_BPC", rule = "parse")]
    pub norm_had_bpc: Option<usize>,
    /// The gated RMSNorm always runs 256 units per cube.
    #[knob(default = false, legacy = "KONYOK_NORM_GATED_256", rule = "set")]
    pub norm_gated_256: bool,
    /// The fused RMSNorm reduces over planes (`false`: shared memory).
    #[knob(default = true, legacy = "KONYOK_NGPT_PLANE", rule = "not0")]
    pub ngpt_plane: bool,
    /// Fused producers write Q8_1 codes where the Q8_0 fast GEMV runs.
    #[knob(default = true, legacy = "KONYOK_Q8_FUSE", rule = "not0")]
    pub q8_fuse: bool,
    /// Q8_0 fast-mode GEMV (unset = on CUDA only); konyok-quant's `q8f::fast_on` reads it too.
    #[knob(legacy = "KONYOK_GEMV_Q8", rule = "map", map = [("1", "true"), ("on", "true"), ("q8", "true"),
           ("0", "false"), ("off", "false"), ("exact", "false")])]
    pub gemv_q8: Option<bool>,
    /// Plain GEMV: `shared` (konyok-quant: the shared-memory kernel), `exact` / `f64` (the exact
    /// accumulator on CUDA too); each site keeps its words.
    #[knob(legacy = "KONYOK_PLAIN_GEMV", rule = "parse")]
    pub plain_gemv: Option<String>,
    /// Plain GEMM / GEMV accumulator (unset = by profile and runtime); konyok-quant and konyok-gdn read it.
    #[knob(words = ["f32", "f64"], legacy = "KONYOK_PLAIN_ACC", rule = "parse")]
    pub plain_acc: Option<String>,
}

/// The process's `ops.kernels` (read once).
pub fn get() -> &'static Kernels {
    static S: std::sync::OnceLock<&'static Kernels> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Kernels>)
}
