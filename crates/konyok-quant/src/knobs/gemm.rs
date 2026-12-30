// SPDX-License-Identifier: Apache-2.0

//! Group `quant.gemm` (Appendix A): the prefill GEMMs (`cube/mod.rs`, `cube/tensor_ops.rs`).

use konyok_config::Knobs;

/// Prefill GEMM kernel choice and tiles.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "quant.gemm")]
pub struct Gemm {
    /// Int8 MMA GEMM where the device has it.
    #[knob(default = false, legacy = "KONYOK_QGEMM_MMA", rule = "is1")]
    pub mma: bool,
    /// F32-mode GEMM on 8×8×8 f32 cooperative matrices where available.
    #[knob(default = true, legacy = "KONYOK_QGEMM_SG", rule = "not0")]
    pub sg: bool,
    /// Tile of the f32 cooperative-matrix GEMM, `ft,fr,sg_t,sg_r` (the site keeps its parser).
    #[knob(legacy = "KONYOK_QGEMM_SG_TILE", rule = "parse")]
    pub sg_tile: Option<String>,
    /// No effect; kept so that older configs start.
    #[knob(default = true, legacy = "KONYOK_HALF_XT", rule = "not0")]
    pub half_xt: bool,
    /// Loads in flight of the Q8_0 fast GEMV (0 = the plain plane GEMV).
    #[knob(default = 0, range = 0..=4, legacy = "KONYOK_Q8_DEPTH", rule = "parse")]
    pub q8_depth: u32,
    /// Q8_0 launches on the portable kernels: `gemm`, `gemv` (comma list; unset = `gemm`).
    #[knob(legacy = "KONYOK_Q8_UNI", rule = "parse")]
    pub q8_uni: Option<String>,
    /// Tensor-op GEMM: `int8`, `half`, `hilo`, `half-big`, `off` (`TopsSelect::parse`).
    #[knob(legacy = "KONYOK_QGEMM_TOPS", rule = "parse")]
    pub tops: Option<String>,
    /// One launch for a group of tensor-op GEMMs.
    #[knob(default = true, legacy = "KONYOK_QGEMM_TOPS_GROUP", rule = "not0")]
    pub tops_group: bool,
    /// Tensor-op GEMM tile (`TopsTile::parse`).
    #[knob(legacy = "KONYOK_QGEMM_TOPS_TILE", rule = "parse")]
    pub tops_tile: Option<String>,
    /// Tensor-op GEMM tile for long K (`TopsTile::parse`).
    #[knob(legacy = "KONYOK_QGEMM_TOPS_TILE_LONG", rule = "parse")]
    pub tops_tile_long: Option<String>,
    /// The interleaved hi/lo tensor-op GEMM of r3-int1 (A/B).
    #[knob(default = false, legacy = "KONYOK_QGEMM_TOPS_V1", rule = "is1")]
    pub tops_v1: bool,
    /// Tile of the int8 tensor-op GEMM, `ra,rt,sg` (the site keeps its parser).
    #[knob(legacy = "KONYOK_QGEMM_I8_TILE", rule = "parse")]
    pub i8_tile: Option<String>,
    /// Tokens per thread of the plain tensor-op GEMM (1, 2, 4, 8; unset = 1).
    #[knob(range = 1..=8, legacy = "KONYOK_PLAIN_TPT", rule = "parse")]
    pub plain_tpt: Option<u32>,
}

/// The process's `quant.gemm` (read once).
pub fn get() -> &'static Gemm {
    static S: std::sync::OnceLock<&'static Gemm> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Gemm>)
}
