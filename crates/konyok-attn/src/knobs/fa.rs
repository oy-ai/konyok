// SPDX-License-Identifier: Apache-2.0

//! Group `attn.fa` (Appendix A): the flash attention kernels (`cube.rs`, `msl_fa*.rs`).

use konyok_config::Knobs;

/// Flash attention kernel choice and launch shape.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "attn.fa")]
pub struct Fa {
    /// Tensor-op prefill flash attention: `1` / `on`, `0` / `off` (each site keeps its words; unset = by runtime).
    #[knob(legacy = "KONYOK_FA_MMA", rule = "parse")]
    pub mma: Option<String>,
    /// Rows per block of the cooperative-matrix prefill attention (64 or 128).
    #[knob(default = 128, legacy = "KONYOK_FA_MMA_ROWS", rule = "parse")]
    pub mma_rows: usize,
    /// Fewest queries for the cooperative-matrix prefill attention.
    #[knob(default = 16, legacy = "KONYOK_FA_MMA_MIN", rule = "parse")]
    pub mma_min: usize,
    /// Target cubes of the tensor-op attention (unset = each kernel's default: 80 / 328).
    #[knob(legacy = "KONYOK_FA_MMA_CUBES", rule = "parse")]
    pub mma_cubes: Option<usize>,
    /// Debug mode word of the cooperative-matrix prefill kernel.
    #[knob(default = 0, legacy = "KONYOK_FA_MMA_DBG", rule = "parse")]
    pub mma_dbg: usize,
    /// Heads per cube of the CUDA tensor-core attention (clamped to 1..=8).
    #[knob(default = 3, legacy = "KONYOK_FA_MMA_HEADS", rule = "parse")]
    pub mma_heads: usize,
    /// Shortest key split of the CUDA tensor-core attention.
    #[knob(default = 256, legacy = "KONYOK_FA_MMA_MINLEN", rule = "parse")]
    pub mma_minlen: usize,
    /// Fewest queries for the CUDA tensor-core attention.
    #[knob(default = 16, legacy = "KONYOK_FA_MMA_MINQ", rule = "parse")]
    pub mma_minq: usize,
    /// Query block of the Metal 4 tensor-op attention.
    #[knob(default = 16, legacy = "KONYOK_FA_MMA_QB", rule = "parse")]
    pub mma_qb: usize,
    /// Key block of the Metal 4 tensor-op attention.
    #[knob(default = 64, legacy = "KONYOK_FA_MMA_C", rule = "parse")]
    pub mma_c: usize,
    /// Metal 4 tensor-op attention reads f16 pages in place.
    #[knob(default = true, legacy = "KONYOK_FA_MMA_DIRECT", rule = "not0")]
    pub mma_direct: bool,
    /// Vec flash attention kernel (0 = off).
    #[knob(default = 1, legacy = "KONYOK_FA_VEC", rule = "parse")]
    pub vec: usize,
    /// Target planes in flight of the vec kernel.
    #[knob(default = 2048, legacy = "KONYOK_FA_PLANES", rule = "parse")]
    pub planes: usize,
    /// Shortest key split of the vec kernel.
    #[knob(default = 0, legacy = "KONYOK_FA_MINLEN", rule = "parse")]
    pub minlen: usize,
    /// Key splits of the vec kernel: `legacy` (unset), `auto` (by key length and compute units) or
    /// a count.
    #[knob(legacy = "KONYOK_FA_SPLITS", rule = "parse")]
    pub splits: Option<String>,
    /// Keys loaded per step of a decode plane: 1, 2, 4, 8 (unset = `kpi`).
    #[knob(legacy = "KONYOK_FA_KDEPTH", rule = "parse")]
    pub kdepth: Option<usize>,
    /// Older name of `kdepth` (0 = the backend default).
    #[knob(default = 0, legacy = "KONYOK_FA_KPI", rule = "parse")]
    pub kpi: usize,
    /// Queries per plane of the vec kernel for prefill: 1, 2, 4, 8.
    #[knob(default = 4, legacy = "KONYOK_FA_QPP", rule = "parse")]
    pub qpp: usize,
    /// Vec kernel planes as 32-lane segments of wider planes (0 = off).
    #[knob(default = 0, legacy = "KONYOK_FA_SEG32", rule = "parse")]
    pub seg32: usize,
    /// Log each flash attention launch.
    #[knob(default = false, legacy = "KONYOK_FA_TRACE", rule = "set")]
    pub trace: bool,
    /// No cached device copies of small int tables.
    #[knob(default = false, legacy = "KONYOK_ATTN_NO_INT_CACHE", rule = "set")]
    pub no_int_cache: bool,
    /// MSL decode attention (unset = on for half pools, off for f32).
    #[knob(legacy = "KONYOK_FA_DEC", rule = "map", map = [("1", "true"), ("0", "false")])]
    pub dec: Option<bool>,
    /// Simdgroups of the MSL decode attention: 1, 2, 4, 8 (unset = 4).
    #[knob(legacy = "KONYOK_FA_DEC_NSG", rule = "parse")]
    pub dec_nsg: Option<usize>,
    /// K loads in flight per lane of the MSL decode attention: 1..16, powers of 2 (unset = 8).
    #[knob(legacy = "KONYOK_FA_DEC_KB", rule = "parse")]
    pub dec_kb: Option<usize>,
    /// V steps in flight per lane of the MSL decode attention: 1..16, powers of 2 (unset = 4).
    #[knob(legacy = "KONYOK_FA_DEC_VB", rule = "parse")]
    pub dec_vb: Option<usize>,
    /// Lanes per key row of the MSL decode attention: 1..16, powers of 2 (unset = 8).
    #[knob(legacy = "KONYOK_FA_DEC_LK", rule = "parse")]
    pub dec_lk: Option<usize>,
    /// Target threadgroups of the MSL decode attention.
    #[knob(default = 128, legacy = "KONYOK_FA_DEC_TGS", rule = "parse")]
    pub dec_tgs: usize,
    /// Fewest keys for the MSL prefill attention.
    #[knob(default = 0, legacy = "KONYOK_FA_MSL_MIN", rule = "parse")]
    pub msl_min: usize,
    /// Target threadgroups in flight of the MSL prefill attention.
    #[knob(default = 2048, legacy = "KONYOK_FA_MSL_TGS", rule = "parse")]
    pub msl_tgs: usize,
    /// Query rows per tile of the tiled prefill attention.
    #[knob(default = 16, legacy = "KONYOK_FA_TILE", rule = "parse")]
    pub tile: usize,
    /// Key block of the tiled prefill attention: 8, 16, 32 (unset = by shape).
    #[knob(legacy = "KONYOK_FA_TILE_BK", rule = "parse")]
    pub tile_bk: Option<usize>,
    /// Head-dim halves of the tiled prefill attention: 1, 2 (unset = by shape).
    #[knob(legacy = "KONYOK_FA_TILE_DH", rule = "parse")]
    pub tile_dh: Option<usize>,
    /// Heads per threadgroup of the tiled prefill attention (benches).
    #[knob(legacy = "KONYOK_FA_TILE_HPT", rule = "parse")]
    pub tile_hpt: Option<usize>,
    /// Query blocks per threadgroup of the tiled prefill attention (benches).
    #[knob(legacy = "KONYOK_FA_TILE_QBLK", rule = "parse")]
    pub tile_qblk: Option<usize>,
    /// Target threadgroups of the tiled prefill attention.
    #[knob(default = 256, legacy = "KONYOK_FA_TILE_TGS", rule = "parse")]
    pub tile_tgs: usize,
    /// Wide-head MSL prefill attention.
    #[knob(default = true, legacy = "KONYOK_FA_WIDE", rule = "not0")]
    pub wide: bool,
    /// Simdgroups of the wide-head attention: 4, 8 (unset = 4).
    #[knob(legacy = "KONYOK_FA_WIDE_NSG", rule = "parse")]
    pub wide_nsg: Option<usize>,
}

/// The process's `attn.fa` (read once).
pub fn get() -> &'static Fa {
    static S: std::sync::OnceLock<&'static Fa> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Fa>)
}
