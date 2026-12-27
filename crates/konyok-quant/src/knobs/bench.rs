// SPDX-License-Identifier: Apache-2.0

//! Group `quant.bench` (Appendix A): the in-crate benches (`cube/{mod, plain}.rs` test modules,
//! `benches/quant`). Env only (E3).

use konyok_config::Knobs;

/// Bench selection: devices, shapes, candidates.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "quant.bench")]
pub struct Bench {
    /// Every bench shape, not only the default subset.
    #[knob(
        default = false,
        env_only,
        legacy = "KONYOK_BENCH_ALL_SHAPES",
        rule = "set"
    )]
    pub all_shapes: bool,
    /// Bandwidth-only bench.
    #[knob(default = false, env_only, legacy = "KONYOK_BENCH_BW", rule = "set")]
    pub bw: bool,
    /// Weight copies cycled per bench (unset = enough for 1 GiB).
    #[knob(env_only, legacy = "KONYOK_BENCH_COPIES", rule = "parse")]
    pub copies: Option<usize>,
    /// Bench device (unset = the bench's own default).
    #[knob(env_only, legacy = "KONYOK_BENCH_DEVICE", rule = "parse")]
    pub device: Option<String>,
    /// Host-side bench.
    #[knob(default = false, env_only, legacy = "KONYOK_BENCH_HOST", rule = "set")]
    pub host: bool,
    /// GEMV kernels to bench, comma list (`GemvKernel::parse`).
    #[knob(env_only, legacy = "KONYOK_BENCH_KERNELS", rule = "parse")]
    pub kernels: Option<String>,
    /// The LM-head shape in the plain bench.
    #[knob(
        default = false,
        env_only,
        legacy = "KONYOK_BENCH_LMHEAD",
        rule = "is1"
    )]
    pub lmhead: bool,
    /// MMQ shapes to bench, `;` list (`MmqShape::parse`).
    #[knob(env_only, legacy = "KONYOK_BENCH_MMQ", rule = "parse")]
    pub mmq: Option<String>,
    /// Multi-weight groups to bench, comma list.
    #[knob(env_only, legacy = "KONYOK_BENCH_MULTI", rule = "parse")]
    pub multi: Option<String>,
    /// Skip the native kernels in the bench.
    #[knob(
        default = false,
        env_only,
        legacy = "KONYOK_BENCH_NO_NATIVE",
        rule = "set"
    )]
    pub no_native: bool,
    /// Q8_0 fast-mode shapes to bench, `;` list (`Q8fShape::parse`).
    #[knob(env_only, legacy = "KONYOK_BENCH_Q8F", rule = "parse")]
    pub q8f: Option<String>,
    /// Bench shapes `rowsxcols`, comma list.
    #[knob(env_only, legacy = "KONYOK_BENCH_ROWS", rule = "parse")]
    pub rows: Option<String>,
    /// Bench shapes `rowsxcols`, comma list.
    #[knob(env_only, legacy = "KONYOK_BENCH_SHAPES", rule = "parse")]
    pub shapes: Option<String>,
    /// Tensor-op tiles to bench, `;` list (`TopsTile::parse`).
    #[knob(env_only, legacy = "KONYOK_BENCH_TILES", rule = "parse")]
    pub tiles: Option<String>,
    /// Tiny shapes only.
    #[knob(default = false, env_only, legacy = "KONYOK_BENCH_TINY", rule = "set")]
    pub tiny: bool,
    /// Prefill tokens of the GEMM benches.
    #[knob(
        default = 512,
        env_only,
        legacy = "KONYOK_BENCH_TOKENS",
        rule = "parse"
    )]
    pub tokens: usize,
    /// What to bench, comma list (unset = `gemv,gemm`).
    #[knob(env_only, legacy = "KONYOK_BENCH_WHAT", rule = "parse")]
    pub what: Option<String>,
    /// Universal GEMM shape of the debug test (`GemmShape::parse`).
    #[knob(env_only, legacy = "KONYOK_DBG_GEMM", rule = "parse")]
    pub dbg_gemm: Option<String>,
}

/// The process's `quant.bench` (read once).
pub fn get() -> &'static Bench {
    static S: std::sync::OnceLock<&'static Bench> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Bench>)
}
