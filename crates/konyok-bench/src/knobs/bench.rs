// SPDX-License-Identifier: Apache-2.0

//! Group `benchkit` (Appendix A): the shared bench harness (`ggml.rs`, `gpu.rs`, `kernels.rs`,
//! `lib.rs`). Env only (E3).

use konyok_config::Knobs;
use std::path::PathBuf;

/// Bench harness switches.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "benchkit")]
pub struct Bench {
    /// llama.cpp source tree of the ggml reference kernels (unset = `~/src/llama.cpp`).
    #[knob(env_only, legacy = "KONYOK_GGML_SRC", rule = "parse")]
    pub ggml_src: Option<PathBuf>,
    /// Log each stamped bench window.
    #[knob(default = false, env_only, legacy = "KONYOK_BENCH_DEBUG", rule = "set")]
    pub debug: bool,
    /// Sweep every launch shape of each kernel.
    #[knob(default = false, env_only, legacy = "KONYOK_BENCH_SWEEP", rule = "map", map = [("", ""), ("0", "false"), ("*", "true")])]
    pub sweep: bool,
    /// MiB of weight copies cycled to defeat the caches (0 = one warm copy).
    #[knob(
        default = 1024,
        env_only,
        legacy = "KONYOK_BENCH_COLD_MB",
        rule = "parse"
    )]
    pub cold_mb: usize,
    /// Full sample counts (30 instead of 10).
    #[knob(default = false, env_only, legacy = "KONYOK_BENCH_FULL", rule = "map", map = [("", ""), ("0", "false"), ("*", "true")])]
    pub full: bool,
    /// Results file (unset = `<target>/konyok-bench/<bench>.json`).
    #[knob(env_only, legacy = "KONYOK_BENCH_OUT", rule = "parse")]
    pub out: Option<PathBuf>,
}

/// The process's `benchkit` (read once).
pub fn get() -> &'static Bench {
    static S: std::sync::OnceLock<&'static Bench> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Bench>)
}
