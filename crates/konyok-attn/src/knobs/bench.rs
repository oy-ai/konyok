// SPDX-License-Identifier: Apache-2.0

//! Group `attn.bench` (Appendix A): benches, paired tests and the ggml oracle. Env only (E3).

use konyok_config::Knobs;
use std::path::PathBuf;

/// Bench and test selection.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "attn.bench")]
pub struct Bench {
    /// Bench device (unset = metal:0).
    #[knob(env_only, legacy = "KONYOK_BENCH_DEVICE", rule = "parse")]
    pub device: Option<String>,
    /// Device of the paired kernel tests (unset = each test's default).
    #[knob(env_only, legacy = "KONYOK_ATTN_PAIR_DEVICE", rule = "parse")]
    pub pair_device: Option<String>,
    /// Repetitions per bench point (unset = each bench's default).
    #[knob(env_only, legacy = "KONYOK_FA_BENCH_REPS", rule = "parse")]
    pub reps: Option<usize>,
    /// Page tokens of the flash attention benches.
    #[knob(default = 256, env_only, legacy = "KONYOK_FA_BENCH_PT", rule = "parse")]
    pub pt: usize,
    /// Queries of the depth bench.
    #[knob(default = 512, env_only, legacy = "KONYOK_FA_BENCH_SQ", rule = "parse")]
    pub sq: usize,
    /// Context depth of the depth bench.
    #[knob(
        default = 7680,
        env_only,
        legacy = "KONYOK_FA_BENCH_DEPTH",
        rule = "parse"
    )]
    pub depth: usize,
    /// Per-dispatch stamps in the tile bench.
    #[knob(
        default = false,
        env_only,
        legacy = "KONYOK_FA_BENCH_STAMPS",
        rule = "set"
    )]
    pub stamps: bool,
    /// Directory for the generated MSL sources of the source test.
    #[knob(env_only, legacy = "KONYOK_FA_MSL_OUT", rule = "parse")]
    pub msl_out: Option<PathBuf>,
    /// Threads of the ggml oracle's split-KV decode.
    #[knob(default = 1, range = 1..=1048576, env_only, legacy = "KONYOK_GGML_THREADS", rule = "parse")]
    pub ggml_threads: usize,
}

/// The process's `attn.bench` (read once).
pub fn get() -> &'static Bench {
    static S: std::sync::OnceLock<&'static Bench> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Bench>)
}
