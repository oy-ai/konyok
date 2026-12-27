// SPDX-License-Identifier: Apache-2.0

//! Group `laya` (Appendix A): the stage profiler and the bench / L1 test inputs.

use konyok_config::Knobs;
use std::path::PathBuf;

/// Laya profiling and test inputs.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "laya")]
pub struct Laya {
    /// Per-stage timings of each call.
    #[knob(default = false, legacy = "KONYOK_LAYA_PROFILE", rule = "is1")]
    pub profile: bool,
    /// HF cache root holding the Laya snapshot (bench, tests).
    #[knob(env_only, legacy = "KONYOK_MODELS_LAYA", rule = "parse")]
    pub models: Option<PathBuf>,
    /// File the L1 corpus report is written to.
    #[knob(env_only, legacy = "KONYOK_L1_REPORT", rule = "parse")]
    pub l1_report: Option<PathBuf>,
    /// Longest answered call the L1 corpus allows, s (unset = no limit).
    #[knob(env_only, legacy = "KONYOK_L1_MAX_CALL_S", rule = "parse")]
    pub l1_max_call_s: Option<f64>,
}

/// The process's `laya` (read once).
pub fn get() -> &'static Laya {
    static S: std::sync::OnceLock<&'static Laya> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Laya>)
}
