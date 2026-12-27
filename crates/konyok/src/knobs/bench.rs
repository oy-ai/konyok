// SPDX-License-Identifier: Apache-2.0

//! Group `engine.bench` (Appendix A): the `bench` / `dump` / `spec` commands' test switches. Env
//! only (E3). The memory and stamp traces are the fixed section's `mem.trace`,
//! `exec.stamps_trace`; the profile is `exec.profile`.

use konyok_config::Knobs;
use std::path::PathBuf;

/// Bench and dump command switches.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "engine.bench")]
pub struct Bench {
    /// File the per-step tg trace is appended to.
    #[knob(env_only, legacy = "KONYOK_BENCH_TRACE", rule = "parse")]
    pub trace: Option<PathBuf>,
    /// KV cache of `bench` / `dump`: `paged` (unset = the model's own).
    #[knob(env_only, legacy = "KONYOK_BENCH_CACHE", rule = "parse")]
    pub cache: Option<String>,
    /// Page tokens of the paged bench cache.
    #[knob(
        default = 256,
        env_only,
        legacy = "KONYOK_BENCH_PAGE_TOKENS",
        rule = "parse"
    )]
    pub page_tokens: usize,
    /// Drive a scheduler-driven model through the host device decode.
    #[knob(default = false, env_only, legacy = "KONYOK_HOST_DEVICE", rule = "is1")]
    pub host_device: bool,
    /// `dump`: also write each case's cache right after the prompt (KV per attention slot,
    /// conv + SSM state per recurrent slot) as `<id>.state.<name>` golden files.
    #[knob(default = false, env_only, legacy = "KONYOK_DUMP_STATE", rule = "is1")]
    pub dump_state: bool,
}

/// The process's `engine.bench` (read once).
pub fn get() -> &'static Bench {
    static S: std::sync::OnceLock<&'static Bench> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Bench>)
}
