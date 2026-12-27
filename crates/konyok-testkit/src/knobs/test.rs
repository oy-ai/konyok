// SPDX-License-Identifier: Apache-2.0

//! Group `testkit` (Appendix A): the fake upstream, golden and model roots, and the test suites'
//! device and input lists. Env only (E3).

use konyok_config::Knobs;
use std::path::PathBuf;

/// Test harness inputs.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "testkit")]
pub struct Test {
    /// Port the fake upstream serves on (unset = not a fake upstream process).
    #[knob(env_only, legacy = "KONYOK_FAKE_UPSTREAM_PORT", rule = "parse")]
    pub fake_port: Option<u16>,
    /// Fake upstream: ms before it answers health checks.
    #[knob(env_only, legacy = "KONYOK_FAKE_UPSTREAM_READY_MS", rule = "parse")]
    pub fake_ready_ms: Option<u64>,
    /// Fake upstream: ms after which it exits.
    #[knob(env_only, legacy = "KONYOK_FAKE_UPSTREAM_EXIT_MS", rule = "parse")]
    pub fake_exit_ms: Option<u64>,
    /// Fake upstream: file its request counts are written to.
    #[knob(env_only, legacy = "KONYOK_FAKE_UPSTREAM_STATS", rule = "parse")]
    pub fake_stats: Option<PathBuf>,
    /// Large goldens, never committed (empty = none).
    #[knob(env_only, legacy = "KONYOK_GOLDEN_DIR", rule = "parse")]
    pub golden_dir: Option<PathBuf>,
    /// Directory holding the bonsai GGUF.
    #[knob(env_only, legacy = "KONYOK_MODELS_BONSAI", rule = "parse")]
    pub models_bonsai: Option<PathBuf>,
    /// HF cache root holding the Laya snapshot.
    #[knob(env_only, legacy = "KONYOK_MODELS_LAYA", rule = "parse")]
    pub models_laya: Option<PathBuf>,
    /// Real GGUFs for the chat template test, `:` list.
    #[knob(env_only, legacy = "KONYOK_REAL_GGUF", rule = "parse")]
    pub real_gguf: Option<String>,
    /// Extra conformance devices, comma list.
    #[knob(env_only, legacy = "KONYOK_TEST_DEVICES", rule = "parse")]
    pub test_devices: Option<String>,
    /// GGUFs the MDF conformance resolves, `:` list.
    #[knob(env_only, legacy = "KONYOK_MDF_RESOLVE_GGUFS", rule = "parse")]
    pub mdf_resolve_ggufs: Option<String>,
    /// Cube device of the conformance and claim tests (unset = each test's default).
    #[knob(env_only, legacy = "KONYOK_TEST_CUBE_DEVICE", rule = "parse")]
    pub test_cube_device: Option<String>,
    /// Rewrite the header fixtures from the current output.
    #[knob(
        default = false,
        env_only,
        legacy = "KONYOK_FIXTURES_UPDATE",
        rule = "set"
    )]
    pub fixtures_update: bool,
}

/// The process's `testkit` (read once).
pub fn get() -> &'static Test {
    static S: std::sync::OnceLock<&'static Test> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Test>)
}
