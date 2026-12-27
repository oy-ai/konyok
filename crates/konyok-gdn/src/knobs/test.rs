// SPDX-License-Identifier: Apache-2.0

//! Group `gdn.test` (Appendix A): the GDN tests' devices and dumps. Env only (E3).

use konyok_config::Knobs;
use std::path::PathBuf;

/// Test devices and golden dumps.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "gdn.test")]
pub struct Test {
    /// Devices to test on, comma list of selectors (unset or empty = flex and the CubeCL CPU).
    #[knob(env_only, legacy = "KONYOK_GDN_DEVICES", rule = "parse")]
    pub devices: Option<String>,
    /// Directory of full llama.cpp dumps.
    #[knob(env_only, legacy = "KONYOK_GDN_GOLDEN", rule = "parse")]
    pub golden: Option<PathBuf>,
    /// Root of the large goldens (dumps under `gdn/`).
    #[knob(env_only, legacy = "KONYOK_GOLDEN_DIR", rule = "parse")]
    pub golden_dir: Option<PathBuf>,
}

/// The process's `gdn.test` (read once).
pub fn get() -> &'static Test {
    static S: std::sync::OnceLock<&'static Test> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Test>)
}
