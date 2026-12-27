// SPDX-License-Identifier: Apache-2.0

//! Group `kernel.test` (Appendix A): the kernel test devices. Env only (E3). The tuner's names
//! (`KONYOK_TUNE_*`) live in the fixed section `tune`.

use konyok_config::Knobs;

/// Kernel test selection.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "kernel.test")]
pub struct Test {
    /// Devices the kernel tests open, comma list of specs (unset or blank = every cube device).
    #[knob(env_only, legacy = "KONYOK_KERNEL_DEVICES", rule = "parse")]
    pub devices: Option<String>,
}

/// The process's `kernel.test` (read once).
pub fn get() -> &'static Test {
    static S: std::sync::OnceLock<&'static Test> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Test>)
}
