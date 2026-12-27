// SPDX-License-Identifier: Apache-2.0

//! Group `pull` (M6 6Kp0, contract;  row 6Kp): the konyok-* names that
//! `PullConfig::from_env` reads. Every value stays text: `PullConfig::from_env_with` keeps its
//! parsing (`env_flag`'s 1/true/yes/on, the connection count), so behaviour does not change.

use konyok_config::Knobs;

/// Model download and cache.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "pull")]
pub struct Pull {
    /// Model cache directory (unset = `$XDG_CACHE_HOME/konyok/models`).
    #[knob(legacy = "KONYOK_MODELS_DIR", rule = "parse")]
    pub models_dir: Option<String>,
    /// Do not reuse the Hugging Face / Ollama caches (1/true/yes/on).
    #[knob(legacy = "KONYOK_NO_FOREIGN_CACHE", rule = "parse")]
    pub no_foreign_cache: Option<String>,
    /// No network: only what is cached (1/true/yes/on).
    #[knob(legacy = "KONYOK_OFFLINE", rule = "parse")]
    pub offline: Option<String>,
    /// Ollama registry base URL.
    #[knob(legacy = "KONYOK_OLLAMA_REGISTRY", rule = "parse")]
    pub ollama_registry: Option<String>,
    /// Parallel connections per download.
    #[knob(legacy = "KONYOK_PULL_CONNECTIONS", rule = "parse")]
    pub connections: Option<String>,
}

/// The process's `pull` section (read once).
pub fn get() -> &'static Pull {
    static S: std::sync::OnceLock<&'static Pull> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Pull>)
}
