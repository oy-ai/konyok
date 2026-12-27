// SPDX-License-Identifier: Apache-2.0

//! Group `decode.spec` (6Kx): speculative decoding streams (`stream.rs`; konyok-model-deepseek41's
//! Metal speculative path reads the same switch).

use konyok_config::Knobs;

/// Speculative stream switches.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "decode.spec")]
pub struct Spec {
    /// Pipelined (graph) stretches for plain steps (`false`: per-token forwards).
    #[knob(default = true, legacy = "KONYOK_DS41_SPEC_GRAPH", rule = "not0")]
    pub graph: bool,
    /// Drafts of the model head in decode rows shared with other requests, where they pay for their
    /// time (a request alone drafts either way).
    #[knob(default = true)]
    pub rows: bool,
    /// Requests on the device at once up to which they draft; with more, all decode plainly.
    #[knob(default = 1024, range = 1..=1024)]
    pub requests: usize,
}

/// The process's `decode.spec` (read once).
pub fn get() -> &'static Spec {
    static S: std::sync::OnceLock<&'static Spec> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Spec>)
}
