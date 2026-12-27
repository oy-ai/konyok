// SPDX-License-Identifier: Apache-2.0

//! Group `gpu` (Appendix A): GPU fairness towards other processes (`fair.rs`; konyok-backend's test
//! gate reads `polite` too).

use konyok_config::Knobs;

/// GPU fairness.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "gpu")]
pub struct Gpu {
    /// Polite GPU use: two buffers in flight, short buffers, idle gaps (unset = off, except in
    /// gated test binaries, where konyok-backend turns it on unless `false`).
    #[knob(legacy = "KONYOK_GPU_POLITE", rule = "map",
           map = [("", ""), ("0", "false"), ("false", "false"), ("False", "false"), ("FALSE", "false"), ("*", "true")])]
    pub polite: Option<bool>,
    /// Command buffers in flight at most (at least 1).
    #[knob(legacy = "KONYOK_GPU_INFLIGHT", rule = "parse")]
    pub inflight: Option<usize>,
    /// Target command buffer length, ms.
    #[knob(legacy = "KONYOK_GPU_CB_MS", rule = "parse")]
    pub cb_ms: Option<f64>,
    /// Idle gap as a fraction of the busy time (clamped to 0..=4).
    #[knob(legacy = "KONYOK_GPU_GAP", rule = "parse")]
    pub gap: Option<f64>,
}

/// The process's `gpu` (read once).
pub fn get() -> &'static Gpu {
    static S: std::sync::OnceLock<&'static Gpu> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Gpu>)
}
