// SPDX-License-Identifier: Apache-2.0

//! GPU fairness: the engine must not starve the window server (docs/memory-guard.md, "GPU
//! fairness"). On 2026-12-04 WindowServer's main thread hung 44 s inside Metal while many Metal
//! processes (tests and benches of parallel agents) kept the GPU full; the watchdog restarted the
//! GUI. The native encoder ([`crate::native`]) applies this configuration to every stream:
//!
//! * **time-bounded command buffers**: an open command buffer is committed once its estimated
//!   GPU time reaches `cb_ms` (the per-dispatch GPU time is measured from completed buffers), so
//!   the GPU reaches a command-buffer boundary, where the OS schedules other clients, at least
//!   that often, also in a long prefill;
//! * **a process-wide cap of in-flight command buffers** (`max_inflight`, over all streams of the
//!   process: parallel test threads in one binary cannot queue more than that);
//! * **polite mode** (tests, benches beside a desktop): two command buffers in flight, short
//!   buffers, and every ~2 × `cb_ms` of wall time the process drains its GPU work (native and
//!   wgpu paths alike, one shared clock) and pauses `gap` × that time (≤ 5 ms), so the GPU idles
//!   regularly (busy at most ~`1 / (1 + gap)` of the time).
//!
//! The embedder supplies the configuration: [`configure`] fixes it before the first command
//! buffer, otherwise [`get`] asks the source registered with [`set_source`] (konyok: its `gpu`
//! knobs, `KONYOK_GPU_*`), otherwise [`GpuFairness::DEFAULT`].

use std::sync::OnceLock;

/// The fairness knobs (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuFairness {
    /// Command buffers in flight per process (all streams).
    pub max_inflight: usize,
    /// Estimated GPU time after which an open command buffer is committed (ms; 0 = no bound).
    pub cb_ms: f64,
    /// Polite pause, as a share of the time since the last pause.
    pub gap: f64,
    pub polite: bool,
}

impl GpuFairness {
    /// The default: full speed, buffers bounded to ~40 ms of GPU work, 16 in flight.
    pub const DEFAULT: GpuFairness = GpuFairness {
        max_inflight: 16,
        cb_ms: 40.0,
        gap: 0.0,
        polite: false,
    };

    /// Polite: two buffers in flight, ~10 ms buffers, the GPU idles ≥ 20 % of the time.
    pub const POLITE: GpuFairness = GpuFairness {
        max_inflight: 2,
        cb_ms: 10.0,
        gap: 0.25,
        polite: true,
    };
}

static CFG: OnceLock<GpuFairness> = OnceLock::new();
static SOURCE: OnceLock<fn() -> GpuFairness> = OnceLock::new();

/// Register where [`get`] takes the fairness from when nothing [`configure`]d it (first call
/// wins; `false` when a source was already set).
pub fn set_source(source: fn() -> GpuFairness) -> bool {
    SOURCE.set(source).is_ok()
}

/// Set the process's fairness before the first command buffer; `false` when it was already
/// fixed (the earlier value stays).
pub fn configure(f: GpuFairness) -> bool {
    CFG.set(f).is_ok()
}

/// The process's fairness: the [`configure`]d one, else the [`set_source`] one, else the default.
pub fn get() -> &'static GpuFairness {
    CFG.get_or_init(|| SOURCE.get().map_or(GpuFairness::DEFAULT, |source| source()))
}

/// Dispatches per command buffer for a target of `cb_ms` given the measured GPU time per
/// dispatch (`per_dispatch_s`), clamped to `[floor, ceil]`.
pub fn dispatch_limit(cb_ms: f64, per_dispatch_s: f64, floor: usize, ceil: usize) -> usize {
    if cb_ms <= 0.0 || per_dispatch_s <= 0.0 || !per_dispatch_s.is_finite() {
        return ceil;
    }
    let n = (cb_ms * 1e-3 / per_dispatch_s).floor();
    let n = if n.is_finite() { n as usize } else { ceil };
    n.clamp(floor.min(ceil), ceil)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dispatch_limit_bounds_gpu_time() {
        // prefill: 0.3 ms per dispatch -> 40 ms = 133 -> capped at 128
        assert_eq!(dispatch_limit(40.0, 0.3e-3, 4, 128), 128);
        // a heavy prefill GEMM chain: 2 ms per dispatch -> 20 per buffer
        assert_eq!(dispatch_limit(40.0, 2e-3, 4, 128), 20);
        // polite 10 ms: 5
        assert_eq!(dispatch_limit(10.0, 2e-3, 4, 128), 5);
        // a single dispatch longer than the budget: the floor
        assert_eq!(dispatch_limit(10.0, 50e-3, 4, 128), 4);
        // nothing measured yet / bound off
        assert_eq!(dispatch_limit(40.0, 0.0, 4, 128), 128);
        assert_eq!(dispatch_limit(0.0, 1e-3, 4, 128), 128);
    }
}
