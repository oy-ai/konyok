// SPDX-License-Identifier: Apache-2.0

//! Group `ops.run` (6Kx): the model execution A/B switches and decode-graph recording, read by
//! konyok-exec (`f/*.rs`, `replay/mod.rs`) and the model plugins that still carry their own copies
//! (konyok-model-qwen35, konyok-model-gemma4): one knob per name. `KONYOK_GRAPH_TRACE` is the fixed
//! `exec.graph_trace`.

use konyok_config::Knobs;

/// Fused brick switches and graph recording.
#[derive(Debug, Clone, PartialEq, Knobs)]
#[knobs(section = "ops.run")]
pub struct Run {
    /// MoE through the reference path (`KONYOK_MOE=ref`).
    #[knob(default = false, legacy = "KONYOK_MOE", rule = "map", map = [("ref", "true")])]
    pub moe_ref: bool,
    /// Fresh zero buffers instead of reused ones (A/B).
    #[knob(default = false, legacy = "KONYOK_ZEROS_FRESH", rule = "set")]
    pub zeros_fresh: bool,
    /// GDN gate projections as separate GEMVs (`KONYOK_GDN_GATES=gemv`).
    #[knob(default = false, legacy = "KONYOK_GDN_GATES", rule = "map", map = [("gemv", "true")])]
    pub gdn_gates_gemv: bool,
    /// Q8 KV through the composed bricks (no fused kernel).
    #[knob(default = false, legacy = "KONYOK_KVQ8_COMPOSE", rule = "set")]
    pub kvq8_compose: bool,
    /// MoE expert ids mapped through the host.
    #[knob(default = false, legacy = "KONYOK_MOE_HOSTMAP", rule = "is1")]
    pub moe_hostmap: bool,
    /// Skip writing `normed` where nothing reads it (`false`: always write it).
    #[knob(default = true, legacy = "KONYOK_SKIP_NORMED", rule = "not0")]
    pub skip_normed: bool,
    /// Eager persistent steps before the graph is prepared.
    #[knob(default = 2, legacy = "KONYOK_GRAPH_WARMUP", rule = "parse")]
    pub graph_warmup: usize,
    /// Eager steps between preparing and recording the graph (at least 1).
    #[knob(default = 2, legacy = "KONYOK_GRAPH_PREP_STEPS", rule = "parse")]
    pub graph_prep_steps: usize,
}

/// The process's `ops.run` (read once).
pub fn get() -> &'static Run {
    static S: std::sync::OnceLock<&'static Run> = std::sync::OnceLock::new();
    S.get_or_init(konyok_config::section::<Run>)
}
