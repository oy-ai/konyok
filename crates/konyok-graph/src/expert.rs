// SPDX-License-Identifier: Apache-2.0

//! Expert-provider hook (Strata-style MoE expert offload; ARCHITECTURE.md §8).
//!
//! A MoE block never owns its expert weights directly: it asks an [`ExpertProvider`] for the experts
//! its router selected. The default provider (all experts resident) is trivial; L4's offload policy
//! (`konyok-runtime::offload`) implements residency: experts in (pinned) host RAM or on disk, an LRU of hot
//! experts on the device, prefetch driven by router logits of the *next* layer (Strata's main win),
//! and hot-expert pinning. M1 models are dense; the hook exists so M4 (Flash Next / gpt-oss) needs no
//! graph-layer change.

use konyok_core::Result;
use konyok_quant::QWeight;

/// The weights of one expert's FFN.
#[derive(Debug, Clone)]
pub struct ExpertWeights {
    pub gate: QWeight,
    pub up: QWeight,
    pub down: QWeight,
}

/// Supplies expert weights on demand.
pub trait ExpertProvider: Send + Sync {
    /// Make `experts` of `layer` usable on the compute device and return them (may block on I/O).
    fn ensure(&self, layer: usize, experts: &[usize]) -> Result<Vec<ExpertWeights>>;

    /// Advance notice of likely experts (from a router lookahead); never blocks.
    fn prefetch(&self, _layer: usize, _experts: &[usize]) {}
}
