// SPDX-License-Identifier: Apache-2.0

//! Task W2-20 (S): `Model::{memory, mem_status, trim_caches}` from the plan's [`Bytes`]
//! (`q @m 2569–2612`, `q:serve.rs @m 842–1008` `Elastic`).

use super::run::PlanLm;
use konyok_core::MemoryUsage;
use konyok_plan::plan::Bytes;
use serde_json::json;

/// Weights = mapped + copied; states (KV and recurrent, at `max_ctx`) are reported as KV;
/// arena and scratch as scratch.
pub fn usage(b: &Bytes) -> MemoryUsage {
    MemoryUsage {
        weights: konyok_core::Bytes(b.mapped.saturating_add(b.copied)),
        kv_cache: konyok_core::Bytes(b.state),
        scratch: konyok_core::Bytes(b.arena.saturating_add(b.scratch)),
        ..MemoryUsage::default()
    }
}

/// The `mem_status` JSON.
pub fn status(b: &Bytes) -> serde_json::Value {
    json!({
        "mapped": b.mapped,
        "copied": b.copied,
        "arena": b.arena,
        "scratch": b.scratch,
        "state": b.state,
        "total": usage(b).total().0,
    })
}

/// A plan owns fixed buffers (arena, states, scratch) and holds no droppable cache: frees nothing.
pub(crate) fn trim(_: &PlanLm) -> konyok_core::Bytes {
    konyok_core::Bytes::ZERO
}
