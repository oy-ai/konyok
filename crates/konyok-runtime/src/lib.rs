// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]

//! `konyok-runtime` — layer L4: memory and models.
//!
//! * [`memory`]: the [`MemoryManager`]: one budget per memory pool (host RAM,
//!   each device's VRAM), RAII [`Reservation`]s taken BEFORE allocating (weights
//!   at load, KV pages, prompt-cache entries, scratch), and a [`MemoryPolicy`]
//!   plugin deciding what to do on shortage: `refuse` (error, HTTP 503) or `evict_idle` (unload idle
//!   models by evict cost / LRU, then retry). The engine never relies on an allocator OOM.
//! * [`registry`]: the in-process llama-swap: model entries (id, aliases, path, device, ttl, preload,
//!   evict cost, exclusivity sets), load-on-demand with single-flight, leases that pin a model while
//!   requests use it, TTL reaper, explicit load/unload, per-model memory for `/status`
//!   ([`ModelRegistry::status`](registry::ModelRegistry::status)).
//! * [`supervise`]: upstream entries the registry owns but does not run in-process: llama.cpp
//!   (or any) server child processes started/stopped at load/unload, and models inside a
//!   router-mode peer (addendum E3: the engine takes over llama-swap's residency job).
//! * [`offload`]: offload policies (where weights live): `resident` (all on the device), and the hook
//!   for Strata-style MoE expert offload (`expert_lru`: experts in host RAM, hot set on the device,
//!   router-lookahead prefetch) implemented against `konyok_graph::expert::ExpertProvider`.

pub mod memory;
pub mod offload;
pub mod registry;
pub mod sched;
pub mod supervise;
pub mod warm;

pub use konyok_core::{Clock, ManualClock, SystemClock};
pub use memory::{
    Candidate, LiveMemory, MemoryManager, MemoryPolicy, MemoryPolicyRegistry, PoolConfig, PoolId,
    PoolProbe, PoolUsage, Reservation, ShortageAction,
};
pub use offload::{ExpertLru, ExpertStats, ExpertStore, OffloadPolicy, OffloadRegistry, Placement};
pub use registry::{
    GpuLease, Lease, ModelEntry, ModelRegistry, ModelState, ModelStatus, PoolReserver,
    RegistryConfig, RegistryStatus, UnloadListener, UnloadReason, entry_pool, pool_of, run_spec,
};
pub use supervise::{PeerSpec, ProcessSpec, UpstreamModel, UpstreamSpec};
