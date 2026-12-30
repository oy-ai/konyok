// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]
#![allow(rustdoc::broken_intra_doc_links)]

//! `konyok-cache` — sequences, caches, slots and batching.
//!
//! * [`admit`]: in-batch prefix-cache admission — which waiting requests to prefill now, one per
//!   shared uncached prefix ([`admit::AdmitTuning`], [`admit::admission_order`],
//!   [`admit::prefix_key`]).
//! * [`contiguous`]: a simple, correct [`SequenceCache`](konyok_graph::SequenceCache) (KV grown by
//!   concatenation, recurrent state stored as-is). Model plugins develop against it on day 1.
//! * [`paged`]: the production KV store — per cache slot one pool of fixed-size pages reserved once
//!   through the [`MemoryReservation`] hook, ref-counted pages shared between sequences with a
//!   common prefix, copy-on-write of a shared partial last page, F16 rounding on write,
//!   [`PagedView`](konyok_graph::PagedView)s for kernels that read pages in place.
//! * [`seq`]: one sequence over the paged store ([`PagedSequenceCache`]): recurrent-state slots,
//!   on-device [`StateCheckpoint`]s, snapshot/rollback of a failed step.
//! * [`prompt`]: the prompt cache — prefix lookup by token-block hash chain; KV pages are shared,
//!   recurrent (GDN) state is restored from the *latest exact checkpoint* within the common prefix
//!   (GDN state is not positional) and the rest re-prefilled. Eviction through [`CachePolicy`]
//!   plugins; checkpoints reserve memory.
//! * [`slots`]: slot ids, states and configuration.
//! * [`sched`]: the continuous-batching [`Scheduler`]: every step packs decode tokens of running
//!   slots plus prefill chunks into one [`ForwardBatch`](konyok_graph::ForwardBatch), runs the model
//!   once inside `konyok_core::guard::catch`, isolates a failing sequence, and hands each sequence's
//!   logits to a [`TokenSelector`] (implemented by L5's sampler chain — dependency inversion keeps
//!   L4 below L5).
//! * [`spec`]: speculative decoding in the scheduler — the [`Drafter`] hook (L5's n-gram drafter),
//!   verify of a lone decoding sequence, per-request adaptive on/off ([`SpecGate`]).
//! * [`kvpool`], [`dstep`]: a device with several sequences — the unified KV pool's regions and
//!   the step policy ().
//! * [`memory`]: the [`MemoryReservation`] hook (implemented by `konyok-runtime`'s memory manager).
//! * [`experts`]: expert offload support — routing traces and use statistics, bank reserved.

pub mod admit;
pub mod contiguous;
pub mod device;
pub mod disk;
pub mod draft_outcome;
pub mod draft_share;
pub mod dstep;
pub mod embed;
pub mod experts;
pub mod fair_reading;
pub mod keys;
pub mod kvpool;
pub mod memory;
pub mod paged;
pub mod persist;
pub mod prompt;
pub mod retain;
pub mod sched;
pub mod seq;
pub mod slots;
pub mod snap;
pub mod spec;

pub use memory::{Budget, Hold, MemoryReservation, Unlimited};
pub use paged::{
    PageRun, PagedConfig, PagedKvLayer, PagedKvStore, PagedRows, StoreUsage, round_to_storage,
};
pub use prompt::{
    CachePolicy, CachePolicyRegistry, EntryStats, PromptCache, PromptCacheConfig, PromptCacheStats,
    PromptHit,
};
pub use sched::{
    Event, FinishReason, LeaseHandle, Planned, Scheduler, SchedulerConfig, SchedulerStatus,
    SelectOutcome, SeqRequest, SeqStats, StepReport, TokenSelector, plan_step,
};
pub use seq::{CacheSnapshot, PagedSequenceCache, StateCheckpoint, StateSlot};
pub use slots::{SlotConfig, SlotId, SlotState};
pub use spec::{DeviceStream, Drafter, SpecConfig, SpecGate};
