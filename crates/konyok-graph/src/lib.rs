// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]
#![allow(rustdoc::redundant_explicit_links)]
#![allow(unused_imports)]

//! `konyok-graph` — the model layer of konyok: model architectures as plugins.
//!
//! A model plugin crate provides:
//! 1. an embedded [`ArchSpec`](konyok_loader::ArchSpec) TOML (tensor-name mapping + block layout);
//! 2. a [`ModelArch`] implementation registered with `register!(ArchRegistry, ...)` whose `load`
//!    builds blocks from the resolved spec using the shared block vocabulary of this crate
//!    ([`Linear`] via [`LinearFactory`], [`blocks`]: norms, embedding, gated FFN) and the
//!    shared kernels;
//! 3. nothing else: no edits to core crates.
//!
//! The graph is *eager and dynamic*: a forward pass is ordinary Rust calling burn tensor ops, driven
//! by a [`LayerSchedule`] that may choose the next layer per step from the hidden state. Research
//! architectures (looped layers, out-of-order wiring, recurrent routers) reuse the same vocabulary
//! and static models pay nothing for it. Graph *reuse* for speed is a cache of captured executions
//! keyed by (schedule id, shape bucket), layered under the same API.

pub mod adapter;
pub mod blocks;
pub mod cache;
pub mod drafts;
pub mod expert;
pub mod linear;
pub mod model;
pub mod schedule;
pub mod sites;
pub mod tap;
pub mod transform;

pub use adapter::{AdapterHook, AdapterSegment, segments_for_batch, validate_segments};
pub use blocks::{Embedding, EmbeddingTable, GluActivation, GluFfn, GluProj, LayerNorm, RmsNorm};
pub use cache::{
    CacheLayout, KvLayer, KvTarget, LayerCacheKind, PagedView, RowsData, RowsLayer, RowsPlace,
    RowsView, SequenceCache, StateLayer,
};
pub use linear::{Linear, LinearFactory, LinearParts, MemoKey, TransformMemo};
pub use model::{
    ArchRegistry, Attachment, BAN_MAX, CausalLm, DeviceDecode, DeviceSampling, DraftSrc,
    EstimateRequest, ForwardBatch, ForwardCtx, ForwardOutput, LoadOptions, LoadRequest, LockInfo,
    MediaSpan, Model, ModelArch, ModelInfo, NO_BAN, PreparedModel, ResumeCounters, Route,
    SectionLayout, SeqChunk, ServiceCtx, ServiceModel, SlotState, Snap, Upstream, Verified,
    VerifyCall, VerifyOutput, detect_arch, load_model, resolve_builtin_mdf, rewind_verify,
    stored_bytes,
};
pub use schedule::{LayerSchedule, ScheduleRegistry, ScheduleRun, Step, check_step};
pub use sites::{LinearSite, LinearSites, check_unique_sites};
pub use tap::{ActivationTap, EmbeddingTap};
pub use transform::{HadamardExec, HadamardMatrices};
