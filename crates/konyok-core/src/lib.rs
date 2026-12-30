// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]
#![allow(rustdoc::broken_intra_doc_links)]

//! `konyok-core` — the shared core of the konyok inference engine.
//!
//! Everything here is tensor-library free so every other crate (and every plugin) can depend on it:
//!
//! * [`error`]: the engine-wide [`Error`] / [`ErrorKind`] (thiserror), mapped 1:1 to HTTP codes by the serving layer.
//! * [`registry`]: the plugin mechanism. A layer declares a registry with [`declare_registry!`], a plugin
//!   crate registers a `&'static dyn Trait` with [`register!`]; collection is static (link-time,
//!   `inventory`), there is no runtime plugin loading and no global mutable state.
//! * [`dtype`]: element / storage types shared by loaders, quant formats and kernels (ggml type ids).
//! * [`bytes`]: [`SharedBytes`], zero-copy views of weight files.
//! * [`memory`]: byte accounting types used by the memory manager and every allocation site.
//! * [`clock`]: the one clock whatever decides by time gets handed in.
//! * [`guard`]: panic containment at request boundaries ([`guard::catch`]).
//! * [`wait`]: waiting in tests for a named condition, without a guess how long it takes.
//! * [`ident`]: the product name, version, license and URL the engine reports about itself.

pub mod bytes;
pub mod clock;
pub mod dtype;
pub mod error;
pub mod guard;
pub mod ident;
pub mod memory;
pub mod registry;
pub mod wait;

pub use bytes::SharedBytes;
pub use clock::{Clock, ManualClock, SystemClock};
pub use dtype::{DType, GgmlType, QuantId};
pub use error::{Error, ErrorKind, Result};
pub use memory::{Bytes, MemoryKind, MemoryUsage};
pub use registry::{Plugin, PluginInfo};

#[doc(hidden)]
pub use inventory as __inventory;
