// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-cache: the former tests/<name>.rs files, one module each.

mod caches;
mod common;
/// The mock device-decode of the M3 service tests, loaded once for the merged program; the
/// `device`, `snap`, `device_batch` and `persist` modules name it as `crate::dev`.
#[path = "common/dev.rs"]
mod dev;
mod device;
mod device_batch;
mod disk;
mod draft_follow;
mod draft_outcome;
mod draft_share;
mod dstep;
mod exact_rows;
mod expert_resident;
mod keys;
mod kvpool;
mod layer_states;
mod media;
mod persist;
mod prompt_cache;
mod scheduler;
mod select_rows;
mod snap;
