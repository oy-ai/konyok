// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! The memory-measuring half of konyok-mdf's integration tests: `dequant_memory.rs` installs its
//! own counting global allocator and measures the peak of one conversion; any other test
//! allocating beside it in the same process breaks that measurement, so it keeps a program of
//! its own, as its own test file did before the merge.

#[path = "../it/dequant_memory.rs"]
mod dequant_memory;
