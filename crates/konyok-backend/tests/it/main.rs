// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-backend: the former tests/<name>.rs files, one module each.

#[cfg(feature = "cube-cpu")]
extern crate cubecl as cubecl_core;

mod cuda_headers;
mod cuda_listed_headers;
mod devcaps;
mod knobs;
mod mapped_write;
mod windows_cuda;
