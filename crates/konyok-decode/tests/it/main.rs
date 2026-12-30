// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-decode: the former tests/<name>.rs files, one module each.

mod adaptive;
mod block_verify;
mod constraints;
mod draft_tree;
mod json_calls;
mod knobs;
mod open_calls;
mod sampler_golden;
mod stream;
