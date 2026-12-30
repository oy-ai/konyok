// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-ir: the former tests/<name>.rs files, one module each.

mod batch_focus;
mod build_states;
mod build_types;
mod build_weights;
mod common;
mod launch;
mod lower;
mod pat;
mod print;
mod readers;
mod row_chains;
