// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-plan: the former tests/<name>.rs files, one module each.

mod colour;
mod colour_tied;
mod common;
mod live;
mod lock;
mod lock_check;
mod lock_text;
mod mem;
mod plan_build;
mod plans;
mod rec_parse;
mod tile;
mod trace;
mod trace_same;
mod trace_within;
