// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! The engine-config kernel-force test in a program of its own: it installs a process-global
//! engine config carrying test-specific kernel ids, which would leak into every other test's
//! model load in a shared program, so it keeps the process to itself.

#[path = "../it/common/mod.rs"]
mod common;
#[path = "../it/m5/mod.rs"]
mod m5;
#[path = "../it/m6_force.rs"]
mod m6_force;
