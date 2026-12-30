// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-ops: the former tests/<name>.rs files, one module each.

mod capture_guard;
mod knobs;
mod libm_glibc;
mod to_host_err;
