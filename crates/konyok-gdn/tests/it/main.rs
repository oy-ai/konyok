// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-gdn: the former tests/<name>.rs files, one module each.

mod common;
mod conv_qkv_cpu;
mod fork_golden;
mod gdp;
mod gdp_defaults;
mod knobs;
