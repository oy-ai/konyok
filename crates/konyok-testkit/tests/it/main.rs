// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-testkit: the former tests/<name>.rs files, one module each.

mod arch_literals;
mod chat_template_hostile;
mod cube_layout;
mod embedded_mdf;
mod ggmlcuda_claim;
mod gguf_hostile;
mod header_fixtures;
mod knobs;
mod m3_exit;
mod m6_hooks;
mod x01;
mod x01_cuda;
