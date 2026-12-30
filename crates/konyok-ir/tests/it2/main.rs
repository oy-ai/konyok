// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! The M5 half of konyok-ir's integration tests: the files that link konyok-bricks through m5,
//! apart from the it program because lower.rs registers local bricks under the same ids (konyok-ir
//! serves them, the real ones never get to) — one program per link set, as before the merge.

#[path = "../it/attach_ports.rs"]
mod attach_ports;
#[path = "../it/common/mod.rs"]
mod common;
#[path = "../it/m5/mod.rs"]
mod m5;
#[path = "../it/m5_seam.rs"]
mod m5_seam;
#[path = "../it/m5_seam_loops.rs"]
mod m5_seam_loops;
