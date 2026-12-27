// SPDX-License-Identifier: Apache-2.0

//! The Cube plan coverage of the tiny models ([`scan`]). A build without a CubeCL runtime has no
//! Cube plan, so there this file holds no test.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    #[path = "cube_coverage/scan.rs"]
    mod scan;
}
