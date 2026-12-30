// SPDX-License-Identifier: Apache-2.0

//! The Cube plan coverage of the tiny models ([`scan`]). A build without a CubeCL runtime has no
//! Cube plan, so there this file holds no test.

konyok_backend::with_cube! {
    #[path = "cube_coverage/scan.rs"]
    mod scan;
}
