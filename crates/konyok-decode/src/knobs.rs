// SPDX-License-Identifier: Apache-2.0

//! The knobs of this crate: `#[derive(Knobs)]` groups of section `decode` (
//! §3.3 6b, 6Kx), one file per group. Read through `konyok_config::section`, never `std::env`.

pub mod spec;
