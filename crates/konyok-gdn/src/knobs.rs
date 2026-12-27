// SPDX-License-Identifier: Apache-2.0

//! The knobs of this crate: `#[derive(Knobs)]` groups of section `gdn` (
//! §3.3 6b, T-KC), one file per group. Read through `konyok_config::section`, never `std::env`.

pub mod kernels;
pub mod test;
