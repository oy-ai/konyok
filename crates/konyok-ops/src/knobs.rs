// SPDX-License-Identifier: Apache-2.0

//! The knobs of this crate: `#[derive(Knobs)]` groups of section `ops` (
//! §3.3 6b, T-KC), one file per group. Read through `konyok_config::section`, never `std::env`.

pub mod kernels;
pub mod run;
