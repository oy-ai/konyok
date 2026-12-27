// SPDX-License-Identifier: Apache-2.0

//! The knobs of this crate: `#[derive(Knobs)]` groups of section `quant` (
//! §3.3 6b, T-KC), one file per group. Read through `konyok_config::section`, never `std::env`.

pub mod bench;
pub mod gemm;
pub mod gemv;
pub mod kq;
pub mod moe;
pub mod plain;
