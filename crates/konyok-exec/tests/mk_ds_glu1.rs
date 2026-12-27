// SPDX-License-Identifier: Apache-2.0

//! F-ds-03 (oracle b): `glu` through the MoE kernel of S-ds-5 (`ds_moe`, fragment F-ds-16) on
//! `ds-t4` (the unfused decode path calls it; the default decode runs `glu2`).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn moe_decode() {
    m3::frag("ds_moe", "F-ds-16", &["ds-t4"]);
}
