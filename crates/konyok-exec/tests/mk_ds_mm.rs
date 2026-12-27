// SPDX-License-Identifier: Apache-2.0

//! F-ds-01 (oracle b): `ds_mm` through its first caller, the Engram projection (`engram_kv`:
//! a GEMM in the prefill chunks, a GEMV in decode) of `ds_engram` on `ds-t4`. Needs F-ds-05.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn engram_projection() {
    m3::frag("ds_engram", "F-ds-05", &["ds-t4"]);
}
