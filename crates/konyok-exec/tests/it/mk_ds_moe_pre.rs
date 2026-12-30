// SPDX-License-Identifier: Apache-2.0

//! F-ds-02 (oracle b): the prefill MoE through the MoE kernel of S-ds-5 (`ds_moe`, fragment
//! F-ds-16) on `ds-t4`: its prefill chunks run `moe_prefill`.

#![cfg(target_vendor = "apple")]

use crate::m3;

#[test]
fn moe_prefill() {
    m3::frag("ds_moe", "F-ds-16", &["ds-t4"]);
}
