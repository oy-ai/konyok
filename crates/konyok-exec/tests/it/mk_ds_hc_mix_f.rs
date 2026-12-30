// SPDX-License-Identifier: Apache-2.0

//! F-ds-06 (oracle b): the fragment's launches occur in the recorded `ds-t4` calls.

#![cfg(target_vendor = "apple")]

use crate::m3;

#[test]
fn ds_hc_mix() {
    m3::frag("ds_hc_mix", "F-ds-06", &["ds-t4"]);
}

#[test]
fn ds_hc_post_d() {
    m3::frag("ds_hc_post_d", "F-ds-06", &["ds-t4"]);
}
