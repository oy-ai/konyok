// SPDX-License-Identifier: Apache-2.0

//! F-ds-07 (oracle b): the fragment's launches occur in the recorded `ds-t4` calls.

#![cfg(target_vendor = "apple")]

use crate::m3;

#[test]
fn ds_hc_pre() {
    m3::frag("ds_hc_pre", "F-ds-07", &["ds-t4"]);
}
