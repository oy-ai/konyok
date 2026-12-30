// SPDX-License-Identifier: Apache-2.0

//! F-ds-05 (oracle b): the fragment's launches occur in the recorded `ds-t4` calls (Engram at
//! layer 1).

#![cfg(target_vendor = "apple")]

use crate::m3;

#[test]
fn ds_engram() {
    m3::frag("ds_engram", "F-ds-05", &["ds-t4"]);
}
