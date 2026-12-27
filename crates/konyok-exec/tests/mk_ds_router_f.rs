// SPDX-License-Identifier: Apache-2.0

//! F-ds-15 (oracle b): the fragment's launches occur in the recorded `ds-t4` calls.

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn ds_router() {
    m3::frag("ds_router", "F-ds-15", &["ds-t4"]);
}
