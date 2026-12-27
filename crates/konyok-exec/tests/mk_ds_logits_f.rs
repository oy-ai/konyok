// SPDX-License-Identifier: Apache-2.0

//! F-ds-17 (oracle b): the fragment's launches occur in the recorded `ds-t4` calls.

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn ds_logits() {
    m3::frag("ds_logits", "F-ds-17", &["ds-t4"]);
}
