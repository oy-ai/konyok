// SPDX-License-Identifier: Apache-2.0

//! F-ds-18 (oracle b): the fragment's launches occur in the recorded `ds-t4` calls.

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn ds_pick() {
    m3::frag("ds_pick", "F-ds-18", &["ds-t4"]);
}

#[test]
fn ds_pick_sample() {
    m3::frag("ds_pick_sample", "F-ds-18", &["ds-t4"]);
}
