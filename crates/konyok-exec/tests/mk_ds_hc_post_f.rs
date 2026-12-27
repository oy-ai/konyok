// SPDX-License-Identifier: Apache-2.0

//! F-ds-08 (oracle b): the fragment's launches occur in the recorded `ds-t4` calls.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn ds_hc_post_d() {
    m3::frag("ds_hc_post_d", "F-ds-08", &["ds-t4"]);
}

#[test]
fn ds_hc_post() {
    m3::frag("ds_hc_post", "F-ds-08", &["ds-t4"]);
}
