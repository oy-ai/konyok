// SPDX-License-Identifier: Apache-2.0

//! V11b: the vision and embedding-row calls of `ds-t4-v` (oracle b).

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn vision_and_embd() {
    m3::full_kinds("ds-t4-v", &["vision", "embd"]);
}
