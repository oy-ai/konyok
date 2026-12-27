// SPDX-License-Identifier: Apache-2.0

//! V10c `mk/vis_patch.rs` (T-M): the `vision` call of `ds-t4-v` (kernel `vis_patch`). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn vision_call() {
    m3::kernel("vis_patch", &["ds-t4-v/mmproj"]);
}
