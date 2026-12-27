// SPDX-License-Identifier: Apache-2.0

//! V10e `mk/vis_proj.rs` (T-M): the `vision` call of `ds-t4-v` (kernel `vis_proj`). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn vision_call() {
    m3::kernel("vis_proj", &["ds-t4-v/mmproj"]);
}
