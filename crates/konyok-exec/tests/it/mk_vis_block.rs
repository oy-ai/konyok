// SPDX-License-Identifier: Apache-2.0

//! V10d `mk/vis_block.rs` (T-M): the `vision` call of `ds-t4-v` (kernel `vis_block`). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]

use crate::m3;

#[test]
fn vision_call() {
    m3::kernel("vis_block", &["ds-t4-v/mmproj"]);
}
