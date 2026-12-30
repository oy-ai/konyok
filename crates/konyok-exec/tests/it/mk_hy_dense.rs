// SPDX-License-Identifier: Apache-2.0

//! F-hy-07 `mk/hy_dense.rs` (T-M): the dense FFN of `hy-t4` (layer 0; needs F-hy-01). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]

use crate::m3;

#[test]
fn dense_ffn() {
    m3::kernel("hy_dense", &["hy-t4"]);
}
