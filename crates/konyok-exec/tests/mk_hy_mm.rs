// SPDX-License-Identifier: Apache-2.0

//! F-hy-01 `mk/hy_mm.rs` (T-M): the hy matmuls, through the dense FFN of `hy-t4` (layer 0; needs F-hy-07). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn dense_ffn_matmuls() {
    m3::frag("hy_dense", "hy_dense", &["hy-t4"]);
}
