// SPDX-License-Identifier: Apache-2.0

//! F-hy-09 `mk/hy_head_f.rs` (T-M): `embed` and the head of `hy-t4` (needs F-hy-01, F-hy-03). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn embed() {
    m3::kernel("hy_embed", &["hy-t4"]);
}

#[test]
fn head() {
    m3::kernel("hy_head", &["hy-t4"]);
}
