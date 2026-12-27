// SPDX-License-Identifier: Apache-2.0

//! F-hy-03 `mk/hy_hc_f.rs` (T-M): the hyper-connection launches (`hc_dots`, `hc_mix`, `hc_norm`, `hc_post_dots`) of `hy-t4`. Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn first_dots_and_mix() {
    m3::kernel("hy_hc_dots", &["hy-t4"]);
}

#[test]
fn layer_mixes() {
    m3::kernel("hy_hc", &["hy-t4"]);
}

#[test]
fn posts() {
    m3::kernel("hy_hc_post", &["hy-t4"]);
}
