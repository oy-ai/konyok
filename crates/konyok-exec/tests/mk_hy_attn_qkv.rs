// SPDX-License-Identifier: Apache-2.0

//! F-hy-04 `mk/hy_attn_qkv.rs` (T-M): fragment `hy_attn_qkv` of the hy attention on `hy-t4` (layers with and without an own indexer; needs F-hy-01). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn own_indexer() {
    m3::frag("hy_attn_idx", "hy_attn_qkv", &["hy-t4"]);
}

#[test]
fn reused_selection() {
    m3::frag("hy_attn", "hy_attn_qkv", &["hy-t4"]);
}
