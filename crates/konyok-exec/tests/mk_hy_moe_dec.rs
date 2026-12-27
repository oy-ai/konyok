// SPDX-License-Identifier: Apache-2.0

//! F-hy-08 `mk/hy_moe_dec.rs` (T-M): the MoE FFN of `hy-t4` (decode, stretch and verify calls; prefill needs F-hy-02; needs F-hy-01). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn moe_ffn() {
    m3::frag("hy_moe", "hy_moe_dec", &["hy-t4"]);
}
