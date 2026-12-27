// SPDX-License-Identifier: Apache-2.0

//! F-hy-02 `mk/hy_moe_pre.rs` (T-M): `moe_prefill`, through the MoE kernel of `hy-t4` (its prefill calls run it; needs F-hy-01, F-hy-08). Oracle (b): `fixtures/m3/<row>/dispatch.jsonl`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

#[test]
fn moe_prefill() {
    m3::kernel("hy_moe", &["hy-t4"]);
}
