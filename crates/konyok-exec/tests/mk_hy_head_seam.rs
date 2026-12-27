// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-4 (`mk/hy_head.rs`): `hy_embed` and `hy_head` once each; header-only `prepare`
//! (the output's GEMV format); prologues on every call (the wanted rows of a step).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_seam.rs"]
mod mk_seam;

#[test]
fn matches() {
    let t = mk_seam::tile("hy-t4", "decode");
    let ids = t.ids();
    assert_eq!(ids.first(), Some(&("hy_embed", None)));
    assert_eq!(ids.last(), Some(&("hy_head", None)));
    assert_eq!(t.per_layer("hy_embed").values().sum::<usize>(), 1);
    assert_eq!(t.per_layer("hy_head").values().sum::<usize>(), 1);
}

#[test]
fn prepare_and_prologue() {
    let ks = ["hy_embed", "hy_head"];
    let mut t = mk_seam::tile("hy-t4", "decode");
    assert_eq!(t.prepare(&ks), 2);
    assert!(!t.ld.fmts("hy").gemv.is_empty());
    t.prologue(&ks);
}
