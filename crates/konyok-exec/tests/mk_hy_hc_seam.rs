// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-1 (`mk/hy_hc.rs`): `hy_hc_dots` once (layer 0's attention mix), `hy_hc` on every
//! other layer mix, `hy_hc_post` twice per layer; header-only `prepare`; prologues.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_seam.rs"]
mod mk_seam;

use std::collections::BTreeMap;

fn layers(n: &[(u32, usize)]) -> BTreeMap<Option<u32>, usize> {
    n.iter().map(|&(l, c)| (Some(l), c)).collect()
}

#[test]
fn matches_per_layer() {
    let t = mk_seam::tile("hy-t4", "prefill");
    assert_eq!(t.per_layer("hy_hc_dots"), layers(&[(0, 1)]));
    assert_eq!(
        t.per_layer("hy_hc"),
        layers(&[(0, 1), (1, 2), (2, 2), (3, 2)])
    );
    assert_eq!(
        t.per_layer("hy_hc_post"),
        layers(&[(0, 2), (1, 2), (2, 2), (3, 2)])
    );
}

#[test]
fn prepare_and_prologue() {
    let ks = ["hy_hc_dots", "hy_hc", "hy_hc_post"];
    let mut t = mk_seam::tile("hy-t4", "decode");
    assert_eq!(t.prepare(&ks), 1 + 7 + 8);
    t.prologue(&ks);
}
