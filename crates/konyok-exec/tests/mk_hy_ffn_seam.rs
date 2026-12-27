// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-3 (`mk/hy_ffn.rs`): `hy_dense` on the `n_dense_lead` layers (hy-t4: 0), `hy_moe`
//! (router, route, experts and the shared expert) on the others; header-only `prepare` (the
//! library's GLU, GLU2 and down formats); prologues.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_seam.rs"]
mod mk_seam;

use std::collections::BTreeMap;

fn layers(ls: &[u32]) -> BTreeMap<Option<u32>, usize> {
    ls.iter().map(|&l| (Some(l), 1)).collect()
}

#[test]
fn matches_per_layer() {
    let t = mk_seam::tile("hy-t4", "prefill");
    assert_eq!(t.per_layer("hy_dense"), layers(&[0]));
    assert_eq!(t.per_layer("hy_moe"), layers(&[1, 2, 3]));
}

#[test]
fn prepare_and_prologue() {
    let ks = ["hy_dense", "hy_moe"];
    let mut t = mk_seam::tile("hy-t4", "decode");
    assert_eq!(t.prepare(&ks), 4);
    let f = t.ld.fmts("hy").clone();
    assert_eq!(
        (f.glu.is_empty(), f.glu2.len(), f.down.len()),
        (false, 1, 1),
        "{f:?}"
    );
    t.prologue(&ks);
}
