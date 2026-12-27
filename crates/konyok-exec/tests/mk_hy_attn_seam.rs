// SPDX-License-Identifier: Apache-2.0

//! Seam S-hy-2 (`mk/hy_attn.rs`): `hy_attn_kv` per layer, `hy_attn_idx` on the layers that own
//! an indexer (hy-t4: 0, 1), `hy_attn` on the others; header-only `prepare` (a kv cache per
//! layer, an indexer cache per owner); prologues (the prologue table is the module's unit test).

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
    for kind in ["prefill", "decode", "verify"] {
        let t = mk_seam::tile("hy-t4", kind);
        assert_eq!(t.per_layer("hy_attn_kv"), layers(&[0, 1, 2, 3]), "{kind}");
        assert_eq!(t.per_layer("hy_attn_idx"), layers(&[0, 1]), "{kind}");
        assert_eq!(t.per_layer("hy_attn"), layers(&[2, 3]), "{kind}");
    }
}

#[test]
fn prepare_and_prologue() {
    let ks = ["hy_attn_kv", "hy_attn_idx", "hy_attn"];
    let mut t = mk_seam::tile("hy-t4", "decode");
    assert_eq!(t.prepare(&ks), 8);
    let st = &t.ld.decls().state;
    assert_eq!(st.len(), 6, "{st:?}");
    assert_eq!(st.iter().filter(|s| s.2 == 576 * 2).count(), 4, "{st:?}");
    assert_eq!(st.iter().filter(|s| s.2 == 128 * 2).count(), 2, "{st:?}");
    t.prologue(&ks);
}
