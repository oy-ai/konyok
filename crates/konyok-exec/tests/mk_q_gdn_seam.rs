// SPDX-License-Identifier: Apache-2.0

//! S-q-3 (S, T-S): the seam of `mk/q_gdn.rs` ( §3.6): one match per GDN layer,
//! header-only `prepare` (fused and separate tensors), the block's state as three parts (the two
//! conv histories, the delta-net state). The prologue table is a unit test in `mk/q_gdn.rs`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;

#[test]
fn one_per_gdn_layer() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ms = mk_q::matches(&rw, "q_gdn");
        let want: Vec<Option<u32>> = mk_q::layers_of(&rw, "gdn").into_iter().map(Some).collect();
        assert!(!want.is_empty(), "{name}");
        assert_eq!(mk_q::layers(&ms), want, "{name}");
    }
}

#[test]
fn prepare_on_the_header() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ld = mk_q::prepare_all(&rw, "q_gdn");
        let n = mk_q::layers_of(&rw, "gdn").len();
        let parts: Vec<(u32, u8)> = ld.decls().state.iter().map(|s| (s.0, s.1)).collect();
        assert_eq!(parts.len(), 3 * n, "{name}: {parts:?}");
        for s in ld.decls().state.iter() {
            assert_eq!(s.2, 0, "{name}: a GDN state does not grow with the context");
            assert!(s.3 > 0, "{name}: state {s:?}");
        }
    }
}
