// SPDX-License-Identifier: Apache-2.0

//! S-q-1 (S, T-S): the seam of `mk/q_embed.rs` ( §3.6): one match per q row,
//! header-only `prepare`, and oracle (b): the embedding launch (the PLE host job is not a launch)
//! equals the recorded one in every call.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;

#[test]
fn one_match_per_row() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ms = mk_q::matches(&rw, "q_embed");
        assert_eq!(mk_q::layers(&ms), vec![None], "{name}");
    }
}

#[test]
fn prepare_on_the_header() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ld = mk_q::prepare_all(&rw, "q_embed");
        let names: Vec<&str> = ld.decls().scratch.iter().map(|s| s.0).collect();
        for s in ["q.xs0", "q.xs1", "q.pemb", "q.placeholder"] {
            assert!(names.contains(&s), "{name}: scratch {s}");
        }
    }
}

#[test]
fn trace() {
    m3::kernel("q_embed", &mk_q::ROWS);
}
