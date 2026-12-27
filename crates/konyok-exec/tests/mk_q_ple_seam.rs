// SPDX-License-Identifier: Apache-2.0

//! S-q-5 (S, T-S): the seam of `mk/q_ple.rs` ( §3.6): one match on the PLE layer
//! of the PLE rows (none on Qwen4 dense), with the previous layer's combine; header-only `prepare`
//! and the conv history as one state part.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;

#[test]
fn one_on_the_ple_layer() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ms = mk_q::matches(&rw, "q_ple");
        let want: Vec<Option<u32>> = mk_q::ple_layer(&rw).into_iter().map(Some).collect();
        assert_eq!(mk_q::layers(&ms), want, "{name}");
        for (l, m) in &ms {
            assert_eq!(mk_q::has(m, "post"), l.unwrap() > 0, "{name}: the combine");
        }
    }
}

#[test]
fn prepare_on_the_header() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ld = mk_q::prepare_all(&rw, "q_ple");
        let n = mk_q::matches(&rw, "q_ple").len();
        assert_eq!(ld.decls().state.len(), n, "{name}");
    }
}
