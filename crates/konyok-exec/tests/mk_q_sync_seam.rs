// SPDX-License-Identifier: Apache-2.0

//! S-q-10 (S, T-S): the seam of `mk/q_sync.rs` ( §3.6, Q2): a plan without a
//! memory budget (every M3 row) streams no layer: no sync point, the banks read in place (the
//! decode experts are exactly `glu2` and `down` for every verify size).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;
#[path = "common/mk_qb.rs"]
mod mk_qb;

#[test]
fn resident_without_a_budget() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let mut ld = mk_q::load(&rw);
        for (l, m) in mk_q::matches(&rw, "q_moe") {
            for nt in 1..=8 {
                let st = m3::step(nt, 0, rw.max_t, rw.max_ctx);
                let got = mk_qb::emit(&rw.g, &mut ld, "q_moe", &m, st, &[]).unwrap();
                assert_eq!(got.len(), 2, "{name} layer {l:?} nt {nt}");
                assert!(
                    matches!(got[0].bufs[0].id, konyok_ir::kernel::BufId::W(_)),
                    "{name} layer {l:?}"
                );
            }
        }
    }
}
