// SPDX-License-Identifier: Apache-2.0

//! S-q-7 (S, T-S): the seam of `mk/q_head.rs` ( §3.6): one last combine, head
//! mix and pick per trunk, header-only `prepare`, the wanted rows (none: nothing after the last
//! combine), and F-q-20's block against every recorded token call.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;
#[path = "common/mk_qb.rs"]
mod mk_qb;

#[test]
fn one_each_on_the_trunk() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        for k in ["q_last", "q_rows", "q_pick"] {
            assert_eq!(mk_q::matches(&rw, k).len(), 1, "{name} {k}");
        }
        let (_, pick) = mk_q::matches(&rw, "q_pick").remove(0);
        let out = rw.g.nodes[pick.root as usize].outs[0];
        assert_eq!(Some(out), rw.g.logits, "{name}");
    }
}

#[test]
fn prepare_on_the_header() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        for k in ["q_last", "q_rows", "q_pick"] {
            let ld = mk_q::prepare_all(&rw, k);
            if k == "q_last" {
                let names: Vec<&str> = ld.decls().scratch.iter().map(|s| s.0).collect();
                assert!(
                    names.contains(&"q.mtp.h") && names.contains(&"q.xw"),
                    "{name}"
                );
            }
            if k == "q_pick" {
                assert!(
                    ld.decls().hints.iter().any(|h| h.2 == "logits"),
                    "{name}: the logits value"
                );
            }
        }
    }
}

#[test]
fn no_wanted_rows() {
    let rw = m3::row("q4-t8");
    let mut ld = mk_q::load(&rw);
    let mut st = m3::step(32, 0, rw.max_t, rw.max_ctx);
    st.want.clear();
    let (_, last) = mk_q::matches(&rw, "q_last").remove(0);
    let l = mk_qb::emit(&rw.g, &mut ld, "q_last", &last, st.clone(), &[]).unwrap();
    assert_eq!(mk_qb::names(&l), ["hc_post", "mtp_keep_h"]);
    for k in ["q_rows", "q_pick"] {
        let (_, m) = mk_q::matches(&rw, k).remove(0);
        assert!(
            mk_qb::emit(&rw.g, &mut ld, k, &m, st.clone(), &[])
                .unwrap()
                .is_empty()
        );
    }
    let st = m3::step(1, 0, rw.max_t, rw.max_ctx);
    let (_, m) = mk_q::matches(&rw, "q_pick").remove(0);
    let r = mk_qb::emit(&rw.g, &mut ld, "q_pick", &m, st, &[]);
    mk_qb::stub_or_launches(r, &["F-q-01"], "q_pick, one wanted row");
}

#[test]
fn last_combine_matches_the_engine() {
    for name in mk_q::ROWS {
        let n = mk_qb::blocks_on("q_last", name, &["prefill", "decode", "verify"]);
        assert_eq!(n, 9, "{name}: one block per token call");
    }
}
