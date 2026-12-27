// SPDX-License-Identifier: Apache-2.0

//! S-q-9 (S, T-S): the seam of `mk/q_state.rs` ( §3.6): the call prologue over
//! the trunk's embedding (S-q-1's `q_embed` inside), the snapshot parts of every GDN and PLE
//! state, and the rollback (F-q-25) only with a pending one.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;
#[path = "common/mk_qb.rs"]
mod mk_qb;

#[test]
fn over_the_embedding() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let s = mk_q::matches(&rw, "q_state");
        let e = mk_q::matches(&rw, "q_embed");
        assert_eq!(s.len(), 1, "{name}");
        assert_eq!(s[0].1.root, e[0].1.root, "{name}");
    }
}

#[test]
fn snapshot_parts() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let ld = mk_q::prepare_all(&rw, "q_state");
        let gdn: Vec<u32> =
            rw.g.nodes
                .iter()
                .filter(|n| n.op == "gdn")
                .filter_map(|n| n.state)
                .collect();
        assert_eq!(gdn.len(), mk_q::layers_of(&rw, "gdn").len(), "{name}");
        let parts = &ld.decls().state;
        for st in gdn {
            for p in 0..5u8 {
                assert!(
                    parts.iter().any(|d| (d.0, d.1) == (st, p)),
                    "{name}: state {st} part {p}"
                );
            }
        }
        let ple =
            rw.g.nodes
                .iter()
                .find(|n| n.op == "ngram_gate")
                .and_then(|n| n.state);
        if mk_q::ple_layer(&rw).is_some() {
            let st = ple.unwrap();
            assert!(
                parts.iter().any(|d| (d.0, d.1) == (st, 1)),
                "{name}: PLE snapshots"
            );
        }
    }
}

#[test]
fn rollback_only_when_pending() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let (_, m) = mk_q::matches(&rw, "q_state").remove(0);
        let mut ld = mk_q::load(&rw);
        ld.set_undo_rows(8);
        let st = m3::step(1, 72, rw.max_t, rw.max_ctx);
        let l = mk_qb::emit(&rw.g, &mut ld, "q_state", &m, st.clone(), &[]).unwrap();
        assert_eq!(mk_qb::names(&l), ["embed"], "{name}");
        let l = mk_qb::emit(
            &rw.g,
            &mut ld,
            "q_state",
            &m,
            st,
            &[("seq.rb", [2, 0, 0, 0, 0, 0])],
        )
        .unwrap();
        let mut want = Vec::new();
        for _ in mk_q::layers_of(&rw, "gdn") {
            want.extend(["rb_ssm", "rb_conv"]);
        }
        if mk_q::ple_layer(&rw).is_some() {
            want.push("rb_ple");
        }
        want.push("embed");
        assert_eq!(mk_qb::names(&l), want, "{name}");
    }
}

/// A rollback into a prefill chunk (no snapshots there) is an error of its request. The register is
/// set under its per-call and its kept name.
#[test]
fn rollback_past_the_snapshots_is_an_error() {
    let rows_kept = 94;
    for name in mk_q::ROWS {
        let row = m3::row(name);
        let (_, found) = mk_q::matches(&row, "q_state").remove(0);
        let mut load = mk_q::load(&row);
        let step = m3::step(1, 72, row.max_t, row.max_ctx);
        let pending = [rows_kept, 0, 0, 0, 0, 0];
        let registers = [("q.rb", pending), ("seq.rb", pending)];
        let refused = mk_qb::emit(&row.g, &mut load, "q_state", &found, step, &registers);
        let error = refused.unwrap_err().to_string();
        assert!(error.contains("rollback to row 94"), "{name}: {error}");
    }
}

#[test]
fn the_embedding_as_recorded() {
    for name in mk_q::ROWS {
        let n = mk_qb::blocks_on("q_state", name, &["prefill", "decode", "verify"]);
        assert_eq!(n, 9, "{name}");
    }
}
