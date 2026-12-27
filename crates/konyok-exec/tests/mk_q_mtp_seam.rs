// SPDX-License-Identifier: Apache-2.0

//! S-q-8 (S, T-S): the seam of `mk/q_mtp.rs` ( §3.6) on `q4-t8`'s in-file MTP
//! head: one input stage, last combine and draft pick on the head's graph (and none of the
//! trunk's), header-only `prepare` (no token list: no sub-vocabulary), the pass register (a fill
//! pass stops after the attention, several rows bring the kept row back).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;
#[path = "common/mk_qb.rs"]
mod mk_qb;

const PASS: &str = "q.mtp.pass";

#[test]
fn the_heads_kernels() {
    let (rw, _, g) = mk_qb::mtp();
    for k in ["q_mtp_in", "q_mtp_post", "q_mtp_pick", "q_rows"] {
        assert_eq!(mk_qb::matches_on(&rw, &g, k).len(), 1, "{k}");
    }
    for k in ["q_last", "q_pick", "q_state"] {
        assert!(mk_qb::matches_on(&rw, &g, k).is_empty(), "{k}");
    }
    for k in ["q_mtp_in", "q_mtp_post", "q_mtp_pick"] {
        assert!(mk_q::matches(&rw, k).is_empty(), "trunk {k}");
    }
}

#[test]
fn prepare_and_passes() {
    let (rw, r, g) = mk_qb::mtp();
    let mut ld = mk_qb::mtp_load(&rw, &r, &g);
    let m = |k: &str| mk_qb::matches_on(&rw, &g, k).remove(0);
    let (post, pick) = (m("q_mtp_post"), m("q_mtp_pick"));
    let step = |nt: usize| m3::step(nt, 68, rw.max_t, rw.max_ctx);
    let l = mk_qb::emit(&g, &mut ld, "q_mtp_post", &post, step(1), &[]).unwrap();
    assert_eq!(mk_qb::names(&l), ["mtp_post", "mtp_keep_r"]);
    let l = mk_qb::emit(&g, &mut ld, "q_mtp_post", &post, step(3), &[]).unwrap();
    assert_eq!(mk_qb::names(&l), ["mtp_post", "mtp_keep_r", "mtp_r_to_x"]);
    let fill = [(PASS, [0, 0, 1, 1, 0, 0])];
    assert!(
        mk_qb::emit(&g, &mut ld, "q_mtp_post", &post, step(4), &fill)
            .unwrap()
            .is_empty()
    );
    assert!(
        mk_qb::emit(&g, &mut ld, "q_mtp_pick", &pick, step(4), &fill)
            .unwrap()
            .is_empty()
    );
    let chain = [(PASS, [3, u64::MAX, 0, 1, 0, 0])];
    let r = mk_qb::emit(&g, &mut ld, "q_mtp_pick", &pick, step(1), &chain);
    mk_qb::stub_or_launches(r, &["F-q-01"], "q_mtp_pick, chained draft");
    let names: Vec<&str> = ld.decls().scratch.iter().map(|s| s.0).collect();
    for s in ["q.mtp.h", "q.mtp.r", "q.mtp.am"] {
        assert!(names.contains(&s), "scratch {s}");
    }
}

/// The buffer of the drafted tokens holds a draft per row of the largest call, and a pass that would
/// pick past it is an error.
#[test]
fn drafts_stay_inside_their_buffer() {
    let (row, resolved, graph) = mk_qb::mtp();
    let mut load = mk_qb::mtp_load(&row, &resolved, &graph);
    let pick = mk_qb::matches_on(&row, &graph, "q_mtp_pick").remove(0);
    let step = m3::step(1, 68, row.max_t, row.max_ctx);
    let mut pass = |slot: usize| {
        let regs = [(PASS, [slot as u64 + 1, u64::MAX, 0, 1, 0, 0])];
        mk_qb::emit(&graph, &mut load, "q_mtp_pick", &pick, step.clone(), &regs)
    };
    let last = row.max_t.max(8) - 1;
    assert!(last > 8, "a call of more than eight rows");
    let launches = pass(last).unwrap();
    let argmax = launches
        .iter()
        .find(|launch| launch.name == "mtp_argmax")
        .unwrap();
    assert_eq!(argmax.bufs[1].off, 4 * last as u64);
    let error = pass(last + 1).unwrap_err().to_string();
    assert!(error.contains("MTP head: drafts"), "{error}");
}
