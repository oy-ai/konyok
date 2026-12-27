// SPDX-License-Identifier: Apache-2.0

//! S-q-6 (S, T-S): the seam of `mk/q_ffn.rs` ( §3.6): one router and one MoE
//! per layer (the dense FFN only without routing), header-only `prepare`, the decode / prefill
//! prologue, and the decode blocks (F-q-15 `rr`, F-q-16) against the recorded calls.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;
#[path = "common/mk_qb.rs"]
mod mk_qb;

#[test]
fn one_router_and_moe_per_layer() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        let all: Vec<Option<u32>> = (0..rw.r.kinds.len() as u32).map(Some).collect();
        for k in ["q_router", "q_moe"] {
            assert_eq!(mk_q::layers(&mk_q::matches(&rw, k)), all, "{name} {k}");
        }
        assert!(mk_q::matches(&rw, "q_dense").is_empty(), "{name}");
    }
}

#[test]
fn prepare_on_the_header() {
    for name in mk_q::ROWS {
        let rw = m3::row(name);
        mk_q::prepare_all(&rw, "q_router");
        let mut ld = mk_q::prepare_all(&rw, "q_moe");
        let names: Vec<&str> = ld.decls().scratch.iter().map(|s| s.0).collect();
        for s in [
            "q.lg", "q.ids", "q.wts", "q.sgate", "q.mid", "q.smid", "q.bo",
        ] {
            assert!(names.contains(&s), "{name}: scratch {s}");
        }
        let f = ld.fmts("q");
        assert!(!f.glu2.is_empty() && !f.down.is_empty(), "{name}: {f:?}");
    }
}

#[test]
fn decode_and_prefill_branches() {
    let rw = m3::row("q4-t8");
    let k = rw.r.hparams.get("n_expert_used").unwrap().as_i64().unwrap() as u32;
    let (_, moe) = mk_q::matches(&rw, "q_moe").remove(0);
    let (_, router) = mk_q::matches(&rw, "q_router").remove(0);
    let mut ld = mk_q::load(&rw);
    for nt in 1..=rw.max_t {
        let st = m3::step(nt, 0, rw.max_t, rw.max_ctx);
        let got = mk_qb::emit(&rw.g, &mut ld, "q_moe", &moe, st.clone(), &[]);
        let r = mk_qb::emit(&rw.g, &mut ld, "q_router", &router, st, &[]);
        if nt <= 8 {
            let l = got.unwrap();
            let n = mk_qb::names(&l);
            assert!(n.len() == 2 && n[0].starts_with("glu2_") && n[1].starts_with("down_"));
            assert_eq!(l[0].grid[2], nt as u32 * k + nt as u32, "nt {nt}");
            assert_eq!(mk_qb::names(&r.unwrap()), ["router_route"], "nt {nt}");
        } else {
            mk_qb::stub_or_launches(got, &["F-q-"], &format!("q_moe nt {nt}"));
            mk_qb::stub_or_launches(r, &["F-q-"], &format!("q_router nt {nt}"));
        }
    }
}

#[test]
fn decode_blocks_match_the_engine() {
    for name in mk_q::ROWS {
        for k in ["q_router", "q_moe"] {
            let n = mk_qb::blocks_on(k, name, &["decode", "verify"]);
            assert!(n > 0, "{name} {k}");
        }
    }
}
