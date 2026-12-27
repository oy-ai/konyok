// SPDX-License-Identifier: Apache-2.0

//! S-q-4 (S, T-S): the seam of `mk/q_attn.rs` ( §3.6): `q_attn` on the QSA
//! layers, `q_attn_d` on the other attention layers, `q_attn_kv` (no launches) on every one;
//! header-only `prepare`; the caches as state parts (K, V per context token; index keys and pools
//! on QSA layers).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;

/// `q4p-t8` has the one attention layer without an indexer.
const ROWS: [&str; 3] = ["q38-t8", "q4-t8", "q4p-t8"];

#[test]
fn one_per_attention_layer() {
    for name in ROWS {
        let rw = m3::row(name);
        let all = mk_q::layers_of(&rw, "attention");
        let idx = mk_q::idx_layers(&rw);
        let dense: Vec<u32> = all.iter().copied().filter(|l| !idx.contains(l)).collect();
        let some = |v: &[u32]| v.iter().map(|&l| Some(l)).collect::<Vec<_>>();
        assert!(!all.is_empty(), "{name}");
        assert_eq!(
            mk_q::layers(&mk_q::matches(&rw, "q_attn")),
            some(&idx),
            "{name}"
        );
        assert_eq!(
            mk_q::layers(&mk_q::matches(&rw, "q_attn_d")),
            some(&dense),
            "{name}"
        );
        assert_eq!(
            mk_q::layers(&mk_q::matches(&rw, "q_attn_kv")),
            some(&all),
            "{name}"
        );
    }
}

#[test]
fn prepare_on_the_header() {
    for name in ROWS {
        let rw = m3::row(name);
        for k in ["q_attn", "q_attn_d", "q_attn_kv"] {
            let ld = mk_q::prepare_all(&rw, k);
            let st = &ld.decls().state;
            let n = mk_q::matches(&rw, k).len();
            match k {
                "q_attn_kv" => assert!(st.is_empty(), "{name}"),
                _ => {
                    let per = if k == "q_attn" { 4 } else { 2 };
                    assert_eq!(st.len(), per * n, "{name} {k}: {st:?}");
                    assert!(
                        st.iter()
                            .filter(|s| s.1 < 2)
                            .all(|s| s.2 > 0 || k == "q_attn")
                    );
                }
            }
        }
    }
}

/// QPOS: `rw` with a fresh graph input (`pos` / `lim`, as `inject` yields them in qwen35 rev 2 and
/// gemma4) appended to the inputs of every node `pick` selects.
fn with_extra(name: &str, pick: &dyn Fn(&konyok_ir::Node) -> bool) -> m3::Row {
    let mut rw = m3::row(name);
    let g = &mut rw.g;
    let v = g.vals.len() as u32;
    let ty = g.vals[g.nodes[0].ins[0] as usize].ty.clone();
    g.vals.push(konyok_ir::Value { ty, src: None });
    let mut n = 0;
    for node in g.nodes.iter_mut().filter(|x| pick(x)) {
        node.ins.push(v);
        n += 1;
    }
    assert!(n > 0, "{name}: nothing picked");
    rw
}

fn none_match(rw: &m3::Row, what: &str) {
    for k in ["q_attn", "q_attn_d", "q_attn_kv"] {
        assert!(
            mk_q::matches(rw, k).is_empty(),
            "{} {what}: {k} must decline (eager fallback)",
            rw.name
        );
    }
}

#[test]
fn rope_pos_declines() {
    for name in ROWS {
        let rw = with_extra(name, &|n| {
            n.op == "rope" && (n.name.contains("rope_q") || n.name.contains("rope_k"))
        });
        none_match(&rw, "rope(q|k, pos)");
        let rw = with_extra(name, &|n| n.op == "rope" && n.name.contains("rope_k"));
        none_match(&rw, "rope(k, pos)");
    }
}

#[test]
fn attend_lim_declines() {
    for name in ROWS {
        let rw = with_extra(name, &|n| n.op == "attend");
        none_match(&rw, "attend(.., lim)");
    }
}
