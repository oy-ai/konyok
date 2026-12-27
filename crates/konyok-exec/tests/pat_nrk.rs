// SPDX-License-Identifier: Apache-2.0

//! T02-q35-wire pattern `seams::P_ATTN_NRK` (O): what the PATTERN decides on the tiny qwen35 graph.
//! * it matches every gated attention block with `wo` as root, binding the q chain, the k chain,
//!   the `kv_append` the `attend` reads (`ver`) and the v / gate views;
//! * it does not match when the attend does not read that kv_append's output, or the k chain is
//!   not `rope(rms_norm(view(linear(h))))` of the same `h`;
//! * the ropes' extra inputs are `Pat::Rest`: q and k ropes with DIFFERENT pos inputs still match
//!   here; refusing them is the lift's guard (`f::nrk::pair`, test `nrk::nrk_pair_declines_ropes_
//!   that_differ`), as are the rope kinds (no `Grid`) and head_dim ≤ 256 (the T02-q35-wire /
//!   T02-q35-attn stub tests).
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_exec::seams::{P_ATTN_GATED, P_ATTN_NRK};
use konyok_ir::Match;
use konyok_ir::ty::{Graph, NodeId};

fn qwen35() -> Graph {
    let (_, r) = resolved("qwen35", &tiny("qwen35", false));
    let mut g = konyok_ir::build::types(&r).unwrap();
    konyok_ir::build::weights(&mut g, &r).unwrap();
    konyok_ir::build::states(&mut g).unwrap();
    g
}

fn at(g: &Graph, root: NodeId) -> Option<Match> {
    konyok_ir::pat::find(g, &P_ATTN_NRK, root, &vec![false; g.nodes.len()])
}

/// Every match of the pattern, by root.
fn all(g: &Graph) -> Vec<Match> {
    (0..g.nodes.len() as NodeId)
        .filter_map(|r| at(g, r))
        .collect()
}

fn bound(m: &Match, b: &str) -> NodeId {
    m.nodes
        .iter()
        .find(|n| n.bind == b)
        .unwrap_or_else(|| panic!("bind {b}"))
        .id
}

fn kv_appends(g: &Graph) -> Vec<NodeId> {
    (0..g.nodes.len() as NodeId)
        .filter(|&i| g.nodes[i as usize].op == "kv_append")
        .collect()
}

/// The `wo` of the block whose attend reads `kv`'s output: attend → gate → linear.
fn wo_of(g: &Graph, kv: NodeId) -> NodeId {
    let ver = g.nodes[kv as usize].outs[0];
    let reader = |v: u32, op: &str| {
        g.nodes
            .iter()
            .position(|n| n.op == op && n.ins.contains(&v))
            .unwrap() as NodeId
    };
    let attend = reader(ver, "attend");
    let gate = reader(g.nodes[attend as usize].outs[0], "gate");
    reader(g.nodes[gate as usize].outs[0], "linear")
}

#[test]
fn nrk_pattern_matches_every_gated_attention_block_at_wo() {
    let g = qwen35();
    let kvs = kv_appends(&g);
    assert!(!kvs.is_empty());
    let ms = all(&g);
    assert_eq!(ms.len(), kvs.len(), "one match per full-attention block");
    for kv in kvs {
        let wo = wo_of(&g, kv);
        let m = at(&g, wo).unwrap_or_else(|| panic!("no match at {}", g.nodes[wo as usize].name));
        assert_eq!(m.root, wo);
        assert_eq!(bound(&m, "wo"), wo);
        assert_eq!(bound(&m, "kv_append"), kv);
        let binds: Vec<&str> = m.nodes.iter().map(|n| n.bind).collect();
        for b in [
            "wo",
            "gate",
            "attend",
            "q_rope",
            "q_norm",
            "q_view",
            "wq",
            "kv_append",
            "k_rope",
            "k_norm",
            "k_view",
            "wk",
            "v_view",
            "wv",
            "g_view",
        ] {
            assert!(binds.contains(&b), "bind {b} in {binds:?}");
        }
        assert_eq!(m.nodes.len(), 15, "{binds:?}");
        let ins0 = |b: &str| g.nodes[bound(&m, b) as usize].ins[0];
        assert_eq!(ins0("wq"), ins0("wk"));
        assert_eq!(ins0("wq"), ins0("wv"));
        let qg = m.vals.iter().find(|(n, _)| *n == "qg").unwrap().1;
        assert_eq!(qg, g.nodes[bound(&m, "wq") as usize].outs[0]);
        let used = vec![false; g.nodes.len()];
        assert!(konyok_ir::pat::find(&g, &P_ATTN_GATED, wo, &used).is_some());
    }
}

#[test]
fn nrk_pattern_needs_the_attend_to_read_the_kv_append() {
    let g = qwen35();
    let kv = kv_appends(&g)[0];
    let wo = wo_of(&g, kv);
    let m = at(&g, wo).unwrap();
    let mut h = g.clone();
    let v = h.nodes[bound(&m, "v_view") as usize].outs[0];
    h.nodes[bound(&m, "attend") as usize].ins[1] = v;
    assert!(at(&h, wo).is_none(), "attend not reading the kv_append");
    let mut h = g.clone();
    let other = h.nodes[bound(&m, "wq") as usize].outs[0];
    h.nodes[bound(&m, "wk") as usize].ins[0] = other;
    assert!(at(&h, wo).is_none(), "wk not reading the block's h");
    let mut h = g.clone();
    h.nodes[bound(&m, "k_norm") as usize].op = "l2_norm";
    assert!(at(&h, wo).is_none(), "k chain without rms_norm");
}

#[test]
fn nrk_pattern_leaves_rope_pos_inputs_to_the_guard() {
    let g = qwen35();
    let kv = kv_appends(&g)[0];
    let wo = wo_of(&g, kv);
    let m = at(&g, wo).unwrap();
    let (qr, kr) = (bound(&m, "q_rope") as usize, bound(&m, "k_rope") as usize);
    assert_eq!(
        g.nodes[qr].ins[1..],
        g.nodes[kr].ins[1..],
        "qwen35: one pos for q and k"
    );
    let mut h = g.clone();
    h.nodes[kr].ins.truncate(1);
    assert!(at(&h, wo).is_some(), "Rest: k rope without pos");
    let mut h = g.clone();
    let other = h.nodes[bound(&m, "q_norm") as usize].outs[0];
    h.nodes[kr].ins[1] = other;
    assert!(at(&h, wo).is_some(), "Rest: k rope with another pos");
}
