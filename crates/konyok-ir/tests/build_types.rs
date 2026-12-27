// SPDX-License-Identifier: Apache-2.0

//! I01: `build::types`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_ir::build::types;
use konyok_ir::{Dim, VKind, VTy};

#[test]
fn types_a_chain() {
    let g = types(&tiny()).unwrap();
    assert_eq!(g.nodes.len(), 4);
    assert_eq!(g.vals.len(), 5);
    assert_eq!(g.vals[0].ty, VTy::new(VKind::Ids, &[Dim::T]));
    assert_eq!(g.vals[0].src, None);
    assert_eq!(g.vals[1].ty, act_t(8));
    assert_eq!(g.vals[3].ty, act_t(8));
    assert_eq!(g.vals[4].ty, act_t(64));
    for v in 1..5 {
        assert_eq!(g.vals[v].src, Some(v as u32 - 1));
    }
}

#[test]
fn nodes_keep_order_names_layers_and_attrs() {
    let r = tiny();
    let g = types(&r).unwrap();
    let names: Vec<&str> = g.nodes.iter().map(|n| n.name.as_str()).collect();
    assert_eq!(names, ["tok", "norm", "q", "head"]);
    let ops: Vec<&str> = g.nodes.iter().map(|n| n.op).collect();
    assert_eq!(ops, ["t_embed", "t_norm", "t_linear", "t_linear"]);
    assert_eq!(g.nodes[2].layer, Some(0));
    assert_eq!(g.nodes[3].layer, None);
    assert_eq!(g.nodes[2].ins, [2]);
    assert_eq!(g.nodes[2].outs, [3]);
    assert_eq!(g.nodes[0].attrs.0, r.nodes[0].attrs);
}

#[test]
fn sig_slots_are_unbound() {
    let g = types(&tiny()).unwrap();
    let l = &g.nodes[2];
    assert_eq!(l.sig.weights.len(), 2);
    assert_eq!(l.sig.weights[0].shape, [8, 8]);
    assert_eq!(l.w, [None, None]);
    assert_eq!(g.nodes[0].sig.weights[0].shape, [64, 8]);
    assert_eq!(g.nodes[0].w, [None]);
}

#[test]
fn logits_is_the_last_write_of_logits() {
    let g = types(&tiny()).unwrap();
    assert_eq!(g.logits, Some(4));
    let mut r = tiny();
    r.nodes
        .push(fnode("n2", "t_norm", None, &[4], &[("logits", 5)], &[]));
    assert_eq!(types(&r).unwrap().logits, Some(5));
}

#[test]
fn no_logits() {
    let mut r = tiny();
    r.nodes[3].outs = vec!["y".into()];
    assert_eq!(types(&r).unwrap().logits, None);
}

#[test]
fn state_ids_and_states_are_copied() {
    let nodes = vec![
        fnode(
            "tok",
            "t_embed",
            None,
            &[0],
            &[("x", 1)],
            &[("vocab", 4), ("dim", 8)],
        ),
        with_state(
            fnode("kv", "t_kv", Some(0), &[1], &[("k", 2)], &[]),
            "0.attn.kv",
        ),
    ];
    let r = resolved(nodes, vec![], vec![kv("0.attn.kv", 0, 2, 4, None)]);
    let g = types(&r).unwrap();
    assert_eq!(g.nodes[1].state_id.as_deref(), Some("0.attn.kv"));
    assert_eq!(g.nodes[1].state, None);
    assert_eq!(g.states, r.states);
}

#[test]
fn unknown_op_is_unsupported() {
    let mut r = tiny();
    r.nodes[1].op = "t_nope".into();
    let e = types(&r).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Unsupported);
    let s = e.to_string();
    assert!(s.contains("t_nope") && s.contains("norm"), "{s}");
}

#[test]
fn infer_error_names_the_node() {
    let nodes = vec![
        fnode(
            "tok",
            "t_embed",
            None,
            &[0],
            &[("x", 1)],
            &[("vocab", 4), ("dim", 8)],
        ),
        fnode("wide", "t_linear", None, &[1], &[("y", 2)], &[("out", 16)]),
        fnode("sum", "t_add", None, &[1, 2], &[("z", 3)], &[]),
    ];
    let s = err_text(types(&resolved(nodes, vec![], vec![])));
    assert!(s.contains("sum") && s.contains("differ"), "{s}");
}

#[test]
fn out_count_must_match() {
    let mut r = tiny();
    r.nodes[2].outs.push("extra".into());
    r.nodes[2].out_vals.push(5);
    assert!(err_text(types(&r)).contains('q'));
}

#[test]
fn bad_input_kind_is_refused() {
    let nodes = vec![fnode("n", "t_norm", None, &[0], &[("x", 1)], &[])];
    assert!(types(&resolved(nodes, vec![], vec![])).is_err());
}

/// N01 re-spec: a vision graph's input `image` is `pix[T,T,3]` (its output `rows`: `Family::output`).
#[test]
fn vision_input_and_output() {
    let mut r = tiny();
    r.family = konyok_mdf::schema::Family::Vision;
    r.nodes[3].outs = vec!["rows".into()];
    assert!(err_text(types(&r)).contains("tok"));
    let mut r = resolved(vec![], vec![], vec![]);
    r.family = konyok_mdf::schema::Family::Vision;
    let g = types(&r).unwrap();
    assert_eq!(
        g.vals[0].ty,
        VTy::new(VKind::Pix, &[Dim::T, Dim::T, Dim::C(3)])
    );
    assert_eq!(g.logits, None);
}

/// CFIX2 (NV2 / S5): `media` is typed at its first reader as a[T,E], E the width of the reader's
/// other activation input; without one it is refused, naming the node.
#[test]
fn media_takes_the_width_of_its_reader() {
    let mut r = tiny();
    let mut inj = fnode("inj", "t_add", None, &[1, 0], &[("x", 2)], &[]);
    inj.ins = vec!["x".into(), "media".into()];
    r.nodes.insert(1, inj);
    for (k, n) in r.nodes.iter_mut().enumerate().skip(2) {
        n.in_vals = vec![k as u32];
        n.out_vals = vec![k as u32 + 1];
    }
    let n_all: u32 = r.nodes.iter().map(|n| n.out_vals.len() as u32).sum();
    r.nodes[1].in_vals[1] = n_all + 1;
    let g = types(&r).unwrap();
    let m = &g.vals[n_all as usize + 1];
    assert_eq!((&m.ty, m.src), (&act_t(8), None));
    let mut bad = r.clone();
    bad.nodes[1].op = "t_norm".into();
    bad.nodes[1].in_vals = vec![n_all + 1];
    bad.nodes[1].ins = vec!["media".into()];
    assert!(err_text(types(&bad)).contains("inj"));
}

/// N07 re-spec: a graph that reads only `media_pos` types (its id is N + 1, no unwritten value
/// in between; konyok-mdf `expand::ssa`), as `pos[T,4]` with `src: None`.
#[test]
fn media_pos_alone_types() {
    let mut r = tiny();
    let n_all: u32 = r.nodes.iter().map(|n| n.out_vals.len() as u32).sum();
    let mut p = fnode("p", "t_pos", None, &[n_all + 1], &[("pe", n_all + 2)], &[]);
    p.ins = vec!["media_pos".into()];
    r.nodes.push(p);
    let g = types(&r).unwrap();
    let m = &g.vals[n_all as usize + 1];
    assert_eq!(
        (&m.ty, m.src),
        (&VTy::new(VKind::Pos, &[Dim::T, Dim::C(4)]), None)
    );
    assert_eq!(g.vals.len(), n_all as usize + 3);
}
