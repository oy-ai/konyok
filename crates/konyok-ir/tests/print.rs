// SPDX-License-Identifier: Apache-2.0

//! I04: `print::text`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::print::text;
use konyok_ir::{Dim, VKind, VTy};

#[test]
fn doc_example() {
    let mut g = graph(
        3,
        vec![
            gnode("t_embed", "tok", &[0], &[1]),
            gnode("t_kv", "attn.kv", &[1], &[2]),
        ],
    );
    g.nodes[1].layer = Some(0);
    g.nodes[1].state_id = Some("0.attn.kv".into());
    assert_eq!(
        text(&g),
        "in %0:ids[T]\n\
         n0 t_embed tok: %0:ids[T] -> %1:act[T,8]\n\
         n1 t_kv attn.kv @0: %1:act[T,8] -> %2:act[T,8] state 0.attn.kv\n"
    );
}

#[test]
fn several_values_and_kinds() {
    let mut g = graph(
        4,
        vec![
            gnode("t_route", "router", &[1], &[2]),
            gnode("t_mix", "mix", &[1, 2], &[3]),
        ],
    );
    g.vals[1].src = None;
    g.vals[2].ty = VTy::new(VKind::Sel, &[Dim::T, Dim::C(4)]);
    g.vals[3].ty = VTy::new(VKind::Idx, &[Dim::C(2), Dim::T]);
    assert_eq!(
        text(&g),
        "in %0:ids[T]\n\
         in %1:act[T,8]\n\
         n0 t_route router: %1:act[T,8] -> %2:sel[T,4]\n\
         n1 t_mix mix: %1:act[T,8], %2:sel[T,4] -> %3:idx[2,T]\n"
    );
}

#[test]
fn empty_ins_and_outs() {
    let g = graph(1, vec![gnode("t_sink", "sink", &[], &[])]);
    assert_eq!(text(&g), "in %0:ids[T]\nn0 t_sink sink: - -> -\n");
}

#[test]
fn empty_graph() {
    assert_eq!(text(&konyok_ir::Graph::default()), "");
}
