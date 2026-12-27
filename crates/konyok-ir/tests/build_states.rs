// SPDX-License-Identifier: Apache-2.0

//! I03: `build::states`, `build::cache_kinds`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::DType;
use konyok_graph::cache::LayerCacheKind;
use konyok_ir::Graph;
use konyok_ir::build::{cache_kinds, states};
use konyok_ir::ty::StateKind;
use konyok_mdf::schema::Round;

fn node(name: &str, need: Option<StateKind>, id: Option<&str>) -> konyok_ir::Node {
    let mut n = snode(name, &[], need);
    n.state_id = id.map(String::from);
    n
}

fn g(nodes: Vec<konyok_ir::Node>) -> Graph {
    let mut g = graph(1, nodes);
    g.states = vec![
        kv("0.attn.kv", 0, 2, 64, None),
        rec("1.gdn.conv", 1, 4, 96),
        kv("3.attn.kv", 3, 8, 128, Some(Round::Q8_0)),
    ];
    g
}

#[test]
fn links_shared_state() {
    let mut g = g(vec![
        node("kv", Some(StateKind::Kv), Some("0.attn.kv")),
        node("attend", Some(StateKind::Kv), Some("0.attn.kv")),
        node("conv", Some(StateKind::Recurrent), Some("1.gdn.conv")),
        node("plain", None, None),
    ]);
    states(&mut g).unwrap();
    let st: Vec<Option<u32>> = g.nodes.iter().map(|n| n.state).collect();
    assert_eq!(st, [Some(0), Some(0), Some(1), None]);
}

#[test]
fn kind_mismatch() {
    let mut g = g(vec![node("kv", Some(StateKind::Kv), Some("1.gdn.conv"))]);
    assert!(err_text(states(&mut g)).contains("kv"));
}

#[test]
fn unknown_state() {
    let mut g = g(vec![node("kv", Some(StateKind::Kv), Some("9.attn.kv"))]);
    assert!(err_text(states(&mut g)).contains("9.attn.kv"));
}

#[test]
fn missing_state_id() {
    let mut g = g(vec![node("attend", Some(StateKind::Kv), None)]);
    assert!(err_text(states(&mut g)).contains("attend"));
}

#[test]
fn state_on_a_stateless_brick() {
    let mut g = g(vec![node("plain", None, Some("0.attn.kv"))]);
    assert!(err_text(states(&mut g)).contains("plain"));
}

#[test]
fn cache_kinds_per_layer() {
    let ks = cache_kinds(&g(vec![]), DType::F16);
    assert_eq!(
        ks,
        [
            LayerCacheKind::Kv {
                n_head_kv: 2,
                head_dim: 64,
                dtype: DType::F16,
                rotation: None
            },
            LayerCacheKind::Recurrent {
                conv_elems: 4,
                state_elems: 96
            },
            LayerCacheKind::None,
            LayerCacheKind::Kv {
                n_head_kv: 8,
                head_dim: 128,
                dtype: DType::quant("q8_0").unwrap(),
                rotation: None
            },
        ]
    );
}

#[test]
fn cache_kinds_first_state_of_a_layer_decides() {
    let mut g = g(vec![]);
    g.states.push(rec("0.extra", 0, 1, 1));
    assert!(matches!(
        cache_kinds(&g, DType::F32)[0],
        LayerCacheKind::Kv { .. }
    ));
}

#[test]
fn cache_kinds_empty() {
    assert!(cache_kinds(&graph(1, vec![]), DType::F16).is_empty());
}
