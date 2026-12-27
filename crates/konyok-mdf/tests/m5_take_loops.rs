// SPDX-License-Identifier: Apache-2.0

//! 5M01c (O): `take` of a looped MDF (dory). Ranges stay in FILE layers
//! (`0 <= lo <= hi <= kinds.len()`); a layer instance's file layer is the `<n>` of its weight
//! sites (`layers.<n>.`); loop glue (Layers-segment nodes without a layer) goes with the next
//! instance (the loop it opens). A range boundary inside a loop (file layers taken out of node
//! order) is refused naming the loop. Accept: `cargo test -p konyok-mdf --test m5_take_loops`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_mdf::compose::{At, PartRef, take};
use konyok_mdf::resolved::{FlatNode, Resolved, Segment, StateDecl, StateTy, WeightRef};
use m5::*;

/// An instance node of file layer `file`: one weight at site `layers.<file>.w`, state `<inst>.kv`.
fn inst(inst: u32, file: u32, ins: &[&str]) -> FlatNode {
    let mut n = nd(
        &format!("blk{inst}"),
        Segment::Layers,
        Some(inst),
        ins,
        &["l/y"],
    );
    n.weights = vec![WeightRef {
        slot: "w".into(),
        name: format!("blk.{file}.w"),
        src: "main".into(),
        optional: false,
        fallback: None,
        via: vec![],
        site: format!("layers.{file}.w"),
    }];
    n.state = Some(format!("{inst}.kv"));
    n
}

/// dory in small: input layer 0; a loop over file layers 1..3 run twice (glue before each
/// iteration); output layer 3. Instances 0 | 1 2 | 3 4 | 5; kinds 4.
fn looped() -> Resolved {
    let ns = vec![
        nd("embed", Segment::Pre, None, &["tokens"], &["x"]),
        inst(0, 0, &["x"]),
        nd("keep", Segment::Layers, None, &["l/y"], &["h_in"]),
        nd("mix", Segment::Layers, None, &["l/y", "h_in"], &["x"]),
        inst(1, 1, &["x"]),
        inst(2, 2, &["l/y"]),
        nd("mix", Segment::Layers, None, &["l/y", "h_in"], &["x"]),
        inst(3, 1, &["x"]),
        inst(4, 2, &["l/y"]),
        inst(5, 3, &["l/y"]),
        nd("out", Segment::Post, None, &["l/y"], &["logits"]),
    ];
    let mut r = rs(ns, 4);
    r.states = (0..6)
        .map(|i| StateDecl {
            id: format!("{i}.kv"),
            layer: Some(i),
            ty: StateTy::Kv {
                heads: 1,
                dim: 4,
                round: None,
            },
        })
        .collect();
    r
}

fn layers(lo: u32, hi: u32) -> PartRef {
    PartRef {
        src: "a".into(),
        segment: Segment::Layers,
        layers: Some((lo, hi)),
    }
}

fn ids(ns: &[FlatNode]) -> Vec<&str> {
    ns.iter().map(|n| n.id.as_str()).collect()
}

#[test]
fn the_loop_goes_whole_with_its_glue() {
    let (r, mut at) = (looped(), At::default());
    let a = take(&r, &layers(0, 1), "x", &mut at).unwrap();
    assert_eq!(ids(&a), ["blk0"]);
    assert_eq!((at.layer, at.kinds.len()), (1, 1));
    let b = take(&r, &layers(1, 3), "x", &mut at).unwrap();
    assert_eq!(
        ids(&b),
        ["keep", "mix", "blk1", "blk2", "mix", "blk3", "blk4"]
    );
    assert_eq!((at.layer, at.kinds.len()), (5, 3));
    let c = take(&r, &layers(3, 4), "x", &mut at).unwrap();
    assert_eq!(ids(&c), ["blk5"]);
    assert_eq!((at.layer, at.kinds.len(), at.states.len()), (6, 4, 6));
}

#[test]
fn valid_splits_reproduce_the_plain_layers() {
    let r = looped();
    let plain: Vec<&FlatNode> = r
        .nodes
        .iter()
        .filter(|n| n.segment == Segment::Layers)
        .collect();
    for cuts in [
        vec![0, 4],
        vec![0, 1, 4],
        vec![0, 3, 4],
        vec![0, 1, 3, 4],
        vec![0, 0, 4, 4],
    ] {
        let mut at = At::default();
        let mut got = Vec::new();
        for w in cuts.windows(2) {
            got.extend(take(&r, &layers(w[0], w[1]), "x", &mut at).unwrap());
        }
        assert_eq!(got.len(), plain.len(), "{cuts:?}");
        for (g, p) in got.iter().zip(&plain) {
            assert_eq!(
                (&g.id, g.layer, &g.state),
                (&p.id, p.layer, &p.state),
                "{cuts:?}"
            );
            let sites = |n: &FlatNode| n.weights.iter().map(|w| w.site.clone()).collect::<Vec<_>>();
            assert_eq!(sites(g), sites(p), "{cuts:?}");
        }
        let st: Vec<&str> = at.states.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(
            st,
            ["0.kv", "1.kv", "2.kv", "3.kv", "4.kv", "5.kv"],
            "{cuts:?}"
        );
        assert_eq!(at.kinds.len(), 4);
    }
}

#[test]
fn a_boundary_inside_a_loop_is_refused_naming_the_loop() {
    let r = looped();
    for (lo, hi) in [(0, 2), (2, 4), (1, 2), (2, 3)] {
        let e = fails(take(&r, &layers(lo, hi), "x", &mut At::default())).to_string();
        assert!(
            e.contains("loop") && e.contains("[1, 3)"),
            "{lo}..{hi}: {e}"
        );
    }
}

#[test]
fn a_later_part_takes_composed_indices() {
    let r = looped();
    let mut at = At {
        layer: 10,
        kinds: vec!["k".into(); 7],
        ..At::default()
    };
    let b = take(&r, &layers(1, 3), "x", &mut at).unwrap();
    let blk = |id: &str| b.iter().find(|n| n.id == id).unwrap();
    assert_eq!(blk("blk1").layer, Some(10));
    assert_eq!(blk("blk4").layer, Some(13));
    assert_eq!(blk("blk1").weights[0].site, "layers.7.w");
    assert_eq!(blk("blk4").weights[0].site, "layers.8.w");
    assert_eq!(blk("blk4").state.as_deref(), Some("13.kv"));
    assert_eq!(
        blk("blk4").weights[0].name,
        "blk.2.w",
        "tensor names keep the source index"
    );
    assert_eq!(at.layer, 14);
}

#[test]
fn an_instance_without_a_site_is_refused_when_looped() {
    let mut r = looped();
    r.nodes[5].weights.clear();
    fails(take(&r, &layers(1, 3), "x", &mut At::default()));
}
