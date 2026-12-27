// SPDX-License-Identifier: Apache-2.0

//! M1-21: `expand::ssa`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::expand::ssa;
use konyok_mdf::resolved::{FlatNode, Segment};

fn n(id: &str, ins: &[&str], outs: &[&str]) -> FlatNode {
    FlatNode {
        id: id.into(),
        op: "id".into(),
        segment: Segment::Pre,
        layer: None,
        kind: None,
        scope: String::new(),
        ins: strs(ins),
        outs: strs(outs),
        in_vals: vec![],
        out_vals: vec![],
        attrs: vec![],
        weights: vec![],
        state: None,
    }
}
fn vals(ns: &[FlatNode]) -> Vec<(Vec<u32>, Vec<u32>)> {
    ns.iter()
        .map(|x| (x.in_vals.clone(), x.out_vals.clone()))
        .collect()
}

#[test]
fn latest_binding() {
    let mut ns = vec![
        n("embed", &["tokens"], &["x"]),
        n("norm", &["x"], &["h"]),
        n("add", &["x", "h"], &["x"]),
        n("out", &["x"], &["logits"]),
    ];
    ssa(&mut ns).unwrap();
    assert_eq!(
        vals(&ns),
        vec![
            (vec![0], vec![1]),
            (vec![1], vec![2]),
            (vec![1, 2], vec![3]),
            (vec![3], vec![4])
        ]
    );
}

#[test]
fn in_and_out_of_one_node() {
    let mut ns = vec![
        n("a", &["tokens"], &["x"]),
        n("b", &["x"], &["x"]),
        n("c", &["x"], &["y"]),
    ];
    ssa(&mut ns).unwrap();
    assert_eq!(
        vals(&ns),
        vec![(vec![0], vec![1]), (vec![1], vec![2]), (vec![2], vec![3])]
    );
}

#[test]
fn several_outs_left_to_right_and_none() {
    let mut ns = vec![
        n("a", &["tokens"], &["p", "q"]),
        n("kv", &["q"], &[]),
        n("c", &["p", "q"], &["r"]),
    ];
    ssa(&mut ns).unwrap();
    assert_eq!(
        vals(&ns),
        vec![
            (vec![0], vec![1, 2]),
            (vec![2], vec![]),
            (vec![1, 2], vec![3])
        ]
    );
}

#[test]
fn old_values_are_cleared() {
    let mut a = n("a", &["tokens"], &["x"]);
    a.in_vals = vec![9, 9];
    a.out_vals = vec![7];
    let mut ns = vec![a];
    ssa(&mut ns).unwrap();
    assert_eq!(vals(&ns), vec![(vec![0], vec![1])]);
}

#[test]
fn undefined_names() {
    let mut b = n("wq", &["h"], &["q"]);
    b.layer = Some(5);
    let mut ns = vec![n("a", &["tokens"], &["x"]), b];
    let e = fails_with(ssa(&mut ns), ErrorKind::Format, "wq");
    let t = e.to_string();
    assert!(t.contains('h') && t.contains('5'), "{t}");
}

#[test]
fn tokens_is_read_only() {
    let mut ns = vec![n("a", &["tokens"], &["tokens"])];
    fails_with(ssa(&mut ns), ErrorKind::Format, "tokens");
}

#[test]
fn empty_graph() {
    let mut ns: Vec<FlatNode> = vec![];
    ssa(&mut ns).unwrap();
}

#[test]
fn reading_a_name_before_it_is_written() {
    let mut ns = vec![n("a", &["x"], &["x"])];
    fails_with(ssa(&mut ns), ErrorKind::Format, "x");
}

/// NV2 (S5 fallback): `media` and `media_pos` are read-only inputs; they get the ids after every
/// written value (outs 1..=N: media N + 1, media_pos N + 2), so graphs that do not read them keep
/// their numbering.
#[test]
fn media_inputs_follow_the_written_values() {
    let mut ns = vec![
        n("embed", &["tokens"], &["x"]),
        n(
            "inject",
            &["tokens", "x", "media", "media_pos"],
            &["x", "pos"],
        ),
        n("out", &["x", "pos"], &["logits"]),
    ];
    ssa(&mut ns).unwrap();
    assert_eq!(
        vals(&ns),
        vec![
            (vec![0], vec![1]),
            (vec![0, 1, 5, 6], vec![2, 3]),
            (vec![2, 3], vec![4])
        ]
    );
    for name in ["media", "media_pos", "image"] {
        let mut ns = vec![n("a", &["tokens"], &[name])];
        fails_with(ssa(&mut ns), ErrorKind::Format, name);
    }
}

/// N07 re-spec: only the extra inputs a graph reads get ids, `media` before `media_pos`; a graph
/// reading only `media_pos` gets it as N + 1 (no unwritten value N + 1 for `media`).
#[test]
fn media_pos_alone_follows_the_written_values() {
    let mut ns = vec![
        n("embed", &["tokens"], &["x"]),
        n("rope", &["x", "media_pos"], &["x"]),
        n("out", &["x"], &["logits"]),
    ];
    ssa(&mut ns).unwrap();
    assert_eq!(
        vals(&ns),
        vec![
            (vec![0], vec![1]),
            (vec![1, 4], vec![2]),
            (vec![2], vec![3])
        ]
    );
    let mut ns = vec![
        n("embed", &["tokens"], &["x"]),
        n("inj", &["tokens", "x", "media"], &["x"]),
    ];
    ssa(&mut ns).unwrap();
    assert_eq!(
        vals(&ns),
        vec![(vec![0], vec![1]), (vec![0, 1, 3], vec![2])]
    );
}
