// SPDX-License-Identifier: Apache-2.0

//! 5M01b (O): a residual stream renamed across a boundary. A block
//! `in: [x] out: [y]` (tiny toyllama) carries `x` into layer 0 and `block/y` after it; looped
//! MDFs (dory) carry `x` / `layer/x2`. [`konyok_mdf::compose::unify`] renames the values carried at
//! every boundary to one name (the first boundary's), checking that every read still reads the
//! value it read before; [`konyok_mdf::compose::resolve`] unifies each part.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
mod m5;
use common::*;
use konyok_mdf::compose::{carried, stream, unify};
use konyok_mdf::resolved::{FlatNode, Segment};
use m5::*;
use serde_json::json;

/// The toy llama with its layer body in a block `layer` (`in: [x] out: [y]`).
fn renamed_doc() -> konyok_mdf::node::Node {
    let mut j = toy_json();
    let body = j["graph"][1]["layers"].clone();
    let mut body = body.as_array().unwrap().clone();
    body.last_mut().unwrap()["out"] = json!("y");
    j["blocks"]["layer"] = json!({"in": ["x"], "out": ["y"], "body": body});
    j["graph"][1]["layers"] = json!([{"use": "layer", "in": ["x"], "out": ["x"]}]);
    node(j)
}

/// The value each read reads: the (node, output) last writing its name before it.
fn reads(ns: &[FlatNode]) -> Vec<Vec<Option<(usize, usize)>>> {
    let mut last = std::collections::HashMap::new();
    ns.iter()
        .enumerate()
        .map(|(i, n)| {
            let r = n.ins.iter().map(|x| last.get(x).copied()).collect();
            for (j, o) in n.outs.iter().enumerate() {
                last.insert(o.clone(), (i, j));
            }
            r
        })
        .collect()
}

#[test]
fn a_renamed_block_output_is_not_one_name() {
    let r = resolve_in(renamed_doc(), &toy_ix(8, &WORDS));
    let e = stream(&r).unwrap_err().to_string();
    assert!(e.contains("layer/y"), "{e}");
}

#[test]
fn unify_renames_the_carried_values_to_the_first_name() {
    let r = resolve_in(renamed_doc(), &toy_ix(8, &WORDS));
    let u = unify(r.clone()).unwrap();
    assert_eq!(stream(&u).unwrap(), "x");
    assert_eq!(reads(&u.nodes), reads(&r.nodes), "same dataflow");
    assert_eq!(u.nodes.len(), r.nodes.len());
    for (a, b) in u.nodes.iter().zip(&r.nodes) {
        assert_eq!((&a.id, &a.op, a.layer), (&b.id, &b.op, b.layer));
        assert_eq!((&a.in_vals, &a.out_vals), (&b.in_vals, &b.out_vals));
    }
}

#[test]
fn unify_keeps_a_graph_that_has_one_name() {
    for r in [toy_r(), ds_r(), chain(2, None)] {
        assert_eq!(unify(r.clone()).unwrap(), r);
    }
}

#[test]
fn unify_follows_the_latest_write_at_a_boundary() {
    let ns = vec![
        nd("embed", Segment::Pre, None, &["tokens"], &["x"]),
        nd("l0", Segment::Layers, Some(0), &["x"], &["l/y"]),
        nd("keep", Segment::Layers, None, &["l/y"], &["h_in"]),
        nd("mix", Segment::Layers, None, &["l/y", "h_in"], &["x"]),
        nd("l1", Segment::Layers, Some(1), &["x", "h_in"], &["l/y"]),
        nd("out", Segment::Post, None, &["l/y"], &["logits"]),
    ];
    let r = rs(ns, 2);
    assert!(stream(&r).is_err());
    let u = unify(r.clone()).unwrap();
    assert_eq!(stream(&u).unwrap(), "x");
    assert_eq!(reads(&u.nodes), reads(&r.nodes));
    assert_eq!(u.nodes[1].outs, ["x"]);
    assert_eq!(u.nodes[2].ins, ["x"]);
    assert_eq!(u.nodes[4].ins, ["x", "h_in"]);
    assert_eq!(u.nodes[5].ins, ["x"]);
}

#[test]
fn two_names_written_together_stay_ambiguous() {
    let e = unify(chain(2, Some("skip"))).unwrap_err().to_string();
    assert!(e.contains("skip") && e.contains('x'), "{e}");
}

#[test]
fn a_rename_that_changes_a_read_is_refused() {
    let ns = vec![
        nd("embed", Segment::Pre, None, &["tokens"], &["x"]),
        nd("a", Segment::Layers, Some(0), &["x"], &["l/y"]),
        nd("b", Segment::Layers, Some(0), &["l/y"], &["x"]),
        nd("c", Segment::Layers, Some(0), &["l/y"], &["l/y"]),
        nd("d", Segment::Layers, Some(0), &["x", "l/y"], &["l/w"]),
        nd("l1", Segment::Layers, Some(1), &["l/y"], &["l/y"]),
        nd("out", Segment::Post, None, &["l/y"], &["logits"]),
    ];
    let e = unify(rs(ns, 2)).unwrap_err().to_string();
    assert!(e.contains('d') && e.contains("x"), "{e}");
}

#[test]
fn compose_resolves_a_renamed_source() {
    let srcs = srcs3();
    let look = |_: &str, _: &konyok_mdf::resolved::SourceIx, _: Option<&str>| Ok(renamed_doc());
    let doc = compose_doc(json!([
        {"take": "a.pre"},
        {"take": "a.layers", "range": [0, 1]},
        {"take": "a.layers", "range": [1, 2]},
        {"take": "a.post"}
    ]));
    let c = konyok_mdf::compose::resolve(doc, &srcs, &look, &[], &LIM).unwrap();
    assert_eq!(stream(&c.parts["a"]).unwrap(), "x");
    let plain = resolve_in(renamed_doc(), &toy_ix(8, &WORDS));
    assert_eq!(c.r.nodes.len(), plain.nodes.len());
    for (a, b) in c.r.nodes.iter().zip(&plain.nodes) {
        assert_eq!(
            (&a.op, &a.in_vals, &a.out_vals),
            (&b.op, &b.in_vals, &b.out_vals)
        );
    }
    assert!(carried(&c.r.nodes).is_empty());
}
