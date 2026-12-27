// SPDX-License-Identifier: Apache-2.0

//! U02: ranged `layers` (`expand::layer_range`, konyok-m2b DB1).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::resolved::{FlatNode, Segment, StateDecl};
use konyok_mdf::schema::{ExprText, Stmt};
use serde_json::{Value, json};

const KINDS: &[&str] = &["s", "f", "s", "f"];

fn blocks() -> Value {
    json!({"a": {"in": ["h"], "out": ["y"], "state": {"kv": {"kind": "kv", "heads": 1, "dim": 4}},
        "body": [{"op": "attend", "id": "att", "in": "h", "out": "y", "state": "kv"}]}})
}
fn body() -> Value {
    json!([
        {"op": "rms_norm", "id": "n", "in": "x", "out": "h", "w": {"g": "blk.{i}.norm"}},
        {"use": "a", "in": ["h"], "out": ["x"]}
    ])
}
fn ranged(lo: Value, hi: Value) -> Value {
    json!({"layers": body(), "range": [lo, hi]})
}
/// `graph` behind `embed(tokens) -> x`.
fn gr(graph: Value, blocks: Value) -> Value {
    let mut v = vec![json!({"op": "embed", "in": "tokens", "out": "x"})];
    v.extend(graph.as_array().unwrap().iter().cloned());
    g(Value::Array(v), blocks)
}
fn run(graph: Value) -> konyok_core::Result<(Vec<FlatNode>, Vec<StateDecl>)> {
    expand_graph(gr(graph, blocks()), &[("n_layer", int(4))], KINDS, LIM)
}

/// `[0,1]`, `repeat 2 × [1,3]`, `[n_layer-1, n_layer]`: file layers 0 1 2 1 2 3, instances 0..6.
fn mixed() -> Value {
    json!([
        ranged(json!(0), json!(1)),
        {"repeat": {"n": 2, "as": "r", "do": [ranged(json!(1), json!(3))]}},
        {"op": "id", "id": "mid", "in": "x", "out": "x"},
        ranged(json!("n_layer - 1"), json!("n_layer")),
        {"op": "linear", "id": "out", "in": "x", "out": "logits"}
    ])
}

#[test]
fn instances_count_up_over_file_layers() {
    let (n, st) = run(mixed()).unwrap();
    assert_eq!(n.len(), 1 + 6 * 2 + 1 + 1);
    let norms: Vec<&FlatNode> = n.iter().filter(|x| x.id == "n").collect();
    let files = [0, 1, 2, 1, 2, 3];
    for (k, x) in norms.iter().enumerate() {
        assert_eq!(x.layer, Some(k as u32), "instance");
        assert_eq!(x.weights[0].name, format!("blk.{}.norm", files[k]));
        assert_eq!(x.weights[0].site, format!("layers.{}.n", files[k]));
        assert_eq!(x.kind.as_deref(), Some(KINDS[files[k]]));
    }
    let att: Vec<Option<u32>> = n
        .iter()
        .filter(|x| x.op == "attend")
        .map(|x| x.layer)
        .collect();
    assert_eq!(att, (0..6).map(Some).collect::<Vec<_>>());
    let ids: Vec<&str> = st.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(
        ids,
        ["0.a.kv", "1.a.kv", "2.a.kv", "3.a.kv", "4.a.kv", "5.a.kv"]
    );
    assert!(
        st.iter()
            .enumerate()
            .all(|(k, s)| s.layer == Some(k as u32))
    );
    let mid = n.iter().find(|x| x.id == "mid").unwrap();
    assert_eq!(mid.layer, None);
    assert_eq!(n[10].state.as_deref(), Some("4.a.kv"));
}

#[test]
fn segments() {
    let (n, _) = run(mixed()).unwrap();
    let seg: Vec<Segment> = n.iter().map(|x| x.segment).collect();
    assert_eq!(seg[0], Segment::Pre);
    assert!(seg[1..n.len() - 1].iter().all(|s| *s == Segment::Layers));
    assert_eq!(seg[n.len() - 1], Segment::Post);
    let (n, _) = run(json!([ranged(json!(0), json!(2)), {"op": "id", "in": "x", "out": "x"}, {"op": "id", "in": "x", "out": "x"}])).unwrap();
    assert_eq!(n.len(), 7);
    assert_eq!(n[4].segment, Segment::Layers);
    assert_eq!((n[5].segment, n[6].segment), (Segment::Post, Segment::Post));
}

#[test]
fn switch_and_i_follow_the_file_layer() {
    let v = json!([
        {"layers": [{"switch": {
            "s": [{"op": "id", "id": "swa", "in": "x", "out": "x", "attrs": {"at": "i"}}],
            "f": [{"op": "id", "id": "full", "in": "x", "out": "x", "attrs": {"at": "i"}}]
        }}], "range": [1, 4]}
    ]);
    let (n, _) = run(v).unwrap();
    let ids: Vec<&str> = n.iter().map(|x| x.id.as_str()).collect();
    assert_eq!(ids, ["embed", "full", "swa", "full"]);
    assert_eq!(
        n.iter().map(|x| x.layer).collect::<Vec<_>>(),
        [None, Some(0), Some(1), Some(2)]
    );
    assert_eq!(
        n[1].attrs,
        [("at".to_string(), konyok_mdf::resolved::AttrVal::Val(int(1)))]
    );
}

#[test]
fn an_empty_range_is_fine() {
    let (n, st) = run(json!([ranged(json!(2), json!(2))])).unwrap();
    assert_eq!(n.len(), 1);
    assert!(st.is_empty());
}

#[test]
fn bounds() {
    for (lo, hi) in [
        (json!(2), json!(1)),
        (json!(0), json!(5)),
        (json!(-1), json!(2)),
        (json!(0), json!(1.5)),
        (json!("true"), json!(2)),
        (json!(0), json!("nope")),
    ] {
        fails_with(
            run(json!([ranged(lo.clone(), hi.clone())])),
            ErrorKind::Format,
            "",
        );
    }
}

#[test]
fn not_inside_use_or_layers() {
    let mut b = blocks();
    b["inner"] = json!({"in": ["h"], "out": ["h"], "body": [ranged(json!(0), json!(1))]});
    fails_with(
        expand_graph(
            gr(json!([{"use": "inner", "in": ["x"], "out": ["x"]}]), b),
            &[],
            KINDS,
            LIM,
        ),
        ErrorKind::Format,
        "layers",
    );
    fails_with(
        run(json!([{"layers": [ranged(json!(0), json!(1))]}])),
        ErrorKind::Format,
        "layers",
    );
    fails_with(
        run(json!([{"layers": [ranged(json!(0), json!(1))], "range": [0, 2]}])),
        ErrorKind::Format,
        "layers",
    );
}

#[test]
fn never_with_a_plain_layers() {
    fails_with(
        run(json!([{"layers": []}, ranged(json!(0), json!(1))])),
        ErrorKind::Format,
        "layers",
    );
    fails_with(
        run(json!([ranged(json!(0), json!(1)), {"layers": []}])),
        ErrorKind::Format,
        "layers",
    );
}

#[test]
fn instances_are_capped_by_max_layers() {
    let small = konyok_mdf::Limits {
        max_layers: 3,
        ..LIM
    };
    let v = gr(
        json!([ranged(json!(0), json!(2)), ranged(json!(2), json!(4))]),
        blocks(),
    );
    fails_with(expand_graph(v, &[], KINDS, small), ErrorKind::Format, "");
    let v = gr(
        json!([ranged(json!(0), json!(2)), ranged(json!(3), json!(4))]),
        blocks(),
    );
    assert_eq!(expand_graph(v, &[], KINDS, small).unwrap().1.len(), 3);
}

#[test]
fn plain_layers_unchanged() {
    let (n, st) = run(json!([{"layers": body()}])).unwrap();
    assert_eq!(n.len(), 9);
    assert_eq!(n[7].layer, Some(3));
    assert_eq!(n[7].weights[0].site, "layers.3.n");
    assert_eq!(st[3].id, "3.a.kv");
}

#[test]
fn the_statement_decodes() {
    let s: Stmt = serde_json::from_value(json!({"layers": [], "range": [0, "n_layer"]})).unwrap();
    assert_eq!(
        s,
        Stmt::LayerRange {
            body: vec![],
            lo: ExprText("0".into()),
            hi: ExprText("n_layer".into())
        }
    );
    assert!(serde_json::from_value::<Stmt>(json!({"layers": [], "range": [0]})).is_err());
    assert!(
        serde_json::from_value::<Stmt>(json!({"layers": [], "range": [0, 1], "x": 1})).is_err()
    );
}
