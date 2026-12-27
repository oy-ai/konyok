// SPDX-License-Identifier: Apache-2.0

//! M1-18: `expand::layers`, `expand::switch`. Depends on M1-47 (`op`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::resolved::Segment;
use serde_json::json;

fn body() -> serde_json::Value {
    json!([
        {"op": "embed", "id": "e", "in": "tokens", "out": "x"},
        {"layers": [
            {"op": "rms_norm", "id": "n", "in": "x", "out": "h", "w": {"g": "blk.{i}.norm"}},
            {"op": "add", "in": ["x", "h"], "out": "x"}
        ]},
        {"op": "linear", "id": "out", "in": "x", "out": "logits"}
    ])
}

#[test]
fn once_per_layer_with_segments() {
    let (n, _) = expand_graph(g(body(), json!({})), &[], &["b", "b", "b"], LIM).unwrap();
    assert_eq!(n.len(), 1 + 3 * 2 + 1);
    assert_eq!(n[0].segment, Segment::Pre);
    assert_eq!(n[7].segment, Segment::Post);
    let layers: Vec<Option<u32>> = n.iter().map(|x| x.layer).collect();
    assert_eq!(
        layers,
        [
            None,
            Some(0),
            Some(0),
            Some(1),
            Some(1),
            Some(2),
            Some(2),
            None
        ]
    );
    assert!(
        n[1..7]
            .iter()
            .all(|x| x.segment == Segment::Layers && x.kind.as_deref() == Some("b"))
    );
    assert_eq!(n[3].weights[0].name, "blk.1.norm");
    assert_eq!(n[3].weights[0].site, "layers.1.n");
}

#[test]
fn the_residual_threads_through_layers() {
    let (n, _) = expand_graph(g(body(), json!({})), &[], &["b", "b"], LIM).unwrap();
    assert_eq!(
        shape(&n)[2],
        ("add".to_string(), strs(&["x", "h"]), strs(&["x"]))
    );
    assert_eq!(shape(&n)[5].1, strs(&["x"]));
}

#[test]
fn switch_by_kind() {
    let v = g(
        json!([
            {"op": "embed", "in": "tokens", "out": "x"},
            {"layers": [{"switch": {
                "attn": [{"op": "attend", "id": "att", "in": "x", "out": "x"}],
                "gdn": [{"op": "gdn", "id": "rec", "in": "x", "out": "x"}, {"op": "id", "in": "x", "out": "x"}]
            }}]}
        ]),
        json!({}),
    );
    let (n, _) = expand_graph(v, &[], &["gdn", "attn", "gdn"], LIM).unwrap();
    let ids: Vec<&str> = n.iter().map(|x| x.id.as_str()).collect();
    assert_eq!(ids, ["embed", "rec", "id", "att", "rec", "id"]);
    assert_eq!(n[3].kind.as_deref(), Some("attn"));
}

#[test]
fn a_kind_without_a_branch() {
    let v = g(json!([{"layers": [{"switch": {"attn": []}}]}]), json!({}));
    fails_with(
        expand_graph(v, &[], &["attn", "mlp"], LIM),
        ErrorKind::Format,
        "mlp",
    );
}

#[test]
fn switch_outside_layers() {
    let v = g(json!([{"switch": {"attn": []}}]), json!({}));
    fails_with(expand_graph(v, &[], &["attn"], LIM), ErrorKind::Format, "");
}

#[test]
fn layers_is_once_and_top_level() {
    let twice = g(json!([{"layers": []}, {"layers": []}]), json!({}));
    fails_with(
        expand_graph(twice, &[], &["a"], LIM),
        ErrorKind::Format,
        "layers",
    );
    let nested = g(json!([{"layers": [{"layers": []}]}]), json!({}));
    fails_with(
        expand_graph(nested, &[], &["a"], LIM),
        ErrorKind::Format,
        "layers",
    );
}

#[test]
fn too_many_layers() {
    let kinds = vec!["b"; LIM.max_layers + 1];
    fails_with(
        expand_graph(g(json!([{"layers": []}]), json!({})), &[], &kinds, LIM),
        ErrorKind::Format,
        "",
    );
    let small = konyok_mdf::Limits {
        max_layers: 2,
        ..LIM
    };
    fails_with(
        expand_graph(
            g(json!([{"layers": []}]), json!({})),
            &[],
            &["a", "a", "a"],
            small,
        ),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn no_layers_at_all() {
    let (n, _) = expand_graph(g(body(), json!({})), &[], &[], LIM).unwrap();
    assert_eq!(n.len(), 2);
    assert_eq!(n[1].segment, Segment::Post);
}
