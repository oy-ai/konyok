// SPDX-License-Identifier: Apache-2.0

//! M1-20: `expand::control` (`repeat`, `if`). Depends on M1-18, M1-47 and expressions.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::expand::control;
use konyok_mdf::resolved::{AttrVal, Cx, HParams, TensorIndex};
use konyok_mdf::schema::Stmt;
use serde_json::json;

fn top(stmts: serde_json::Value) -> serde_json::Value {
    let mut v = vec![json!({"op": "embed", "in": "tokens", "out": "x"})];
    v.extend(stmts.as_array().unwrap().iter().cloned());
    g(serde_json::Value::Array(v), json!({}))
}

#[test]
fn if_by_layer() {
    let v = top(json!([{"layers": [
        {"if": "i == 0", "then": [{"op": "id", "id": "first", "in": "x", "out": "x"}], "else": [{"op": "id", "id": "rest", "in": "x", "out": "x"}]}
    ]}]));
    let (n, _) = expand_graph(v, &[], &["k", "k", "k"], LIM).unwrap();
    let ids: Vec<&str> = n.iter().map(|x| x.id.as_str()).collect();
    assert_eq!(ids, ["embed", "first", "rest", "rest"]);
}

#[test]
fn if_without_else_and_has() {
    let v = top(json!([{"layers": [
        {"if": "has('blk.{i}.ffn_up.weight') && i > 0", "then": [{"op": "id", "id": "yes", "in": "x", "out": "x"}]}
    ]}]));
    let (n, _) = expand_graph(v, &[], &["k", "k", "k"], LIM).unwrap();
    let ids: Vec<&str> = n.iter().map(|x| x.id.as_str()).collect();
    assert_eq!(ids, ["embed", "yes"]);
}

#[test]
fn repeat_binds_its_variable() {
    let v = top(json!([{"repeat": {"n": "N", "as": "k", "do": [
        {"op": "linear", "id": "loop", "in": "x", "out": "x", "w": {"w": "loop.{k}.w"}, "attrs": {"out": "k*2"}}
    ]}}]));
    let (n, _) = expand_graph(v, &[("N", int(3))], &[], LIM).unwrap();
    assert_eq!(n.len(), 4);
    let names: Vec<&str> = n[1..].iter().map(|x| x.weights[0].name.as_str()).collect();
    assert_eq!(names, ["loop.0.w", "loop.1.w", "loop.2.w"]);
    assert_eq!(n[3].attrs[0].1, AttrVal::Val(int(4)));
}

#[test]
fn nested_repeat_inner_shadows() {
    let v = top(
        json!([{"repeat": {"n": 2, "as": "k", "do": [{"repeat": {"n": 2, "as": "k", "do": [
            {"op": "id", "in": "x", "out": "x", "w": {"w": "r.{k}"}}
        ]}}]}}]),
    );
    let (n, _) = expand_graph(v, &[], &[], LIM).unwrap();
    let names: Vec<&str> = n[1..].iter().map(|x| x.weights[0].name.as_str()).collect();
    assert_eq!(names, ["r.0", "r.1", "r.0", "r.1"]);
}

#[test]
fn bad_counts_and_conditions() {
    for st in [
        json!({"repeat": {"n": -1, "as": "k", "do": []}}),
        json!({"repeat": {"n": "1.5", "as": "k", "do": []}}),
        json!({"repeat": {"n": 65537, "as": "k", "do": []}}),
        json!({"repeat": {"n": 1, "as": "i", "do": []}}),
        json!({"repeat": {"n": 1, "as": "9x", "do": []}}),
        json!({"if": "1", "then": []}),
        json!({"if": "nope", "then": []}),
    ] {
        fails_with(
            expand_graph(top(json!([st])), &[], &[], LIM),
            ErrorKind::Format,
            "",
        );
    }
}

#[test]
fn the_node_budget_bounds_repeat() {
    let lim = konyok_mdf::Limits {
        max_nodes: 10,
        ..LIM
    };
    let v = top(
        json!([{"repeat": {"n": 100, "as": "k", "do": [{"op": "id", "in": "x", "out": "x"}]}}]),
    );
    fails_with(expand_graph(v, &[], &[], lim), ErrorKind::Format, "");
}

#[test]
fn zero_repeats() {
    let v =
        top(json!([{"repeat": {"n": 0, "as": "k", "do": [{"op": "id", "in": "x", "out": "x"}]}}]));
    let (n, _) = expand_graph(v, &[], &[], LIM).unwrap();
    assert_eq!(n.len(), 1);
}

#[test]
fn other_statements_are_internal_errors() {
    let m = mdf(top(json!([])));
    let hp = HParams::default();
    let ti = TensorIndex::default();
    let mut cx = Cx::new(&m, &hp, &ti, LIM, "toy", vec![]);
    let s: Stmt = serde_json::from_value(json!({"op": "id", "in": "tokens", "out": "y"})).unwrap();
    fails_with(control(&s, &mut cx), ErrorKind::Internal, "");
}
