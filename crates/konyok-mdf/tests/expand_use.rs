// SPDX-License-Identifier: Apache-2.0

//! M1-19: `expand::use_block`. Depends on M1-18 (`layers`), M1-47 (`op`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::resolved::{StateDecl, StateTy, Val};
use konyok_mdf::schema::RowsElem;
use serde_json::json;

fn mlp() -> serde_json::Value {
    json!({"mlp": {"in": ["h"], "out": ["y"], "body": [
        {"op": "linear", "id": "ffn_up", "in": "h", "out": "u", "w": {"w": "blk.{i}.ffn_up.weight"}},
        {"op": "act", "in": "u", "out": "a", "attrs": {"fn": "silu"}},
        {"op": "linear", "id": "ffn_down", "in": "a", "out": "y", "w": {"w": "blk.{i}.ffn_down.weight"}}
    ]}})
}
fn layer(stmts: serde_json::Value) -> serde_json::Value {
    let mut v = vec![json!({"op": "embed", "in": "tokens", "out": "x"})];
    v.push(json!({"layers": stmts}));
    serde_json::Value::Array(v)
}

#[test]
fn locals_are_renamed_and_outs_bound() {
    let v = g(
        layer(
            json!([{"use": "mlp", "in": ["x"], "out": ["m"]}, {"op": "add", "in": ["x", "m"], "out": "x"}]),
        ),
        mlp(),
    );
    let (n, _) = expand_graph(v, &[], &["b"], LIM).unwrap();
    assert_eq!(
        shape(&n),
        vec![
            ("embed".into(), strs(&["tokens"]), strs(&["x"])),
            ("ffn_up".into(), strs(&["x"]), strs(&["mlp/u"])),
            ("act".into(), strs(&["mlp/u"]), strs(&["mlp/a"])),
            ("ffn_down".into(), strs(&["mlp/a"]), strs(&["mlp/y"])),
            ("add".into(), strs(&["x", "mlp/y"]), strs(&["x"])),
        ]
    );
    assert_eq!(n[1].weights[0].site, "layers.0.ffn_up");
    assert_eq!(n[1].scope, "");
}

#[test]
fn scope_prefixes_sites_and_names_the_instance() {
    let v = g(
        layer(json!([{"use": "mlp", "in": ["x"], "out": ["m"], "scope": "shared"}])),
        mlp(),
    );
    let (n, _) = expand_graph(v, &[], &["b"], LIM).unwrap();
    assert_eq!(n[1].outs, strs(&["shared/u"]));
    assert_eq!(n[1].scope, "shared");
    assert_eq!(n[1].weights[0].site, "layers.0.shared.ffn_up");
}

#[test]
fn states_are_instantiated_per_layer() {
    let blocks = json!({"attn": {"in": ["h"], "out": ["y"], "state": {"kv": {"kind": "kv", "heads": "Hk", "dim": "D", "round": "q8_0"}}, "body": [
        {"op": "kv_append", "in": "h", "state": "kv"},
        {"op": "attend", "in": "h", "out": "y", "state": "kv"}
    ]}});
    let v = g(
        layer(json!([{"use": "attn", "in": ["x"], "out": ["x"]}])),
        blocks,
    );
    let (n, st) = expand_graph(v, &[("Hk", int(2)), ("D", int(8))], &["b", "b"], LIM).unwrap();
    let kv = StateTy::Kv {
        heads: 2,
        dim: 8,
        round: Some(konyok_mdf::schema::Round::Q8_0),
    };
    assert_eq!(
        st,
        vec![
            StateDecl {
                id: "0.attn.kv".into(),
                layer: Some(0),
                ty: kv.clone()
            },
            StateDecl {
                id: "1.attn.kv".into(),
                layer: Some(1),
                ty: kv
            }
        ]
    );
    assert_eq!(n[1].state.as_deref(), Some("0.attn.kv"));
    assert_eq!(n[4].state.as_deref(), Some("1.attn.kv"));
    assert_eq!(n[3].ins, strs(&["attn/y"]));
}

#[test]
fn the_same_stateful_block_twice_needs_scopes() {
    let blocks = json!({"r": {"in": ["h"], "out": ["y"], "state": {"rec": {"kind": "recurrent", "window": 4, "cells": 16}}, "body": [
        {"op": "short_conv", "in": "h", "out": "y", "state": "rec"}
    ]}});
    let twice = g(
        layer(
            json!([{"use": "r", "in": ["x"], "out": ["x"]}, {"use": "r", "in": ["x"], "out": ["x"]}]),
        ),
        blocks.clone(),
    );
    fails_with(
        expand_graph(twice, &[], &["b"], LIM),
        ErrorKind::Format,
        "0.r.rec",
    );
    let scoped = g(
        layer(
            json!([{"use": "r", "in": ["x"], "out": ["x"], "scope": "a"}, {"use": "r", "in": ["x"], "out": ["x"], "scope": "b"}]),
        ),
        blocks,
    );
    let (_, st) = expand_graph(scoped, &[], &["b"], LIM).unwrap();
    let ids: Vec<&str> = st.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["0.a.rec", "0.b.rec"]);
}

#[test]
fn a_block_sees_only_its_ins() {
    let blocks = json!({"b": {"in": ["h"], "out": ["y"], "body": [{"op": "add", "in": ["h", "x"], "out": "y"}]}});
    let v = g(
        layer(json!([{"use": "b", "in": ["x"], "out": ["m"]}])),
        blocks,
    );
    fails_with(expand_graph(v, &[], &["k"], LIM), ErrorKind::Format, "x");
}

#[test]
fn arity_unknown_block_and_unwritten_outs() {
    let a = g(
        layer(json!([{"use": "mlp", "in": ["x", "x"], "out": ["m"]}])),
        mlp(),
    );
    fails_with(expand_graph(a, &[], &["k"], LIM), ErrorKind::Format, "mlp");
    let b = g(
        layer(json!([{"use": "mlp", "in": ["x"], "out": []}])),
        mlp(),
    );
    fails_with(expand_graph(b, &[], &["k"], LIM), ErrorKind::Format, "mlp");
    let c = g(
        layer(json!([{"use": "nope", "in": ["x"], "out": ["m"]}])),
        mlp(),
    );
    fails_with(expand_graph(c, &[], &["k"], LIM), ErrorKind::Format, "nope");
    let blocks = json!({"b": {"in": ["h"], "out": ["y"], "body": []}});
    let d = g(
        layer(json!([{"use": "b", "in": ["x"], "out": ["m"]}])),
        blocks,
    );
    fails_with(expand_graph(d, &[], &["k"], LIM), ErrorKind::Format, "y");
}

#[test]
fn nested_uses_and_the_depth_limit() {
    let blocks = json!({
        "outer": {"in": ["h"], "out": ["y"], "body": [{"use": "inner", "in": ["h"], "out": ["y"], "scope": "in"}]},
        "inner": {"in": ["h"], "out": ["y"], "body": [{"op": "id", "in": "h", "out": "y", "w": {"w": "{s}.w"}}]}
    });
    let v = g(
        layer(json!([{"use": "outer", "in": ["x"], "out": ["x"], "scope": "out"}])),
        blocks,
    );
    let (n, _) = expand_graph(v, &[], &["k"], LIM).unwrap();
    assert_eq!(n[1].outs, strs(&["out/in/y"]));
    assert_eq!(n[1].weights[0].name, "out.in.w");
    assert_eq!(n[1].weights[0].site, "layers.0.out.in.id");
    let rec = json!({"a": {"in": ["h"], "out": ["y"], "body": [{"use": "a", "in": ["h"], "out": ["y"]}]}});
    let r = g(layer(json!([{"use": "a", "in": ["x"], "out": ["x"]}])), rec);
    fails_with(expand_graph(r, &[], &["k"], LIM), ErrorKind::Format, "");
}

#[test]
fn state_expressions_must_be_non_negative_ints() {
    let blocks = json!({"r": {"in": ["h"], "out": ["y"], "state": {"rows": {"kind": "rows", "width": "W"}}, "body": [{"op": "id", "in": "h", "out": "y"}]}});
    let v = g(
        layer(json!([{"use": "r", "in": ["x"], "out": ["x"]}])),
        blocks,
    );
    fails_with(
        expand_graph(v.clone(), &[("W", int(-1))], &["k"], LIM),
        ErrorKind::Format,
        "",
    );
    fails_with(
        expand_graph(v.clone(), &[("W", Val::Float(1.5))], &["k"], LIM),
        ErrorKind::Format,
        "",
    );
    let (_, st) = expand_graph(v, &[("W", int(64))], &["k"], LIM).unwrap();
    assert_eq!(
        st[0].ty,
        StateTy::Rows {
            width: 64,
            elem: RowsElem::F32
        }
    );
}

/// N08 re-spec: `state: <id>@<Expr>` reads the state of the same block instance at an earlier
/// layer (deepseek41: an index source reads its KV source's rows); a later layer or a name
/// outside `layers` is refused.
#[test]
fn a_state_of_another_layer() {
    let blk = |at: &str| {
        json!({"attn": {"in": ["h"], "out": ["y"], "state": {"kv": {"kind": "kv", "heads": 1, "dim": 8}}, "body": [
            {"op": "attend", "in": "h", "out": "y", "state": at}
        ]}})
    };
    let v = g(
        layer(json!([{"use": "attn", "in": ["x"], "out": ["x"]}])),
        blk("kv@min(i, 1)"),
    );
    let (n, st) = expand_graph(v, &[], &["b", "b", "b"], LIM).unwrap();
    assert_eq!(st.len(), 3);
    let at: Vec<_> = n[1..].iter().map(|x| x.state.as_deref()).collect();
    assert_eq!(
        at,
        [Some("0.attn.kv"), Some("1.attn.kv"), Some("1.attn.kv")]
    );
    for bad in ["kv@i + 1", "kv@-1", "nope@0"] {
        let v = g(
            layer(json!([{"use": "attn", "in": ["x"], "out": ["x"]}])),
            blk(bad),
        );
        fails_with(
            expand_graph(v, &[], &["b", "b"], LIM),
            ErrorKind::Format,
            "",
        );
    }
}
