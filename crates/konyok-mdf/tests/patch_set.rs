// SPDX-License-Identifier: Apache-2.0

//! M1-15: `patch::parse_set`. Depends on M1-01/02 (yaml) and M1-13 (paths).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::node::Node;
use konyok_mdf::patch::parse_set;
use konyok_mdf::schema::Patch;
use serde_json::json;

fn ok(s: &str) -> (String, Node) {
    match parse_set(s, &LIM).unwrap() {
        Patch::Set { path, to } => (path, to),
        p => panic!("{p:?}"),
    }
}

#[test]
fn scalars() {
    assert_eq!(
        ok("hparams.n_loops.value=2"),
        ("hparams.n_loops.value".into(), Node::Int(2))
    );
    assert_eq!(
        ok("blocks.attn.state.kv.round=q8_0"),
        ("blocks.attn.state.kv.round".into(), Node::str("q8_0"))
    );
    assert_eq!(
        ok("spec.adaptive=true"),
        ("spec.adaptive".into(), Node::Bool(true))
    );
    assert_eq!(
        ok("spec.p_min=0.25"),
        ("spec.p_min".into(), Node::Float(0.25))
    );
    assert_eq!(ok("a='2'"), ("a".into(), Node::str("2")));
}

#[test]
fn flow_collections() {
    assert_eq!(
        ok("hparams.sec.value=[1, 2]"),
        ("hparams.sec.value".into(), node(json!([1, 2])))
    );
    assert_eq!(
        ok("spec={mode: off, n_max: 2}"),
        ("spec".into(), node(json!({"mode": "off", "n_max": 2})))
    );
}

#[test]
fn the_first_equals_sign_splits() {
    assert_eq!(ok("a=b=c"), ("a".into(), Node::str("b=c")));
}

#[test]
fn whitespace_around_the_path() {
    assert_eq!(
        ok("  hparams.x.value =3"),
        ("hparams.x.value".into(), Node::Int(3))
    );
}

#[test]
fn element_paths() {
    assert_eq!(
        ok("graph[output].attrs.out=V"),
        ("graph[output].attrs.out".into(), Node::str("V"))
    );
}

#[test]
fn missing_parts() {
    for s in ["noequals", "=2", "a=", "a=   ", ""] {
        fails_with(parse_set(s, &LIM), ErrorKind::InvalidInput, "");
    }
}

#[test]
fn bad_paths_and_values() {
    fails_with(parse_set("a..b=1", &LIM), ErrorKind::Format, "");
    fails_with(parse_set("a=[1, 2", &LIM), ErrorKind::Format, "");
    fails_with(parse_set("a=&x 1", &LIM), ErrorKind::Format, "");
}

#[test]
fn the_yaml_limits_apply() {
    let deep = format!("a={}1{}", "[".repeat(40), "]".repeat(40));
    fails_with(parse_set(&deep, &LIM), ErrorKind::Format, "");
}
