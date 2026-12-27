// SPDX-License-Identifier: Apache-2.0

//! M1-01: `yaml::parse` (V1). Depends on M1-02 (`scalar`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::node::Node;
use konyok_mdf::yaml::parse;
use serde_json::json;

#[test]
fn block_and_flow_collections() {
    let n = parse(
        "a: 1\nb: [x, 'y', \"z\"]\nc: {d: true, e: ~}\n# comment\nf:\n  - 1.5\n  - -2\n",
        &LIM,
    )
    .unwrap();
    assert_eq!(
        n,
        node(json!({"a": 1, "b": ["x", "y", "z"], "c": {"d": true, "e": null}, "f": [1.5, -2]}))
    );
}

#[test]
fn keys_keep_document_order() {
    let n = parse("z: 1\na: 2\nm: 3\n", &LIM).unwrap();
    let Node::Map(kv) = n else { panic!() };
    let keys: Vec<&str> = kv.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["z", "a", "m"]);
}

#[test]
fn quoted_scalars_stay_strings() {
    let n = parse("a: '1'\nb: \"true\"\nc: 1\nd: true\ne: |\n  12\n", &LIM).unwrap();
    assert_eq!(n.get("a"), Some(&Node::str("1")));
    assert_eq!(n.get("b"), Some(&Node::str("true")));
    assert_eq!(n.get("c"), Some(&Node::Int(1)));
    assert_eq!(n.get("d"), Some(&Node::Bool(true)));
    assert_eq!(n.get("e"), Some(&Node::str("12\n")));
}

#[test]
fn the_toy_mdf_parses() {
    let n = parse(TOY_YAML, &LIM).unwrap();
    assert_eq!(n, node(toy_json()));
}

#[test]
fn anchors_aliases_tags_and_merge_keys_are_refused() {
    for t in [
        "a: &x 1\nb: *x\n",
        "a: &x [1]\n",
        "a: !!str 1\n",
        "a: !custom x\n",
        "base: {x: 1}\nm:\n  <<: {x: 2}\n",
    ] {
        fails_with(parse(t, &LIM), ErrorKind::Format, "mdf yaml");
    }
}

#[test]
fn duplicate_and_non_string_keys_are_refused() {
    for t in [
        "a: 1\na: 2\n",
        "1: x\n",
        "true: x\n",
        "~: x\n",
        "[a]: x\n",
        "? {a: 1}\n: x\n",
        "1.5: x\n",
    ] {
        fails_with(parse(t, &LIM), ErrorKind::Format, "mdf yaml");
    }
    assert_eq!(parse("'1': x\n", &LIM).unwrap(), node(json!({"1": "x"})));
}

#[test]
fn several_documents_or_none_are_refused() {
    for t in [
        "a: 1\n---\nb: 2\n",
        "",
        "# only a comment\n",
        "---\n...\n---\n",
    ] {
        fails_with(parse(t, &LIM), ErrorKind::Format, "mdf yaml");
    }
    assert_eq!(
        parse("---\na: 1\n...\n", &LIM).unwrap(),
        node(json!({"a": 1}))
    );
}

#[test]
fn size_and_depth_limits() {
    let big = format!("a: '{}'\n", "x".repeat(LIM.max_bytes));
    fails_with(parse(&big, &LIM), ErrorKind::Format, "mdf yaml");
    let ok = format!("{}1{}", "[".repeat(32), "]".repeat(32));
    assert!(parse(&ok, &LIM).is_ok());
    let deep = format!("{}1{}", "[".repeat(33), "]".repeat(33));
    fails_with(parse(&deep, &LIM), ErrorKind::Format, "mdf yaml");
    let hostile = "[".repeat(200_000);
    fails_with(parse(&hostile, &LIM), ErrorKind::Format, "mdf yaml");
    let small = Limits {
        max_depth: 2,
        ..LIM
    };
    fails_with(
        parse("a: {b: {c: 1}}\n", &small),
        ErrorKind::Format,
        "mdf yaml",
    );
}

#[test]
fn syntax_errors_carry_a_position() {
    let e = fails_with(
        parse("a: [1, 2\nb: 3\n", &LIM),
        ErrorKind::Format,
        "mdf yaml",
    );
    assert!(e.to_string().contains("line"), "{e}");
}

#[test]
fn hostile_bytes_never_panic() {
    for t in [
        "\u{0}",
        "a: \"\\u0000\"",
        "{{{{",
        "a:\n\t- 1",
        "- - - - -",
        "\u{feff}a: 1",
        ": : :",
        "'",
    ] {
        let _ = parse(t, &LIM);
    }
}

use konyok_mdf::Limits;
