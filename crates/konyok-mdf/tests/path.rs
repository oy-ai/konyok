// SPDX-License-Identifier: Apache-2.0

//! M1-13: `path::parse`, `path::get_mut`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::node::Node;
use konyok_mdf::path::{get_mut, parse};
use konyok_mdf::schema::{Path, Seg};
use serde_json::json;

fn key(k: &str) -> Seg {
    Seg::Key(k.into())
}

#[test]
fn parse_keys_and_elements() {
    assert_eq!(
        parse("hparams.n_loops.value").unwrap(),
        Path(vec![key("hparams"), key("n_loops"), key("value")])
    );
    assert_eq!(
        parse("graph[output].attrs.out").unwrap(),
        Path(vec![
            Seg::Elem {
                key: "graph".into(),
                id: "output".into()
            },
            key("attrs"),
            key("out")
        ])
    );
    assert_eq!(parse("a").unwrap(), Path(vec![key("a")]));
}

#[test]
fn parse_errors() {
    for s in [
        "", ".", "a.", ".a", "a..b", "a[", "a[]", "a[b", "a[b]c", "a]", "1a", "a-b", "a[b c]",
        "a b",
    ] {
        fails_with(parse(s), ErrorKind::Format, "");
    }
    let long = vec!["a"; 33].join(".");
    fails_with(parse(&long), ErrorKind::Format, "");
    assert!(parse(&vec!["a"; 32].join(".")).is_ok());
}

fn doc() -> Node {
    node(json!({
        "hparams": {"n_loops": {"value": 1}},
        "blocks": {"attn": {"state": {"kv": {"kind": "kv", "heads": "Hk", "dim": "D"}}}},
        "graph": [
            {"op": "embed", "id": "tok_embd"},
            {"op": "select_rows"},
            {"op": "linear", "id": "output", "attrs": {"out": "V"}}
        ]
    }))
}

#[test]
fn get_mut_by_keys() {
    let mut d = doc();
    *get_mut(&mut d, &parse("hparams.n_loops.value").unwrap()).unwrap() = Node::Int(2);
    assert_eq!(
        d.get("hparams")
            .unwrap()
            .get("n_loops")
            .unwrap()
            .get("value"),
        Some(&Node::Int(2))
    );
    let kv = get_mut(&mut d, &parse("blocks.attn.state.kv").unwrap()).unwrap();
    assert_eq!(kv.get("heads"), Some(&Node::str("Hk")));
}

#[test]
fn get_mut_by_element_id_or_op() {
    let mut d = doc();
    let o = get_mut(&mut d, &parse("graph[output].attrs.out").unwrap()).unwrap();
    assert_eq!(*o, Node::str("V"));
    let s = get_mut(&mut d, &parse("graph[select_rows]").unwrap()).unwrap();
    assert_eq!(s.get("op"), Some(&Node::str("select_rows")));
    fails_with(
        get_mut(&mut d, &parse("graph[embed]").unwrap()),
        ErrorKind::Format,
        "graph[embed]",
    );
}

#[test]
fn misses_name_the_failing_prefix() {
    let mut d = doc();
    let e = fails_with(
        get_mut(&mut d, &parse("hparams.nope.value").unwrap()),
        ErrorKind::Format,
        "hparams.nope",
    );
    assert!(!e.to_string().contains("value"), "{e}");
    fails_with(
        get_mut(&mut d, &parse("graph[nope]").unwrap()),
        ErrorKind::Format,
        "graph[nope]",
    );
}

#[test]
fn type_mismatches() {
    let mut d = doc();
    fails_with(
        get_mut(&mut d, &parse("graph.x").unwrap()),
        ErrorKind::Format,
        "",
    );
    fails_with(
        get_mut(&mut d, &parse("hparams[x]").unwrap()),
        ErrorKind::Format,
        "",
    );
    fails_with(
        get_mut(&mut d, &parse("hparams.n_loops.value.deeper").unwrap()),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn first_match_wins() {
    let mut d = node(json!({"g": [{"op": "id", "n": 1}, {"op": "id", "n": 2}]}));
    let x = get_mut(&mut d, &parse("g[id]").unwrap()).unwrap();
    assert_eq!(x.get("n"), Some(&Node::Int(1)));
}

#[test]
fn whole_document_path_segments() {
    let mut d = doc();
    assert!(
        matches!(get_mut(&mut d, &parse("graph").unwrap()).unwrap(), Node::Seq(v) if v.len() == 3)
    );
}
