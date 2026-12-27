// SPDX-License-Identifier: Apache-2.0

//! M1-14: `patch::apply`. Depends on M1-13 (paths).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::node::Node;
use konyok_mdf::patch::apply;
use konyok_mdf::schema::{Patch, Rename};
use serde_json::json;

fn doc() -> Node {
    node(json!({
        "hparams": {"n_loops": {"value": 1}},
        "blocks": {"attn": {"state": {"kv": {"kind": "kv", "heads": "Hk", "dim": "D"}}}},
        "graph": [
            {"op": "embed", "id": "tok_embd", "w": {"table": "token_embd.weight"}},
            {"op": "select_rows"},
            {"op": "linear", "id": "output", "w": {"w": {"name": "output.weight", "fallback": "token_embd.weight"}}}
        ]
    }))
}
fn set(p: &str, to: serde_json::Value) -> Patch {
    Patch::Set {
        path: p.into(),
        to: node(to),
    }
}

#[test]
fn set_replaces_in_place() {
    let mut d = doc();
    apply(&mut d, &set("hparams.n_loops.value", json!(2))).unwrap();
    assert_eq!(d, {
        let mut x = doc();
        if let Some(Node::Map(kv)) = x.get_mut("hparams").and_then(|h| h.get_mut("n_loops")) {
            kv[0].1 = Node::Int(2);
        }
        x
    });
}

#[test]
fn set_appends_a_missing_last_key() {
    let mut d = doc();
    apply(&mut d, &set("blocks.attn.state.kv.round", json!("q8_0"))).unwrap();
    let kv = d
        .get("blocks")
        .unwrap()
        .get("attn")
        .unwrap()
        .get("state")
        .unwrap()
        .get("kv")
        .unwrap();
    let Node::Map(m) = kv else { panic!() };
    assert_eq!(m.last().unwrap(), &("round".to_string(), Node::str("q8_0")));
    fails_with(
        apply(&mut d, &set("blocks.nope.state", json!(1))),
        ErrorKind::Format,
        "nope",
    );
}

#[test]
fn set_replaces_an_element() {
    let mut d = doc();
    apply(
        &mut d,
        &set("graph[select_rows]", json!({"op": "id", "id": "keep"})),
    )
    .unwrap();
    assert_eq!(
        d.get("graph").unwrap().as_seq().unwrap()[1],
        node(json!({"op": "id", "id": "keep"}))
    );
}

#[test]
fn remove() {
    let mut d = doc();
    apply(
        &mut d,
        &Patch::Remove {
            path: "graph[select_rows]".into(),
        },
    )
    .unwrap();
    assert_eq!(d.get("graph").unwrap().as_seq().unwrap().len(), 2);
    apply(
        &mut d,
        &Patch::Remove {
            path: "hparams.n_loops".into(),
        },
    )
    .unwrap();
    assert_eq!(d.get("hparams"), Some(&Node::Map(vec![])));
    fails_with(
        apply(
            &mut d,
            &Patch::Remove {
                path: "hparams.n_loops".into(),
            },
        ),
        ErrorKind::Format,
        "n_loops",
    );
}

#[test]
fn insert_after() {
    let mut d = doc();
    let v = node(json!({"op": "softcap", "attrs": {"cap": 30}}));
    apply(
        &mut d,
        &Patch::InsertAfter {
            path: "graph[output]".into(),
            value: v.clone(),
        },
    )
    .unwrap();
    apply(
        &mut d,
        &Patch::InsertAfter {
            path: "graph[tok_embd]".into(),
            value: node(json!({"op": "id"})),
        },
    )
    .unwrap();
    let g = d.get("graph").unwrap().as_seq().unwrap();
    assert_eq!(g.len(), 5);
    assert_eq!(g[1], node(json!({"op": "id"})));
    assert_eq!(g[4], v);
    fails_with(
        apply(
            &mut d,
            &Patch::InsertAfter {
                path: "hparams.n_loops".into(),
                value: Node::Null,
            },
        ),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn rename_tensor_rewrites_slots_and_fallbacks() {
    let mut d = doc();
    let r = Patch::RenameTensor {
        rename_tensor: Rename {
            from: "token_embd.weight".into(),
            to: "tok.weight".into(),
        },
    };
    apply(&mut d, &r).unwrap();
    let g = d.get("graph").unwrap().as_seq().unwrap();
    assert_eq!(
        g[0].get("w").unwrap().get("table"),
        Some(&Node::str("tok.weight"))
    );
    assert_eq!(
        g[2].get("w").unwrap().get("w").unwrap().get("fallback"),
        Some(&Node::str("tok.weight"))
    );
    assert_eq!(
        g[2].get("w").unwrap().get("w").unwrap().get("name"),
        Some(&Node::str("output.weight"))
    );
}

#[test]
fn rename_tensor_without_a_match_is_an_error() {
    let mut d = doc();
    let r = Patch::RenameTensor {
        rename_tensor: Rename {
            from: "blk.{i}.nope".into(),
            to: "x".into(),
        },
    };
    fails_with(apply(&mut d, &r), ErrorKind::Format, "blk.{i}.nope");
}

#[test]
fn bad_paths() {
    let mut d = doc();
    for p in ["", "a..b", "graph[", "graph[output]x"] {
        fails_with(apply(&mut d, &set(p, json!(1))), ErrorKind::Format, "");
    }
    fails_with(
        apply(&mut d, &set("graph.x", json!(1))),
        ErrorKind::Format,
        "",
    );
    fails_with(
        apply(&mut d, &set("hparams.n_loops.value.x", json!(1))),
        ErrorKind::Format,
        "",
    );
}
