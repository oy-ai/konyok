// SPDX-License-Identifier: Apache-2.0

//! M1-17: `quirk::apply_all`. Depends on M1-03 (`decode`), M1-13/14 (patches), M1-16 (predicates).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, GgmlType};
use konyok_mdf::node::Node;
use konyok_mdf::quirk::apply_all;
use konyok_mdf::resolved::TensorIndex;
use serde_json::json;

fn ti() -> TensorIndex {
    tindex(&[("blk.0.attn_qkv_gate.weight", &[64, 32], GgmlType::Q8_0)])
}
fn hd() -> konyok_loader::Metadata {
    meta(&[
        ("general.architecture", s("qwen4")),
        ("qwen4.expert_count", u(256)),
    ])
}
fn with_quirks(q: serde_json::Value) -> Node {
    let mut v = toy_json();
    v["quirks"] = q;
    node(v)
}
fn n_embd_default(d: &Node) -> Option<&Node> {
    d.get("hparams")?.get("n_embd")?.get("default")
}

#[test]
fn no_quirks() {
    let mut d = node(toy_json());
    assert_eq!(
        apply_all(&mut d, &hd(), &ti()).unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(d, node(toy_json()));
}

#[test]
fn matching_quirks_apply_in_order() {
    let mut d = with_quirks(json!([
        {"id": "a", "when": {"meta_eq": {"{a}.expert_count": 256}}, "do": [{"set": "hparams.n_embd.default", "to": 8}]},
        {"id": "b", "when": {"has_tensor": "nope"}, "do": [{"set": "hparams.n_embd.default", "to": 9}]},
        {"id": "c", "when": {"has_tensor": "blk.0.attn_qkv_gate.weight"}, "do": [{"set": "hparams.n_embd.default", "to": 10}]}
    ]));
    assert_eq!(apply_all(&mut d, &hd(), &ti()).unwrap(), ["a", "c"]);
    assert_eq!(n_embd_default(&d), Some(&Node::Int(10)));
}

#[test]
fn several_patches_per_quirk() {
    let mut d = with_quirks(json!([
        {"id": "q", "when": {"all": []}, "do": [
            {"set": "hparams.n_embd.default", "to": 8},
            {"rename_tensor": {"from": "blk.{i}.ffn_up.weight", "to": "blk.{i}.ffn_up_proj.weight"}}
        ]}
    ]));
    apply_all(&mut d, &hd(), &ti()).unwrap();
    let txt = serde_json::to_string(&d).unwrap();
    assert!(txt.contains("blk.{i}.ffn_up_proj.weight"), "{txt}");
}

#[test]
fn duplicate_ids() {
    let mut d = with_quirks(json!([
        {"id": "a", "when": {"all": []}, "do": []},
        {"id": "a", "when": {"all": []}, "do": []}
    ]));
    fails_with(apply_all(&mut d, &hd(), &ti()), ErrorKind::Format, "a");
}

#[test]
fn quirks_cannot_touch_quirks_or_sources() {
    for path in ["quirks", "quirks[a]", "sources.main.path", "sources"] {
        let mut d = with_quirks(json!([
            {"id": "ok", "when": {"all": []}, "do": [{"set": "hparams.n_embd.default", "to": 8}]},
            {"id": "evil", "when": {"has_tensor": "nope"}, "do": [{"set": path, "to": "/etc/passwd"}]}
        ]));
        let before = d.clone();
        fails_with(apply_all(&mut d, &hd(), &ti()), ErrorKind::Format, "evil");
        assert_eq!(d, before, "checked before any quirk is applied");
    }
}

#[test]
fn malformed_quirks() {
    for q in [
        json!({"id": "x"}),
        json!([{"id": "x", "when": {"maybe": 1}, "do": []}]),
        json!([{"id": "x", "do": []}]),
    ] {
        let mut d = with_quirks(q);
        fails_with(apply_all(&mut d, &hd(), &ti()), ErrorKind::Format, "");
    }
}

#[test]
fn a_failing_patch_names_the_quirk() {
    let mut d = with_quirks(json!([
        {"id": "broken", "when": {"all": []}, "do": [{"remove": "hparams.nope"}]}
    ]));
    fails_with(apply_all(&mut d, &hd(), &ti()), ErrorKind::Format, "broken");
}

#[test]
fn predicate_errors_name_the_quirk() {
    let mut d = with_quirks(json!([
        {"id": "bad_pred", "when": {"has_tensor": "{zz}"}, "do": []}
    ]));
    fails_with(
        apply_all(&mut d, &hd(), &ti()),
        ErrorKind::Format,
        "bad_pred",
    );
}
