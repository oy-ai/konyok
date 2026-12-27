// SPDX-License-Identifier: Apache-2.0

//! M1-29 (`select_*`) and M1-30 (`overrides_*`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::layering::{overrides, select};
use konyok_mdf::node::Node;
use konyok_mdf::resolved::{BuiltinMdf, Embedded, EmbeddedPolicy, Origin};
use konyok_mdf::schema::Patch;

const B: BuiltinMdf = BuiltinMdf {
    id: "toy",
    rev: 2,
    yaml: "builtin",
};
fn emb(rev: u32) -> Embedded {
    Embedded {
        yaml: "embedded".into(),
        version: 1,
        opset: 1,
        rev,
        sha256: String::new(),
    }
}

#[test]
fn select_sidecar_wins() {
    let c = select(
        Some(&B),
        Some(&emb(9)),
        Some("sidecar"),
        EmbeddedPolicy::PreferRev,
    )
    .unwrap();
    assert_eq!(
        (c.yaml.as_str(), c.origin, c.trusted),
        ("sidecar", Origin::Sidecar, true)
    );
}

#[test]
fn select_embedded_with_a_higher_rev() {
    let c = select(Some(&B), Some(&emb(3)), None, EmbeddedPolicy::PreferRev).unwrap();
    assert_eq!(
        (c.yaml.as_str(), c.origin, c.trusted),
        ("embedded", Origin::Embedded, false)
    );
}

#[test]
fn select_builtin_on_equal_or_lower_rev() {
    for r in [1, 2] {
        let c = select(Some(&B), Some(&emb(r)), None, EmbeddedPolicy::PreferRev).unwrap();
        assert_eq!(
            (c.yaml.as_str(), c.origin, c.trusted),
            ("builtin", Origin::Builtin, true)
        );
    }
}

#[test]
fn select_embedded_without_builtin() {
    let c = select(None, Some(&emb(0)), None, EmbeddedPolicy::PreferRev).unwrap();
    assert_eq!(c.origin, Origin::Embedded);
}

#[test]
fn select_deny_policy() {
    let c = select(Some(&B), Some(&emb(9)), None, EmbeddedPolicy::Deny).unwrap();
    assert_eq!(c.origin, Origin::Builtin);
    fails_with(
        select(None, Some(&emb(9)), None, EmbeddedPolicy::Deny),
        ErrorKind::NotFound,
        "polic",
    );
}

#[test]
fn select_nothing() {
    fails_with(
        select(None, None, None, EmbeddedPolicy::PreferRev),
        ErrorKind::NotFound,
        "",
    );
}

fn sets(p: &[Patch]) -> Vec<(String, Node)> {
    p.iter()
        .map(|x| match x {
            Patch::Set { path, to } => (path.clone(), to.clone()),
            o => panic!("{o:?}"),
        })
        .collect()
}

#[test]
fn overrides_in_layer_order() {
    let cfg: toml::Value = toml::from_str("set = { \"hparams.n_loops.value\" = 2 }").unwrap();
    let cli = vec!["spec.n_max=3".to_string()];
    let p = overrides(
        Some(&cfg),
        Some("blocks.attn.state.kv.round=q8_0;;spec.adaptive=true"),
        &cli,
        &LIM,
    )
    .unwrap();
    assert_eq!(
        sets(&p),
        vec![
            ("hparams.n_loops.value".into(), Node::Int(2)),
            ("blocks.attn.state.kv.round".into(), Node::str("q8_0")),
            ("spec.adaptive".into(), Node::Bool(true)),
            ("spec.n_max".into(), Node::Int(3)),
        ]
    );
}

#[test]
fn overrides_toml_values() {
    let cfg: toml::Value = toml::from_str(
        "[set]\n\"a.b\" = 1.5\n\"a.c\" = [1, 2]\n\"a.d\" = { x = \"y\" }\n\"a.e\" = false",
    )
    .unwrap();
    let p = overrides(Some(&cfg), None, &[], &LIM).unwrap();
    let got: std::collections::BTreeMap<String, Node> = sets(&p).into_iter().collect();
    assert_eq!(got["a.b"], Node::Float(1.5));
    assert_eq!(got["a.c"], Node::Seq(vec![Node::Int(1), Node::Int(2)]));
    assert_eq!(got["a.d"], Node::map([("x", Node::str("y"))]));
    assert_eq!(got["a.e"], Node::Bool(false));
}

#[test]
fn overrides_none() {
    assert!(overrides(None, None, &[], &LIM).unwrap().is_empty());
    assert!(overrides(None, Some(" ; "), &[], &LIM).unwrap().is_empty());
}

#[test]
fn overrides_bad_input_names_the_layer() {
    let bad_cfg: toml::Value = toml::from_str("sett = { a = 1 }").unwrap();
    fails_with(
        overrides(Some(&bad_cfg), None, &[], &LIM),
        ErrorKind::InvalidInput,
        "config",
    );
    let date: toml::Value = toml::from_str("set = { a = 1979-05-27 }").unwrap();
    fails_with(
        overrides(Some(&date), None, &[], &LIM),
        ErrorKind::InvalidInput,
        "config",
    );
    let bad_path: toml::Value = toml::from_str("set = { \"a..b\" = 1 }").unwrap();
    fails_with(
        overrides(Some(&bad_path), None, &[], &LIM),
        ErrorKind::InvalidInput,
        "config",
    );
    fails_with(
        overrides(None, Some("noequals"), &[], &LIM),
        ErrorKind::InvalidInput,
        "env",
    );
    fails_with(
        overrides(None, None, &["x=[1".to_string()], &LIM),
        ErrorKind::InvalidInput,
        "cli",
    );
}
