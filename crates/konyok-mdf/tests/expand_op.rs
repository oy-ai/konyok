// SPDX-License-Identifier: Apache-2.0

//! M1-47: `expand::op`. Depends on M1-04..08 (expressions, templates).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::expand::op;
use konyok_mdf::resolved::{AttrVal, Cx, Frame, HParams, Segment, TensorIndex, Val, WeightRef};
use konyok_mdf::schema::{Adapter, Mdf, Op};
use serde_json::json;

fn o(v: serde_json::Value) -> Op {
    serde_json::from_value(v).unwrap()
}
fn hp() -> HParams {
    HParams(
        [
            ("H", int(4)),
            ("D", int(8)),
            ("eps", Val::Float(1e-6)),
            ("sec", list(&[11, 11, 10, 0])),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect(),
    )
}
fn doc() -> Mdf {
    mdf(g(
        json!([{"op": "id", "in": "tokens", "out": "x"}]),
        json!({}),
    ))
}
fn cx<'a>(m: &'a Mdf, hp: &'a HParams, ti: &'a TensorIndex) -> Cx<'a> {
    let mut c = Cx::new(m, hp, ti, LIM, "toy", strs(&["a", "b", "c", "d"]));
    c.write("x");
    c
}
fn wr(slot: &str, name: &str, site: &str) -> WeightRef {
    WeightRef {
        slot: slot.into(),
        name: name.into(),
        src: "main".into(),
        optional: false,
        fallback: None,
        via: vec![],
        site: site.into(),
    }
}

#[test]
fn a_top_level_node() {
    let (m, h, t) = (doc(), hp(), TensorIndex::default());
    let mut c = cx(&m, &h, &t);
    op(&o(json!({"op": "embed", "id": "tok_embd", "in": "tokens", "out": "e", "w": {"table": "token_embd.weight"}})), &mut c).unwrap();
    let n = &c.nodes[0];
    assert_eq!((n.id.as_str(), n.op.as_str()), ("tok_embd", "embed"));
    assert_eq!(
        (n.ins.clone(), n.outs.clone()),
        (strs(&["tokens"]), strs(&["e"]))
    );
    assert_eq!(
        (n.segment, n.layer, n.kind.clone(), n.scope.as_str()),
        (Segment::Pre, None, None, "")
    );
    assert_eq!(
        n.weights,
        vec![wr("table", "token_embd.weight", "tok_embd")]
    );
    assert!(n.in_vals.is_empty() && n.out_vals.is_empty() && n.state.is_none());
}

#[test]
fn sites_inside_layers() {
    let (m, h, t) = (doc(), hp(), TensorIndex::default());
    let mut c = cx(&m, &h, &t);
    c.layer = Some(3);
    c.segment = Segment::Layers;
    op(&o(json!({"op": "linear", "id": "wq", "in": "x", "out": "q", "w": {"w": "blk.{i}.attn_q.weight"}})), &mut c).unwrap();
    op(&o(json!({"op": "gdn", "in": "x", "out": "o", "w": {"dt": {"name": "blk.{i}.ssm_dt.bias", "site": "dt_bias"}, "a": "blk.{i}.ssm_a"}})), &mut c).unwrap();
    assert_eq!(
        c.nodes[0].weights,
        vec![wr("w", "blk.3.attn_q.weight", "layers.3.wq")]
    );
    assert_eq!(c.nodes[0].kind.as_deref(), Some("d"));
    assert_eq!(c.nodes[0].layer, Some(3));
    assert_eq!(c.nodes[1].id, "gdn");
    assert_eq!(
        c.nodes[1].weights,
        vec![
            wr("dt", "blk.3.ssm_dt.bias", "layers.3.dt_bias"),
            wr("a", "blk.3.ssm_a", "layers.3.gdn.a")
        ]
    );
}

#[test]
fn attrs_values_and_literals() {
    let (m, h, t) = (doc(), hp(), TensorIndex::default());
    let mut c = cx(&m, &h, &t);
    op(&o(json!({"op": "rope", "in": "x", "out": "r", "attrs": {
        "out": "2*H*D", "fn": "silu", "eps": "eps", "mask": "window:4096", "k": 8, "renorm": true,
        "sections": "sec", "t": 0.5, "list": [1, "D"]
    }})), &mut c).unwrap();
    let a = &c.nodes[0].attrs;
    let want = vec![
        ("out", AttrVal::Val(int(64))),
        ("fn", AttrVal::Lit("silu".into())),
        ("eps", AttrVal::Val(Val::Float(1e-6))),
        ("mask", AttrVal::Lit("window:4096".into())),
        ("k", AttrVal::Val(int(8))),
        ("renorm", AttrVal::Val(Val::Bool(true))),
        ("sections", AttrVal::Val(list(&[11, 11, 10, 0]))),
        ("t", AttrVal::Val(Val::Float(0.5))),
        ("list", AttrVal::Val(list(&[1, 8]))),
    ];
    let want: Vec<(String, AttrVal)> = want.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    assert_eq!(*a, want);
}

#[test]
fn attr_errors() {
    for attrs in [
        json!({"x": "H / 0"}),
        json!({"x": null}),
        json!({"x": {"a": 1}}),
        json!({"x": ["silu", 1]}),
        json!({"x": "H + nope"}),
    ] {
        let (m, h, t) = (doc(), hp(), TensorIndex::default());
        let mut c = cx(&m, &h, &t);
        fails_with(
            op(
                &o(json!({"op": "id", "id": "n1", "in": "x", "out": "y", "attrs": attrs})),
                &mut c,
            ),
            ErrorKind::Format,
            "",
        );
    }
}

#[test]
fn names_must_be_bound_and_tokens_is_read_only() {
    let (m, h, t) = (doc(), hp(), TensorIndex::default());
    let mut c = cx(&m, &h, &t);
    fails_with(
        op(
            &o(json!({"op": "id", "id": "n1", "in": "nope", "out": "y"})),
            &mut c,
        ),
        ErrorKind::Format,
        "nope",
    );
    fails_with(
        op(
            &o(json!({"op": "id", "id": "n2", "in": "x", "out": "tokens"})),
            &mut c,
        ),
        ErrorKind::Format,
        "tokens",
    );
    op(
        &o(json!({"op": "add", "in": ["x", "x"], "out": "x"})),
        &mut c,
    )
    .unwrap();
    assert_eq!(c.nodes.last().unwrap().ins, strs(&["x", "x"]));
}

#[test]
fn frames_scope_state_and_renaming() {
    let (m, h, t) = (doc(), hp(), TensorIndex::default());
    let mut c = cx(&m, &h, &t);
    c.layer = Some(0);
    let mut f = Frame {
        inst: "moe/shared".into(),
        scope: "moe.shared".into(),
        ..Frame::default()
    };
    f.bind.insert("p".into(), "x".into());
    f.states.insert("kv".into(), "0.moe.shared.kv".into());
    c.enter(f);
    op(&o(json!({"op": "linear", "id": "ffn_up", "in": "p", "out": "u", "w": {"w": "blk.{i}.{s}.up"}, "state": "kv"})), &mut c).unwrap();
    let n = &c.nodes[0];
    assert_eq!(n.ins, strs(&["x"]));
    assert_eq!(n.outs, strs(&["moe/shared/u"]));
    assert_eq!(n.scope, "moe.shared");
    assert_eq!(n.state.as_deref(), Some("0.moe.shared.kv"));
    assert_eq!(
        n.weights,
        vec![wr("w", "blk.0.moe.shared.up", "layers.0.moe.shared.ffn_up")]
    );
    fails_with(
        op(
            &o(json!({"op": "attend", "id": "n9", "in": "p", "out": "a", "state": "rec"})),
            &mut c,
        ),
        ErrorKind::Format,
        "rec",
    );
}

#[test]
fn full_tensor_specs_are_copied() {
    let (m, h, t) = (doc(), hp(), TensorIndex::default());
    let mut c = cx(&m, &h, &t);
    op(&o(json!({"op": "linear", "id": "output", "in": "x", "out": "logits", "w": {"w": {
        "name": "output.weight", "src": "g", "optional": true, "fallback": "token_embd.weight", "via": [{"transpose": true}]
    }}})), &mut c).unwrap();
    let w = &c.nodes[0].weights[0];
    assert_eq!(w.src, "g");
    assert!(w.optional);
    assert_eq!(w.fallback.as_deref(), Some("token_embd.weight"));
    assert_eq!(w.via, vec![Adapter::Transpose(true)]);
}

#[test]
fn template_errors_and_node_budget() {
    let (m, h, t) = (doc(), hp(), TensorIndex::default());
    let mut c = cx(&m, &h, &t);
    fails_with(
        op(
            &o(json!({"op": "linear", "id": "n1", "in": "x", "out": "y", "w": {"w": "blk.{j}.w"}})),
            &mut c,
        ),
        ErrorKind::Format,
        "",
    );
    let lim = konyok_mdf::Limits {
        max_nodes: 1,
        ..LIM
    };
    let mut c = Cx::new(&m, &h, &t, lim, "toy", vec![]);
    op(&o(json!({"op": "id", "in": "tokens", "out": "a"})), &mut c).unwrap();
    fails_with(
        op(&o(json!({"op": "id", "in": "a", "out": "b"})), &mut c),
        ErrorKind::Format,
        "",
    );
}
