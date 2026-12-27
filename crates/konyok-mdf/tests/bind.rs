// SPDX-License-Identifier: Apache-2.0

//! M1-24: `bind::bind`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, GgmlType};
use konyok_mdf::bind::bind;
use konyok_mdf::resolved::{Aliases, FlatNode, Segment, SourceIx, Sources, WeightRef};
use konyok_mdf::schema::Adapter;

fn node(id: &str, layer: Option<u32>, ws: Vec<WeightRef>) -> FlatNode {
    FlatNode {
        id: id.into(),
        op: "linear".into(),
        segment: Segment::Pre,
        layer,
        kind: None,
        scope: String::new(),
        ins: vec![],
        outs: vec![],
        in_vals: vec![],
        out_vals: vec![],
        attrs: vec![],
        weights: ws,
        state: None,
    }
}
fn w(slot: &str, name: &str, site: &str) -> WeightRef {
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
fn srcs() -> Sources {
    let mut s = Sources::main(
        meta(&[]),
        tindex(&[
            ("token_embd.weight", &[16, 8], GgmlType::F32),
            ("blk.0.attn_q.weight", &[8, 8], GgmlType::Q8_0),
            ("blk.0.qkv.weight", &[24, 8], GgmlType::F32),
        ]),
    );
    s.0.insert(
        "g".into(),
        SourceIx {
            meta: meta(&[]),
            ti: tindex(&[("a2c.weight", &[4, 8], GgmlType::F16)]),
        },
    );
    s
}

#[test]
fn exact_names_in_node_then_slot_order() {
    let ns = vec![
        node(
            "tok_embd",
            None,
            vec![w("table", "token_embd.weight", "tok_embd")],
        ),
        node(
            "wq",
            Some(0),
            vec![w("w", "blk.0.attn_q.weight", "layers.0.wq")],
        ),
    ];
    let b = bind(&ns, &srcs(), &Aliases::new()).unwrap();
    assert_eq!(b.len(), 2);
    assert_eq!(
        (b[0].node, b[0].slot.as_str(), b[0].site.as_str()),
        (0, "table", "tok_embd")
    );
    assert_eq!(b[0].file.as_deref(), Some("token_embd.weight"));
    assert_eq!(b[0].ty, Some(ty(&[16, 8], GgmlType::F32)));
    assert_eq!(
        (b[1].node, b[1].layer, b[1].declared.as_str()),
        (1, Some(0), "blk.0.attn_q.weight")
    );
    assert_eq!(b[1].ty, Some(ty(&[8, 8], GgmlType::Q8_0)));
}

#[test]
fn fallback_and_optional() {
    let mut out = w("w", "output.weight", "output");
    out.optional = true;
    out.fallback = Some("token_embd.weight".into());
    let mut opt = w("b", "blk.0.attn_q.bias", "layers.0.wq.b");
    opt.optional = true;
    let ns = vec![
        node("output", None, vec![out]),
        node("wq", Some(0), vec![opt]),
    ];
    let b = bind(&ns, &srcs(), &Aliases::new()).unwrap();
    assert_eq!(b[0].file.as_deref(), Some("token_embd.weight"));
    assert_eq!(b[0].declared, "output.weight");
    assert_eq!(b[0].fallback.as_deref(), Some("token_embd.weight"));
    assert!(b[0].optional);
    assert_eq!(b[1].file, None);
    assert_eq!(b[1].ty, None);
}

#[test]
fn aliases_come_first() {
    let mut al = Aliases::new();
    al.insert("blk.0.attn_q.weight".into(), "blk.0.qkv.weight".into());
    al.insert("output.weight".into(), "not_in_file".into());
    let mut out = w("w", "output.weight", "output");
    out.fallback = Some("token_embd.weight".into());
    let ns = vec![
        node(
            "wq",
            Some(0),
            vec![w("w", "blk.0.attn_q.weight", "layers.0.wq")],
        ),
        node("output", None, vec![out]),
    ];
    let b = bind(&ns, &srcs(), &al).unwrap();
    assert_eq!(b[0].file.as_deref(), Some("blk.0.qkv.weight"));
    assert_eq!(b[1].file.as_deref(), Some("token_embd.weight"));
}

#[test]
fn all_missing_names_in_one_error() {
    let ns = vec![
        node("a", Some(1), vec![w("w", "blk.1.zz.weight", "layers.1.a")]),
        node("b", Some(0), vec![w("w", "blk.0.aa.weight", "layers.0.b")]),
        node("c", Some(1), vec![w("w", "blk.1.zz.weight", "layers.1.c")]),
    ];
    let e = fails_with(
        bind(&ns, &srcs(), &Aliases::new()),
        ErrorKind::Format,
        "blk.0.aa.weight",
    );
    let t = e.to_string();
    assert!(t.contains("blk.1.zz.weight"), "{t}");
    assert!(
        t.find("blk.0.aa").unwrap() < t.find("blk.1.zz").unwrap(),
        "sorted: {t}"
    );
    assert_eq!(t.matches("blk.1.zz.weight").count(), 1, "deduplicated: {t}");
}

#[test]
fn other_sources() {
    let mut g = w("w", "a2c.weight", "adapt");
    g.src = "g".into();
    let b = bind(&[node("adapt", None, vec![g])], &srcs(), &Aliases::new()).unwrap();
    assert_eq!(b[0].src, "g");
    assert_eq!(b[0].ty, Some(ty(&[4, 8], GgmlType::F16)));
    let mut bad = w("w", "a2c.weight", "adapt");
    bad.src = "nope".into();
    fails_with(
        bind(&[node("adapt", None, vec![bad])], &srcs(), &Aliases::new()),
        ErrorKind::Format,
        "nope",
    );
}

/// CFIX2: an absent attachment's source (`attach.<id>`) holds no tensor: optional slots bind
/// nothing, required ones are missing; any other unknown source is still an error.
#[test]
fn an_absent_attachment_holds_no_tensor() {
    let mut o = w("newline", "v.image_newline", "inject.newline");
    (o.src, o.optional) = ("attach.vision".into(), true);
    let b = bind(&[node("inject", None, vec![o])], &srcs(), &Aliases::new()).unwrap();
    assert_eq!(
        (b[0].src.as_str(), &b[0].file, &b[0].ty),
        ("attach.vision", &None, &None)
    );
    let mut r = w("newline", "v.image_newline", "inject.newline");
    r.src = "attach.vision".into();
    fails_with(
        bind(&[node("inject", None, vec![r])], &srcs(), &Aliases::new()),
        ErrorKind::Format,
        "v.image_newline",
    );
}

#[test]
fn tied_weights_need_equal_via() {
    let mut out = w("w", "token_embd.weight", "output");
    let ns = vec![
        node(
            "tok_embd",
            None,
            vec![w("table", "token_embd.weight", "tok_embd")],
        ),
        node("output", None, vec![out.clone()]),
    ];
    assert_eq!(bind(&ns, &srcs(), &Aliases::new()).unwrap().len(), 2);
    out.via = vec![Adapter::Transpose(true)];
    let ns = vec![
        node(
            "tok_embd",
            None,
            vec![w("table", "token_embd.weight", "tok_embd")],
        ),
        node("output", None, vec![out]),
    ];
    let e = fails_with(
        bind(&ns, &srcs(), &Aliases::new()),
        ErrorKind::Format,
        "token_embd.weight",
    );
    assert!(
        e.to_string().contains("tok_embd") && e.to_string().contains("output"),
        "{e}"
    );
}

#[test]
fn via_is_carried_unchanged() {
    let mut x = w("w", "blk.0.qkv.weight", "layers.0.wq");
    x.via = vec![Adapter::Transpose(false)];
    let b = bind(&[node("wq", Some(0), vec![x])], &srcs(), &Aliases::new()).unwrap();
    assert_eq!(b[0].via, vec![Adapter::Transpose(false)]);
}

#[test]
fn no_weights() {
    assert!(
        bind(&[node("x", None, vec![])], &srcs(), &Aliases::new())
            .unwrap()
            .is_empty()
    );
}
