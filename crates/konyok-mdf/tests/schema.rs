// SPDX-License-Identifier: Apache-2.0

//! M1-03: `schema::from_node`, `schema::decode`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::schema::*;
use serde_json::json;

fn parse(v: serde_json::Value) -> konyok_core::Result<Mdf> {
    from_node(&node(v))
}

#[test]
fn the_toy_mdf_decodes() {
    let m = parse(toy_json()).unwrap();
    assert_eq!(m.id, "toy");
    assert_eq!(m.rev, Some(2));
    assert_eq!(m.family, Family::CausalLm);
    assert_eq!(m.graph.len(), 4);
    assert!(matches!(m.graph[1], Stmt::Layers(ref b) if b.len() == 3));
    assert!(matches!(
        m.hparams.get("n_vocab"),
        Some(HParam::ShapeOf { dim: 0, .. })
    ));
    assert_eq!(m, mdf(toy_json()));
}

#[test]
fn derive_keeps_document_order() {
    let mut v = toy_json();
    v["derive"] = json!({"z": "1", "a": "z+1", "m": "a*2"});
    let m = parse(v).unwrap();
    let names: Vec<&str> = m.derive.iter().map(|(k, _)| k).collect();
    assert_eq!(names, ["z", "a", "m"]);
}

#[test]
fn every_statement_kind() {
    let mut v = toy_json();
    v["graph"][1]["layers"] = json!([
        {"switch": {"block": [{"use": "mlp", "in": ["x"], "out": ["m"], "scope": "s{i}"}]}},
        {"if": "i == 0", "then": [{"op": "id", "in": "x", "out": "x"}], "else": []},
        {"repeat": {"n": 2, "as": "k", "do": [{"op": "id", "in": "x", "out": "x"}]}}
    ]);
    let m = parse(v).unwrap();
    let Stmt::Layers(b) = &m.graph[1] else {
        panic!()
    };
    assert!(matches!(b[0], Stmt::Switch(_)));
    assert!(matches!(b[1], Stmt::If(_)));
    assert!(matches!(&b[2], Stmt::Repeat(r) if r.var == "k" && r.n == ExprText("2".into())));
}

#[test]
fn versions_above_this_engine_are_unsupported() {
    let mut v = toy_json();
    v["mdf"] = json!(2);
    fails_with(parse(v), ErrorKind::Unsupported, "mdf");
    let mut v = toy_json();
    v["opset"] = json!(9);
    fails_with(parse(v), ErrorKind::Unsupported, "opset");
}

#[test]
fn unknown_bricks_are_unsupported() {
    let mut v = toy_json();
    v["blocks"]["mlp"]["body"][1]["op"] = json!("warp_drive");
    fails_with(parse(v), ErrorKind::Unsupported, "warp_drive");
    let mut v = toy_json();
    v["graph"][1]["layers"] =
        json!([{"if": "true", "then": [{"op": "frobnicate", "in": "x", "out": "x"}]}]);
    fails_with(parse(v), ErrorKind::Unsupported, "frobnicate");
}

#[test]
fn unknown_fields_are_refused_everywhere() {
    type Edit = Box<dyn Fn(&mut serde_json::Value)>;
    let cases: Vec<Edit> = vec![
        Box::new(|v| v["zzz"] = json!(1)),
        Box::new(|v| v["graph"][0]["colour"] = json!("red")),
        Box::new(|v| v["hparams"]["n_embd"]["kye"] = json!("x")),
        Box::new(|v| v["blocks"]["mlp"]["extra"] = json!(1)),
        Box::new(|v| v["kinds"]["of"] = json!({"uniform": "block", "x": 1})),
        Box::new(|v| v["match"]["gguf_arch"] = json!(["x"])),
        Box::new(|v| v["graph"][3]["w"]["w"]["opt"] = json!(true)),
        Box::new(|v| v["spec"] = json!({"mode": "auto", "speed": 9})),
    ];
    for (k, c) in cases.iter().enumerate() {
        let mut v = toy_json();
        c(&mut v);
        let e = fails(parse(v));
        assert_eq!(e.kind(), ErrorKind::Format, "case {k}: {e}");
    }
}

#[test]
fn sources_need_exactly_one_locator() {
    for src in [
        json!({}),
        json!({"path": "a.gguf", "sibling": "b-*.gguf"}),
        json!({"shards": false}),
    ] {
        let mut v = toy_json();
        v["sources"] = json!({"main": src});
        fails_with(parse(v), ErrorKind::Format, "main");
    }
    let mut v = toy_json();
    v["sources"] =
        json!({"main": {"shards": true}, "d": {"sibling": "dspark-*.gguf", "sha256": "ab"}});
    assert!(parse(v).is_ok());
}

#[test]
fn bad_ids_and_names() {
    let cases = [
        ("id", json!("bad id")),
        ("hparams", json!({"9x": {"value": 1}})),
        ("derive", json!({"n_embd": "1"})),
        ("blocks", json!({"a-b": {"in": [], "out": [], "body": []}})),
    ];
    for (k, val) in cases {
        let mut v = toy_json();
        v[k] = val;
        fails_with(parse(v), ErrorKind::Format, "");
    }
}

#[test]
fn use_of_an_unknown_block() {
    let mut v = toy_json();
    v["graph"][1]["layers"][1]["use"] = json!("nope");
    fails_with(parse(v), ErrorKind::Format, "nope");
}

#[test]
fn causal_lm_needs_a_graph() {
    let mut v = toy_json();
    v["graph"] = json!([]);
    fails_with(parse(v), ErrorKind::Format, "graph");
}

#[test]
fn vision_needs_preprocess_and_only_vision_has_it() {
    let pre = json!({
        "patch": 14, "merge": 2, "plan": "smart_resize", "min_pixels": 3136,
        "resize": {"filter": "bicubic"}, "normalize": {"mean": [0.5, 0.5, 0.5], "std": "img_std"}
    });
    let mut v = toy_json();
    v["preprocess"] = pre.clone();
    fails_with(parse(v), ErrorKind::Format, "preprocess");
    let vision = json!({
        "mdf": 1, "opset": 1, "id": "qwen35v", "family": "vision",
        "hparams": {"img_std": {"value": [0.5, 0.5, 0.5]}, "image_token_id": {"value": 151655}},
        "preprocess": pre,
        "graph": [
            {"op": "patch_embed", "in": "tokens", "out": ["p", "pos"], "w": {"w": "v.patch_embd.weight"}, "attrs": {"patch": 14}},
            {"op": "attend", "in": "p", "out": "a", "attrs": {"mask": "none"}},
            {"op": "pixel_merge", "in": "a", "out": "m", "attrs": {"r": 2, "mode": "concat"}},
            {"op": "inject", "in": ["tokens", "m"], "out": ["e", "pos"], "attrs": {"layout": "rows", "pos": "mrope"}}
        ]
    });
    let m = parse(vision.clone()).unwrap();
    assert_eq!(m.family, Family::Vision);
    assert_eq!(m.preprocess.unwrap().plan, PlanKind::SmartResize);
    let mut v = vision;
    v.as_object_mut().unwrap().remove("preprocess");
    fails_with(parse(v), ErrorKind::Format, "preprocess");
}

#[test]
fn spec_and_attachments() {
    let mut v = toy_json();
    v["spec"] = json!({"mode": "mtp", "n_max": 3, "adaptive": true, "p_min": 0.1});
    v["attach"] = json!({
        "mtp": {"kind": "mtp", "src": {"self": true}, "opts": {"vocab": "sub"}},
        "vision": {"kind": "vision", "src": {"sibling": "mmproj-*.gguf"}, "mdf": "qwen35v", "opts": {"max_tokens": 1024}}
    });
    let m = parse(v).unwrap();
    let sp = m.spec.unwrap();
    assert_eq!(sp.mode, Some(SpecMode::Mtp));
    assert_eq!(sp.n_max, Some(3));
    assert_eq!(m.attach.get("mtp").unwrap().kind, AttachKind::Mtp);
    assert_eq!(m.attach.get("mtp").unwrap().src.this, Some(true));
    let mut v = toy_json();
    v["attach"] = json!({
        "a": {"kind": "mtp", "src": {"sibling": "a.gguf"}},
        "b": {"kind": "mtp", "src": {"sibling": "b.gguf"}}
    });
    fails_with(parse(v), ErrorKind::Format, "mtp");
    let mut v = toy_json();
    v["attach"] = json!({"d": {"kind": "drafter", "src": {"self": true, "sibling": "x.gguf"}}});
    fails_with(parse(v), ErrorKind::Format, "d");
    let mut v = toy_json();
    v["spec"] = json!({"rerun": 1});
    fails_with(parse(v), ErrorKind::Format, "rerun");
}

#[test]
fn decode_quirks_and_patches() {
    let q: Vec<Quirk> = decode(&node(json!([
        {"id": "q1", "when": {"meta_eq": {"{a}.x": 1}}, "do": [{"set": "hparams.n_embd.default", "to": 8}]},
        {"id": "q2", "when": {"not": {"has_tensor": "x"}}, "do": [{"rename_tensor": {"from": "a", "to": "b"}}]}
    ])))
    .unwrap();
    assert_eq!(q.len(), 2);
    assert!(
        matches!(&q[0].patches[0], Patch::Set { path, to } if path == "hparams.n_embd.default" && *to == konyok_mdf::Node::Int(8))
    );
    fails_with(
        decode::<Vec<Quirk>>(&node(
            json!([{"id": "q", "when": {"sometimes": 1}, "do": []}]),
        )),
        ErrorKind::Format,
        "",
    );
    fails_with(
        decode::<Patch>(&node(json!({"set": "a", "to": 1, "and": 2}))),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn non_map_documents() {
    for v in [json!(1), json!([]), json!("mdf"), json!(null)] {
        fails_with(parse(v), ErrorKind::Format, "");
    }
}
