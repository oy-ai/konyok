// SPDX-License-Identifier: Apache-2.0

//! M1-25: `resolve::resolve`. Depends on every earlier M1 stub (01–24, 45–47).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::node::Node;
use konyok_mdf::resolve::resolve;
use konyok_mdf::resolved::{Resolved, Sources, Spec, Val};
use konyok_mdf::schema::{Patch, SpecMode};
use serde_json::json;

fn srcs() -> Sources {
    let (m, ti) = toy_header();
    Sources::main(m, ti)
}
fn run(v: serde_json::Value, over: &[Patch]) -> konyok_core::Result<Resolved> {
    resolve(node(v), &srcs(), over, &LIM)
}

#[test]
fn the_toy_resolves() {
    let r = run(toy_json(), &[]).unwrap();
    assert_eq!((r.id.as_str(), r.rev), ("toy", 2));
    assert_eq!(r.hparams.get("n_layer"), Some(&int(2)));
    assert_eq!(r.hparams.get("n_vocab"), Some(&int(16)));
    assert_eq!(r.hparams.get("two_e"), Some(&int(16)));
    assert!(matches!(r.hparams.get("rms_eps"), Some(Val::Float(_))));
    assert_eq!(r.kinds, strs(&["block", "block"]));
    assert_eq!(r.nodes.len(), 13);
    assert_eq!(r.nodes[12].outs, strs(&["logits"]));
    assert!(!r.nodes[12].out_vals.is_empty(), "ssa ran");
    assert_eq!(r.weights.len(), 9);
    let out = r.weights.iter().find(|w| w.site == "output").unwrap();
    assert_eq!(out.file.as_deref(), Some("token_embd.weight"));
    let sites: Vec<&str> = r.weights.iter().map(|w| w.site.as_str()).collect();
    assert!(sites.contains(&"layers.1.ffn_up"), "{sites:?}");
    assert!(r.applied.is_empty() && r.states.is_empty());
    assert_eq!(r.spec, Spec::DEFAULT);
    assert_eq!(r.preprocess, None);
}

#[test]
fn sha256_of_the_final_document() {
    let r = run(toy_json(), &[]).unwrap();
    let want = konyok_loader::source::sha256_hex(
        serde_json::to_string(&node(toy_json())).unwrap().as_bytes(),
    );
    assert_eq!(r.sha256, want);
    let p = Patch::Set {
        path: "derive.two_e".into(),
        to: Node::str("3*n_embd"),
    };
    let r2 = run(toy_json(), &[p]).unwrap();
    assert_ne!(r2.sha256, r.sha256);
    assert_eq!(r2.hparams.get("two_e"), Some(&int(24)));
}

#[test]
fn overrides_then_quirks() {
    let mut v = toy_json();
    v["quirks"] = json!([{"id": "wide", "when": {"meta_eq": {"{a}.embedding_length": 8}}, "do": [{"set": "derive.two_e", "to": "4*n_embd"}]}]);
    let p = Patch::Set {
        path: "derive.two_e".into(),
        to: Node::str("3*n_embd"),
    };
    let r = run(v, &[p]).unwrap();
    assert_eq!(r.applied, strs(&["wide"]));
    assert_eq!(
        r.hparams.get("two_e"),
        Some(&int(32)),
        "quirks apply after overrides"
    );
}

#[test]
fn missing_tensors_are_listed() {
    let mut v = toy_json();
    v["graph"][1]["layers"][0]["w"]["g"] = json!("blk.{i}.attn_norm.weight");
    let e = fails_with(run(v, &[]), ErrorKind::Format, "blk.0.attn_norm.weight");
    assert!(e.to_string().contains("blk.1.attn_norm.weight"), "{e}");
}

#[test]
fn require_and_logits() {
    let mut v = toy_json();
    v["require"] = json!(["n_embd > 100"]);
    fails_with(run(v, &[]), ErrorKind::Format, "n_embd > 100");
    let mut v = toy_json();
    v["graph"][3]["out"] = json!("y");
    fails_with(run(v, &[]), ErrorKind::Format, "logits");
}

#[test]
fn compose_is_not_yet_supported_and_main_is_required() {
    let mut v = toy_json();
    v["compose"] = json!([{"take": "a.layers", "range": [0, 1]}]);
    fails_with(run(v, &[]), ErrorKind::Unsupported, "compose");
    fails_with(
        resolve(node(toy_json()), &Sources::default(), &[], &LIM),
        ErrorKind::Format,
        "main",
    );
}

#[test]
fn spec_layers_onto_the_default() {
    let mut v = toy_json();
    v["spec"] = json!({"mode": "ngram", "n_max": 4});
    let r = run(v, &[]).unwrap();
    assert_eq!(
        r.spec,
        Spec {
            mode: SpecMode::Ngram,
            n_max: 4,
            ..Spec::DEFAULT
        }
    );
    let mut v = toy_json();
    v["spec"] = json!({"mode": "auto", "n_max": 99});
    let r = run(v, &[]).unwrap();
    assert_eq!((r.spec.mode, r.spec.n_max), (SpecMode::Ngram, 7));
    let mut v = toy_json();
    v["spec"] = json!({"mode": "mtp"});
    fails_with(run(v, &[]), ErrorKind::InvalidInput, "mtp");
    let mut v = toy_json();
    v["spec"] = json!({"mode": "auto"});
    v["attach"] = json!({"m": {"kind": "mtp", "src": {"self": true}}});
    assert_eq!(run(v, &[]).unwrap().spec.mode, SpecMode::Mtp);
}

#[test]
fn hostile_layer_count() {
    let (mut m, ti) = toy_header();
    m.0.insert("toy.block_count".into(), u(1 << 40));
    fails_with(
        resolve(node(toy_json()), &Sources::main(m, ti), &[], &LIM),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn the_toy_yaml_resolves_like_the_json() {
    let doc = konyok_mdf::yaml::parse(TOY_YAML, &LIM).unwrap();
    assert_eq!(
        resolve(doc, &srcs(), &[], &LIM).unwrap(),
        run(toy_json(), &[]).unwrap()
    );
}

/// CFIX2 (4): `shape_of` reads the header of its `src` (`host` in an attached part); an absent
/// source answers with the default only.
#[test]
fn shape_of_reads_its_source() {
    let mut v = toy_json();
    v["hparams"]["host_vocab"] = json!({"shape_of": "token_embd.weight", "dim": 0, "src": "host"});
    v["hparams"]["opt_vocab"] =
        json!({"shape_of": "token_embd.weight", "dim": 0, "src": "host", "default": 3});
    let mut ss = srcs();
    let host = konyok_mdf::resolved::SourceIx {
        meta: meta(&[("general.architecture", s("big"))]),
        ti: tindex(&[("token_embd.weight", &[99, 8], konyok_core::GgmlType::F32)]),
    };
    ss.0.insert("host".into(), host);
    let r = resolve(node(v.clone()), &ss, &[], &LIM).unwrap();
    assert_eq!(r.hparams.get("host_vocab"), Some(&int(99)));
    assert_eq!(r.hparams.get("opt_vocab"), Some(&int(99)));
    fails_with(run(v.clone(), &[]), ErrorKind::Format, "host_vocab");
    v["hparams"].as_object_mut().unwrap().remove("host_vocab");
    assert_eq!(run(v, &[]).unwrap().hparams.get("opt_vocab"), Some(&int(3)));
}

/// CFIX2 (6): an override `hparams.<id>.value=V` (the `--mdf-set` patch) on a key-form hparam.
#[test]
fn a_value_override_on_a_key_hparam() {
    let set = |v: &str| konyok_mdf::patch::parse_set(v, &LIM).unwrap();
    let r = run(toy_json(), &[set("hparams.rms_eps.value=0.5")]).unwrap();
    assert_eq!(r.hparams.get("rms_eps"), Some(&Val::Float(0.5)));
    fails_with(
        run(toy_json(), &[set("hparams.rms_eps.value=2")]),
        ErrorKind::Format,
        "rms_eps",
    );
}

/// CFIX2 (5): `has_key('<key>')` in a graph expression tests the main source's metadata (`{a}`
/// expands).
#[test]
fn has_key_tests_the_metadata() {
    let mut v = toy_json();
    v["graph"][0]["attrs"] =
        json!({"scale": "if(has_key('{a}.block_count') && !has_key('{a}.nope'), 2, 3)"});
    let r = run(v, &[]).unwrap();
    let scale = r.nodes[0].attrs.iter().find(|(k, _)| k == "scale");
    assert_eq!(
        scale.map(|(_, v)| v),
        Some(&konyok_mdf::resolved::AttrVal::Val(int(2)))
    );
}

/// NV2 (S5 fallback): a language-model graph may read `media` (encoder rows) and `media_pos`
/// (their grid positions); `Resolved::inputs` lists the reserved inputs the graph reads with
/// their value ids. A vision graph binds only `image`.
#[test]
fn media_inputs_of_a_language_model() {
    let mut v = toy_json();
    v["graph"].as_array_mut().unwrap().insert(
        1,
        json!({"op": "inject", "id": "inject", "in": ["tokens", "x", "media", "media_pos"], "out": ["x", "pos"]}),
    );
    let r = run(v.clone(), &[]).unwrap();
    let n_out: u32 = r.nodes.iter().map(|n| n.outs.len() as u32).sum();
    let inj = r.nodes.iter().find(|n| n.id == "inject").unwrap();
    assert_eq!(inj.in_vals[2..], [n_out + 1, n_out + 2]);
    assert_eq!(
        r.inputs(),
        vec![
            ("tokens", 0),
            ("media", n_out + 1),
            ("media_pos", n_out + 2)
        ]
    );
    assert_eq!(run(toy_json(), &[]).unwrap().inputs(), vec![("tokens", 0)]);
    v["family"] = json!("vision");
    v["preprocess"] = json!({"patch": 2, "plan": "pad_grid", "resize": {"filter": "bilinear"},
                             "normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}});
    v["graph"][0]["in"] = json!("image");
    v["graph"][1]["in"] = json!(["x", "media", "media_pos"]);
    fails_with(run(v, &[]), ErrorKind::Format, "media");
}
