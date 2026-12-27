// SPDX-License-Identifier: Apache-2.0

//! M1-11: `hparam::finish` (derive, require, per_layer). Depends on M1-04..07 (expressions).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::hparam::finish;
use konyok_mdf::resolved::{HParams, Val};
use serde_json::json;

fn hps(pairs: &[(&str, Val)]) -> HParams {
    HParams(
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    )
}
fn doc(derive: serde_json::Value, require: serde_json::Value) -> konyok_mdf::Mdf {
    let mut v = toy_json();
    v["derive"] = derive;
    v["require"] = require;
    mdf(v)
}
fn base() -> HParams {
    hps(&[
        ("n_layer", int(2)),
        ("n_embd", int(8)),
        ("rms_eps", Val::Float(1e-6)),
        ("n_vocab", int(16)),
    ])
}

#[test]
fn derives_in_order() {
    let m = doc(
        json!({"two_e": "2*n_embd", "four_e": "two_e*2", "half": "n_embd / 2"}),
        json!([]),
    );
    let mut hp = base();
    finish(&m, &mut hp).unwrap();
    assert_eq!(hp.get("two_e"), Some(&int(16)));
    assert_eq!(hp.get("four_e"), Some(&int(32)));
    assert_eq!(hp.get("half"), Some(&int(4)));
}

#[test]
fn a_derive_cannot_see_later_ones() {
    let m = doc(json!({"a": "b + 1", "b": "1"}), json!([]));
    fails_with(finish(&m, &mut base()), ErrorKind::Format, "b");
}

#[test]
fn a_derive_cannot_shadow_an_hparam() {
    let m = doc(json!({"n_embd": "1"}), json!([]));
    fails_with(finish(&m, &mut base()), ErrorKind::Format, "n_embd");
}

#[test]
fn requires_hold() {
    let m = doc(
        json!({}),
        json!([
            "n_embd % 2 == 0",
            "n_layer >= 1 && n_layer <= 64",
            "rms_eps > 0"
        ]),
    );
    finish(&m, &mut base()).unwrap();
}

#[test]
fn a_failed_require_quotes_the_expression() {
    let m = doc(json!({}), json!(["n_embd % 2 == 0", "n_vocab > 1000"]));
    fails_with(finish(&m, &mut base()), ErrorKind::Format, "n_vocab > 1000");
}

#[test]
fn a_non_bool_require_is_an_error() {
    let m = doc(json!({}), json!(["n_embd"]));
    fails_with(finish(&m, &mut base()), ErrorKind::Format, "n_embd");
}

#[test]
fn expression_errors_propagate() {
    for d in [
        json!({"x": "n_embd / 0"}),
        json!({"x": "nope * 2"}),
        json!({"x": "9223372036854775807 + n_embd"}),
    ] {
        let m = doc(d, json!([]));
        fails_with(finish(&m, &mut base()), ErrorKind::Format, "");
    }
}

#[test]
fn per_layer_lists_cover_every_layer() {
    let mut v = toy_json();
    v["hparams"]["ratio"] = json!({"key": "{a}.ratio", "type": ["uint"], "per_layer": true});
    let m = mdf(v);
    let mut ok = base();
    ok.0.insert("ratio".into(), list(&[0, 4]));
    finish(&m, &mut ok).unwrap();
    let mut long = base();
    long.0.insert("ratio".into(), list(&[0, 4, 2]));
    finish(&m, &mut long).unwrap();
    assert_eq!(long.get("ratio"), Some(&list(&[0, 4, 2])));
    let mut short = base();
    short.0.insert("ratio".into(), list(&[0]));
    fails_with(finish(&m, &mut short), ErrorKind::Format, "ratio");
}

#[test]
fn derive_floats_and_functions() {
    let m = doc(
        json!({"scale": "1.0 / n_embd", "hd": "div_ceil(n_embd, 3)", "mx": "max(n_layer, 4)"}),
        json!([]),
    );
    let mut hp = base();
    finish(&m, &mut hp).unwrap();
    assert_eq!(hp.get("scale"), Some(&Val::Float(0.125)));
    assert_eq!(hp.get("hd"), Some(&int(3)));
    assert_eq!(hp.get("mx"), Some(&int(4)));
}
