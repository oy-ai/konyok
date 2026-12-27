// SPDX-License-Identifier: Apache-2.0

//! M1-10: `hparam::read`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, GgmlType, Result};
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::hparam::read;
use konyok_mdf::resolved::Val;
use konyok_mdf::schema::HParam;
use serde_json::json;

fn hp(v: serde_json::Value) -> HParam {
    serde_json::from_value(v).unwrap()
}
fn m() -> Metadata {
    meta(&[
        ("general.architecture", s("qwen35")),
        ("qwen35.block_count", u(40)),
        ("qwen35.attention.layer_norm_rms_epsilon", f(1e-6)),
        (
            "qwen35.rope.dimension_sections",
            arr(vec![u(11), u(11), u(10), u(0)]),
        ),
        ("qwen35.neg", MetaValue::Int(-3)),
        ("qwen35.flag", MetaValue::Bool(true)),
        ("qwen35.name", s("x")),
        ("qwen35.huge", u(u64::MAX)),
        ("qwen35.wide", u(1 << 21)),
        ("qwen35.fl", arr(vec![f(0.5), u(2)])),
        ("qwen35.nested", arr(vec![arr(vec![u(1)])])),
        ("qwen35.bools", arr(vec![MetaValue::Bool(true)])),
    ])
}
fn r(spec: serde_json::Value) -> Result<Val> {
    let ti = tindex(&[("token_embd.weight", &[151_936, 64], GgmlType::Q8_0)]);
    read("p", &hp(spec), "qwen35", &m(), &ti, &LIM)
}

#[test]
fn keys_with_the_architecture() {
    assert_eq!(r(json!({"key": "{a}.block_count"})).unwrap(), int(40));
    assert_eq!(
        r(json!({"key": "{a}.block_count", "type": "uint", "max": 4096})).unwrap(),
        int(40)
    );
    assert_eq!(
        r(json!({"key": "{a}.attention.layer_norm_rms_epsilon", "type": "float"})).unwrap(),
        Val::Float(1e-6)
    );
    assert_eq!(r(json!({"key": "{a}.flag"})).unwrap(), Val::Bool(true));
    assert_eq!(
        r(json!({"key": "{a}.name", "type": "str"})).unwrap(),
        Val::Str("x".into())
    );
    fails_with(
        r(json!({"key": "{arch}.block_count"})),
        ErrorKind::Format,
        "p",
    );
}

#[test]
fn defaults() {
    assert_eq!(
        r(json!({"key": "{a}.full_attention_interval", "default": 4})).unwrap(),
        int(4)
    );
    assert_eq!(
        r(json!({"key": "{a}.x", "type": "float", "default": 1})).unwrap(),
        Val::Float(1.0)
    );
    fails_with(
        r(json!({"key": "{a}.missing"})),
        ErrorKind::Format,
        "qwen35.missing",
    );
    fails_with(
        r(json!({"key": "{a}.missing", "default": null})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.missing", "type": "uint", "default": -1})),
        ErrorKind::Format,
        "p",
    );
}

#[test]
fn types() {
    assert_eq!(
        r(json!({"key": "{a}.block_count", "type": "float"})).unwrap(),
        Val::Float(40.0)
    );
    assert_eq!(
        r(json!({"key": "{a}.neg", "type": "int"})).unwrap(),
        int(-3)
    );
    fails_with(
        r(json!({"key": "{a}.neg", "type": "uint"})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.attention.layer_norm_rms_epsilon", "type": "uint"})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.name", "type": "int"})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.flag", "type": "str"})),
        ErrorKind::Format,
        "p",
    );
    fails_with(r(json!({"key": "{a}.huge"})), ErrorKind::Format, "p");
}

#[test]
fn lists() {
    assert_eq!(
        r(json!({"key": "{a}.rope.dimension_sections", "type": ["uint"], "len": [1, 4]})).unwrap(),
        list(&[11, 11, 10, 0])
    );
    assert_eq!(
        r(json!({"key": "{a}.fl", "type": ["float"]})).unwrap(),
        Val::List(vec![Val::Float(0.5), Val::Float(2.0)])
    );
    fails_with(
        r(json!({"key": "{a}.rope.dimension_sections", "type": ["uint"], "len": [1, 3]})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.block_count", "len": [1, 3]})),
        ErrorKind::Format,
        "p",
    );
    fails_with(r(json!({"key": "{a}.nested"})), ErrorKind::Format, "p");
    fails_with(
        r(json!({"key": "{a}.bools", "type": ["bool"]})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.block_count", "type": ["uint"]})),
        ErrorKind::Format,
        "p",
    );
}

#[test]
fn bounds() {
    fails_with(
        r(json!({"key": "{a}.block_count", "max": 32})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.block_count", "min": 41})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.attention.layer_norm_rms_epsilon", "min": 1e-3})),
        ErrorKind::Format,
        "p",
    );
    fails_with(r(json!({"key": "{a}.wide"})), ErrorKind::Format, "p");
    assert_eq!(
        r(json!({"key": "{a}.wide", "max": 4194304})).unwrap(),
        int(1 << 21)
    );
    fails_with(
        r(json!({"key": "{a}.rope.dimension_sections", "type": ["uint"], "max": 10})),
        ErrorKind::Format,
        "p",
    );
}

#[test]
fn per_layer_must_be_a_list() {
    assert!(r(json!({"key": "{a}.rope.dimension_sections", "per_layer": true})).is_ok());
    fails_with(
        r(json!({"key": "{a}.block_count", "per_layer": true})),
        ErrorKind::Format,
        "p",
    );
}

/// CFIX2 (6): `--mdf-set hparams.<id>.value=V` on a key-form hparam: the value wins over the
/// metadata and the default; type and bounds still apply.
#[test]
fn a_set_value_overrides_the_key() {
    assert_eq!(
        r(json!({"key": "{a}.block_count", "type": "uint", "max": 64, "value": 2})).unwrap(),
        int(2)
    );
    assert_eq!(
        r(json!({"key": "{a}.absent", "type": "float", "value": 3})).unwrap(),
        Val::Float(3.0)
    );
    fails_with(
        r(json!({"key": "{a}.block_count", "type": "uint", "max": 64, "value": 65})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"key": "{a}.block_count", "type": "uint", "value": -1})),
        ErrorKind::Format,
        "p",
    );
}

#[test]
fn shape_of_and_value() {
    assert_eq!(
        r(json!({"shape_of": "token_embd.weight", "dim": 0})).unwrap(),
        int(151_936)
    );
    assert_eq!(
        r(json!({"shape_of": "token_embd.weight", "dim": 1})).unwrap(),
        int(64)
    );
    fails_with(
        r(json!({"shape_of": "token_embd.weight", "dim": 2})),
        ErrorKind::Format,
        "p",
    );
    fails_with(
        r(json!({"shape_of": "output.weight", "dim": 0})),
        ErrorKind::Format,
        "output.weight",
    );
    assert_eq!(
        r(json!({"shape_of": "output.weight", "dim": 0, "default": 7})).unwrap(),
        int(7)
    );
    assert_eq!(
        r(json!({"shape_of": "token_embd.weight", "dim": 1, "default": 7})).unwrap(),
        int(64)
    );
    fails_with(
        r(json!({"shape_of": "output.weight", "dim": 0, "default": {"a": 1}})),
        ErrorKind::Format,
        "p",
    );
    assert_eq!(r(json!({"value": 2})).unwrap(), int(2));
    assert_eq!(r(json!({"value": [1, 2]})).unwrap(), list(&[1, 2]));
    fails_with(r(json!({"value": {"a": 1}})), ErrorKind::Format, "p");
}

#[test]
fn hostile_metadata() {
    let big = arr((0..(LIM.max_list as u64 + 1)).map(u).collect());
    let mm = meta(&[
        ("general.architecture", s("x")),
        ("x.big", big),
        ("x.nan", f(f64::NAN)),
        ("x.inf", f(f64::INFINITY)),
    ]);
    let ti = tindex(&[]);
    for k in ["{a}.big", "{a}.nan", "{a}.inf"] {
        fails_with(
            read("p", &hp(json!({"key": k})), "x", &mm, &ti, &LIM),
            ErrorKind::Format,
            "p",
        );
    }
}

/// A token map (deepseek41 `engram.token_map`, 129,280 entries) is over `max_list`: an explicit
/// `len: [lo, hi]` raises the cap to `hi`, which `max_map` bounds; both checked before the list.
#[test]
fn len_caps_a_map_array() {
    let n = LIM.max_list as u64 + 2;
    let mm = meta(&[
        ("general.architecture", s("x")),
        ("x.map", arr((0..n).map(u).collect())),
    ]);
    let ti = tindex(&[]);
    let rd = |spec| read("p", &hp(spec), "x", &mm, &ti, &LIM);
    fails_with(
        rd(json!({"key": "{a}.map", "type": ["int"]})),
        ErrorKind::Format,
        "exceeds",
    );
    let v = rd(json!({"key": "{a}.map", "type": ["int"], "len": [1, LIM.max_map]})).unwrap();
    assert_eq!(v.as_list().map(<[Val]>::len), Some(n as usize));
    fails_with(
        rd(json!({"key": "{a}.map", "len": [1, n - 1]})),
        ErrorKind::Format,
        "exceeds",
    );
    fails_with(
        rd(json!({"key": "{a}.map", "len": [1, LIM.max_map + 1]})),
        ErrorKind::Format,
        "exceeds",
    );
}
