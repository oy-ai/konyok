// SPDX-License-Identifier: Apache-2.0

//! M1-12: `kinds::resolve`. Depends on M1-04..06 (expressions).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, Result};
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::kinds::resolve;
use konyok_mdf::resolved::{HParams, Val};
use konyok_mdf::schema::Kinds;
use serde_json::json;

fn k(v: serde_json::Value) -> Kinds {
    serde_json::from_value(v).unwrap()
}
fn hp() -> HParams {
    HParams(
        [
            ("L".to_string(), int(8)),
            ("fai".to_string(), int(4)),
            ("neg".to_string(), int(-1)),
        ]
        .into_iter()
        .collect(),
    )
}
fn m() -> Metadata {
    let b = |v: bool| MetaValue::Bool(v);
    meta(&[
        ("general.architecture", s("g4")),
        (
            "g4.swa",
            arr(vec![
                b(true),
                b(true),
                b(false),
                b(true),
                b(true),
                b(false),
                b(true),
                b(false),
                b(true),
            ]),
        ),
        ("g4.short", arr(vec![b(true)])),
        (
            "g4.mixed",
            arr(vec![
                b(true),
                u(1),
                b(true),
                b(true),
                b(true),
                b(true),
                b(true),
                b(true),
            ]),
        ),
        ("g4.full", arr(vec![u(3), u(7)])),
        ("g4.oob", arr(vec![u(3), u(8)])),
        ("g4.pattern", s("SS*-SS*-")),
    ])
}
fn r(v: serde_json::Value) -> Result<Vec<String>> {
    resolve(&k(v), &hp(), &m(), &LIM)
}
fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn uniform() {
    assert_eq!(
        r(json!({"count": "L", "of": {"uniform": "block"}})).unwrap(),
        vec!["block".to_string(); 8]
    );
    assert_eq!(
        r(json!({"count": 0, "of": {"uniform": "block"}})).unwrap(),
        Vec::<String>::new()
    );
}

#[test]
fn periodic_like_qwen35() {
    let want = names(&["gdn", "gdn", "gdn", "attn", "gdn", "gdn", "gdn", "attn"]);
    assert_eq!(r(json!({"count": "L", "of": {"periodic": {"period": "fai", "phase": -1, "kind": "attn", "otherwise": "gdn"}}})).unwrap(), want);
    assert_eq!(r(json!({"count": "L", "of": {"periodic": {"period": 4, "phase": "neg", "kind": "attn", "otherwise": "gdn"}}})).unwrap(), want);
    let dory = names(&["attn", "mlp", "attn", "mlp"]);
    assert_eq!(r(json!({"count": 4, "of": {"periodic": {"period": 2, "phase": 1, "kind": "mlp", "otherwise": "attn"}}})).unwrap(), dory);
    fails_with(
        r(
            json!({"count": 4, "of": {"periodic": {"period": 0, "phase": 0, "kind": "a", "otherwise": "b"}}}),
        ),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn from_bools_like_gemma4() {
    let want = names(&["swa", "swa", "full", "swa", "swa", "full", "swa", "full"]);
    assert_eq!(r(json!({"count": "L", "of": {"from_bools": {"key": "{a}.swa", "if_true": "swa", "if_false": "full"}}})).unwrap(), want);
    fails_with(
        r(
            json!({"count": "L", "of": {"from_bools": {"key": "{a}.short", "if_true": "s", "if_false": "f"}}}),
        ),
        ErrorKind::Format,
        "",
    );
    fails_with(
        r(
            json!({"count": "L", "of": {"from_bools": {"key": "{a}.mixed", "if_true": "s", "if_false": "f"}}}),
        ),
        ErrorKind::Format,
        "",
    );
    fails_with(
        r(
            json!({"count": "L", "of": {"from_bools": {"key": "{a}.absent", "if_true": "s", "if_false": "f"}}}),
        ),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn from_list() {
    let want = names(&["d", "d", "d", "f", "d", "d", "d", "f"]);
    assert_eq!(r(json!({"count": "L", "of": {"from_list": {"key": "{a}.full", "kind": "f", "otherwise": "d"}}})).unwrap(), want);
    fails_with(
        r(
            json!({"count": "L", "of": {"from_list": {"key": "{a}.oob", "kind": "f", "otherwise": "d"}}}),
        ),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn from_chars_like_dory() {
    let want = names(&["swa", "swa", "full", "mlp", "swa", "swa", "full", "mlp"]);
    assert_eq!(
        r(json!({"count": "L", "of": {"from_chars": {"key": "{a}.pattern", "map": {"S": "swa", "*": "full", "-": "mlp"}}}})).unwrap(),
        want
    );
    fails_with(
        r(
            json!({"count": "L", "of": {"from_chars": {"key": "{a}.pattern", "map": {"S": "swa", "*": "full"}}}}),
        ),
        ErrorKind::Format,
        "-",
    );
    fails_with(
        r(
            json!({"count": "L", "of": {"from_chars": {"key": "{a}.pattern", "map": {"SS": "x", "*": "f", "-": "m"}}}}),
        ),
        ErrorKind::Format,
        "",
    );
    fails_with(
        r(
            json!({"count": 9, "of": {"from_chars": {"key": "{a}.pattern", "map": {"S": "s", "*": "f", "-": "m"}}}}),
        ),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn layer_count_bounds() {
    fails_with(
        r(json!({"count": 4097, "of": {"uniform": "b"}})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        r(json!({"count": "neg", "of": {"uniform": "b"}})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        r(json!({"count": "1.5", "of": {"uniform": "b"}})),
        ErrorKind::Format,
        "",
    );
    assert_eq!(
        r(json!({"count": 4096, "of": {"uniform": "b"}}))
            .unwrap()
            .len(),
        4096
    );
}

#[test]
fn count_is_an_expression() {
    assert_eq!(
        r(json!({"count": "L / 2", "of": {"uniform": "b"}}))
            .unwrap()
            .len(),
        4
    );
    let _ = Val::Int(0);
}

#[test]
fn key_needs_the_architecture() {
    let mm = meta(&[("x.swa", arr(vec![]))]);
    let e = resolve(
        &k(
            json!({"count": 0, "of": {"from_bools": {"key": "{a}.swa", "if_true": "s", "if_false": "f"}}}),
        ),
        &hp(),
        &mm,
        &LIM,
    );
    fails_with(e, ErrorKind::Format, "");
}
