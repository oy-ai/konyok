// SPDX-License-Identifier: Apache-2.0

//! M1-22: `adapter::ty_after_a` (split, reshape, transpose, permute). Depends on expressions.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, GgmlType, Result};
use konyok_mdf::adapter::{ty_after, ty_after_a};
use konyok_mdf::resolved::{TensorTy, VarEnv};
use konyok_mdf::schema::Adapter;
use serde_json::json;

fn a(v: serde_json::Value) -> Adapter {
    serde_json::from_value(v).unwrap()
}
fn env() -> VarEnv {
    VarEnv::new(&[("H", int(4)), ("D", int(8)), ("E", int(64))])
}
fn run(t: &TensorTy, v: serde_json::Value) -> Result<TensorTy> {
    ty_after(t, &a(v), &env())
}

#[test]
fn split_rows_of_a_quantised_matrix() {
    let t = ty(&[96, 64], GgmlType::Q8_0);
    assert_eq!(
        run(
            &t,
            json!({"split": {"axis": 0, "sizes": ["H*D", "H*D*2"], "take": 1}})
        )
        .unwrap(),
        ty(&[64, 64], GgmlType::Q8_0)
    );
    assert_eq!(
        run(
            &t,
            json!({"split": {"axis": 0, "sizes": [32, 64], "take": 0}})
        )
        .unwrap(),
        ty(&[32, 64], GgmlType::Q8_0)
    );
}

#[test]
fn split_errors() {
    let t = ty(&[96, 64], GgmlType::Q8_0);
    for v in [
        json!({"split": {"axis": 0, "sizes": [32, 32], "take": 0}}),
        json!({"split": {"axis": 0, "sizes": [32, 64], "take": 2}}),
        json!({"split": {"axis": 0, "sizes": [0, 96], "take": 0}}),
        json!({"split": {"axis": 0, "sizes": [-32, 128], "take": 0}}),
        json!({"split": {"axis": 2, "sizes": [96], "take": 0}}),
        json!({"split": {"axis": 1, "sizes": [32, 32], "take": 0}}),
        json!({"split": {"axis": 0, "sizes": ["nope"], "take": 0}}),
        json!({"split": {"axis": 0, "sizes": ["9223372036854775807", 1], "take": 0}}),
    ] {
        fails_with(run(&t, v), ErrorKind::Format, "");
    }
}

#[test]
fn split_columns_of_a_plain_matrix() {
    let t = ty(&[8, 64], GgmlType::F32);
    assert_eq!(
        run(
            &t,
            json!({"split": {"axis": 1, "sizes": [16, 48], "take": 1}})
        )
        .unwrap(),
        ty(&[8, 48], GgmlType::F32)
    );
}

#[test]
fn reshape() {
    assert_eq!(
        run(&ty(&[64], GgmlType::F32), json!({"reshape": [1, "E"]})).unwrap(),
        ty(&[1, 64], GgmlType::F32)
    );
    assert_eq!(
        run(
            &ty(&[4, 64], GgmlType::Q8_0),
            json!({"reshape": [2, 2, 64]})
        )
        .unwrap(),
        ty(&[2, 2, 64], GgmlType::Q8_0)
    );
    fails_with(
        run(&ty(&[64], GgmlType::F32), json!({"reshape": [2, 30]})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        run(&ty(&[4, 64], GgmlType::Q8_0), json!({"reshape": [16, 16]})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        run(&ty(&[64], GgmlType::F32), json!({"reshape": [0, 64]})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        run(&ty(&[64], GgmlType::F32), json!({"reshape": [-1, -64]})),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn transpose() {
    assert_eq!(
        run(&ty(&[8, 64], GgmlType::F16), json!({"transpose": true})).unwrap(),
        ty(&[64, 8], GgmlType::F16)
    );
    assert_eq!(
        run(&ty(&[8, 64], GgmlType::Q8_0), json!({"transpose": false})).unwrap(),
        ty(&[8, 64], GgmlType::Q8_0)
    );
    fails_with(
        run(&ty(&[8, 64], GgmlType::Q8_0), json!({"transpose": true})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        run(&ty(&[2, 8, 64], GgmlType::F32), json!({"transpose": true})),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn permute() {
    assert_eq!(
        run(
            &ty(&[2, 3, 4], GgmlType::F32),
            json!({"permute": [2, 0, 1]})
        )
        .unwrap(),
        ty(&[4, 2, 3], GgmlType::F32)
    );
    assert_eq!(
        run(
            &ty(&[2, 3, 64], GgmlType::Q8_0),
            json!({"permute": [0, 1, 2]})
        )
        .unwrap(),
        ty(&[2, 3, 64], GgmlType::Q8_0)
    );
    for p in [json!([0, 0, 1]), json!([0, 1]), json!([0, 1, 3])] {
        fails_with(
            run(&ty(&[2, 3, 4], GgmlType::F32), json!({"permute": p})),
            ErrorKind::Format,
            "",
        );
    }
    fails_with(
        run(
            &ty(&[2, 3, 64], GgmlType::Q8_0),
            json!({"permute": [1, 0, 2]}),
        ),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn other_arms_are_internal() {
    fails_with(
        ty_after_a(
            &ty(&[4], GgmlType::F32),
            &a(json!({"dequant": "f32"})),
            &env(),
        ),
        ErrorKind::Internal,
        "",
    );
}

#[test]
fn chains() {
    let t = ty(&[96, 64], GgmlType::F32);
    let via: Vec<Adapter> = serde_json::from_value(json!([
        {"split": {"axis": 0, "sizes": [32, 64], "take": 0}}, {"transpose": true}, {"reshape": [64, 4, 8]}
    ])).unwrap();
    assert_eq!(
        konyok_mdf::adapter::chain(&t, &via, &env()).unwrap(),
        ty(&[64, 4, 8], GgmlType::F32)
    );
}
