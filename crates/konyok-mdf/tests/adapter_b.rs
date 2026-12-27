// SPDX-License-Identifier: Apache-2.0

//! M1-23: `adapter::ty_after_b` (concat, dequant, scale, transform). Depends on M1-08 (templates).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, GgmlType, Plugin, Result};
use konyok_loader::transform::{InputTransform, TransformRegistry, WeightTransform};
use konyok_loader::{Metadata, WeightSource};
use konyok_mdf::adapter::{ty_after, ty_after_b};
use konyok_mdf::resolved::{TensorTy, VarEnv};
use konyok_mdf::schema::Adapter;
use serde_json::json;
use std::collections::BTreeMap;

struct Fake;
impl Plugin for Fake {
    fn id(&self) -> &'static str {
        "fake_rotation"
    }
}
impl WeightTransform for Fake {
    fn detect(&self, _: &Metadata) -> bool {
        false
    }
    fn plan(&self, _: &dyn WeightSource) -> Result<BTreeMap<String, InputTransform>> {
        Ok(BTreeMap::new())
    }
}
konyok_core::register!(TransformRegistry, Fake);

fn a(v: serde_json::Value) -> Adapter {
    serde_json::from_value(v).unwrap()
}
fn env() -> VarEnv {
    let mut e = VarEnv::new(&[("i", int(2))]);
    e.tensors = tindex(&[
        ("blk.2.attn_k.weight", &[16, 64], GgmlType::Q8_0),
        ("blk.2.attn_v.weight", &[16, 64], GgmlType::Q8_0),
        ("blk.2.attn_kt.weight", &[64, 16], GgmlType::Q8_0),
        ("blk.2.f32.weight", &[16, 64], GgmlType::F32),
        ("blk.2.scale", &[32], GgmlType::F32),
        ("blk.2.bad_scale", &[31], GgmlType::F32),
        ("blk.2.wide.weight", &[16, 128], GgmlType::Q8_0),
    ]);
    e
}
fn run(t: &TensorTy, v: serde_json::Value) -> Result<TensorTy> {
    ty_after(t, &a(v), &env())
}

#[test]
fn concat_rows() {
    let q = ty(&[32, 64], GgmlType::Q8_0);
    assert_eq!(
        run(
            &q,
            json!({"concat": ["blk.{i}.attn_k.weight", "blk.{i}.attn_v.weight"]})
        )
        .unwrap(),
        ty(&[64, 64], GgmlType::Q8_0)
    );
}

#[test]
fn concat_parts_go_through_their_own_via() {
    let q = ty(&[32, 64], GgmlType::Q8_0);
    let v = json!({"concat": [{"name": "blk.{i}.wide.weight", "via": [{"reshape": [32, 64]}]}]});
    assert_eq!(run(&q, v).unwrap(), ty(&[64, 64], GgmlType::Q8_0));
}

#[test]
fn concat_mismatches() {
    let q = ty(&[32, 64], GgmlType::Q8_0);
    for v in [
        json!({"concat": ["blk.{i}.f32.weight"]}),
        json!({"concat": ["blk.{i}.attn_kt.weight"]}),
        json!({"concat": ["blk.{i}.missing"]}),
        json!({"concat": ["blk.{j}.attn_k.weight"]}),
    ] {
        fails_with(run(&q, v), ErrorKind::Format, "");
    }
}

#[test]
fn dequant() {
    let q = ty(&[32, 64], GgmlType::Q8_0);
    assert_eq!(
        run(&q, json!({"dequant": "f32"})).unwrap(),
        ty(&[32, 64], GgmlType::F32)
    );
    assert_eq!(
        run(&q, json!({"dequant": "f16"})).unwrap(),
        ty(&[32, 64], GgmlType::F16)
    );
    assert_eq!(
        run(&ty(&[4, 64], GgmlType::F32), json!({"dequant": "q8_0"})).unwrap(),
        ty(&[4, 64], GgmlType::Q8_0)
    );
    fails_with(
        run(&ty(&[4, 48], GgmlType::F32), json!({"dequant": "q8_0"})),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn scale() {
    let t = ty(&[32, 64], GgmlType::F32);
    assert_eq!(run(&t, json!({"scale": "blk.{i}.scale"})).unwrap(), t);
    fails_with(
        run(&t, json!({"scale": "blk.{i}.bad_scale"})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        run(&t, json!({"scale": "blk.{i}.missing"})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        run(
            &ty(&[32, 64], GgmlType::Q8_0),
            json!({"scale": "blk.{i}.scale"}),
        ),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn transform() {
    let t = ty(&[32, 64], GgmlType::Q8_0);
    assert_eq!(run(&t, json!({"transform": "fake_rotation"})).unwrap(), t);
    fails_with(
        run(&t, json!({"transform": "prism_hadamard_v9"})),
        ErrorKind::Unsupported,
        "prism_hadamard_v9",
    );
}

#[test]
fn other_arms_are_internal() {
    fails_with(
        ty_after_b(
            &ty(&[4], GgmlType::F32),
            &a(json!({"transpose": true})),
            &env(),
        ),
        ErrorKind::Internal,
        "",
    );
}

#[test]
fn dequant_then_scale() {
    let via: Vec<Adapter> =
        serde_json::from_value(json!([{"dequant": "f32"}, {"scale": "blk.{i}.scale"}])).unwrap();
    let out = konyok_mdf::adapter::chain(&ty(&[32, 64], GgmlType::Q8_0), &via, &env()).unwrap();
    assert_eq!(out, ty(&[32, 64], GgmlType::F32));
}
