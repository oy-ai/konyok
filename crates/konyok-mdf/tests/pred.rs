// SPDX-License-Identifier: Apache-2.0

//! M1-16: `pred::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::{ErrorKind, GgmlType, Result};
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::pred::eval;
use konyok_mdf::resolved::TensorIndex;
use konyok_mdf::schema::Pred;
use serde_json::json;

fn m() -> Metadata {
    meta(&[
        ("general.architecture", s("qwen4")),
        ("qwen4.expert_count", u(256)),
        ("qwen4.eps", f(1e-6)),
        ("qwen4.name", s("Flash")),
        ("qwen4.flag", MetaValue::Bool(false)),
        ("qwen4.sec", arr(vec![u(1), u(2)])),
        ("general.file_type", MetaValue::Int(7)),
    ])
}
fn ti() -> TensorIndex {
    tindex(&[
        ("blk.0.attn_qkv_gate.weight", &[64, 32], GgmlType::Q8_0),
        ("blk.0.ssm_beta_alpha.weight", &[8, 32], GgmlType::F32),
        ("token_embd.weight", &[16, 32], GgmlType::F16),
    ])
}
fn p(v: serde_json::Value) -> Result<bool> {
    let pr: Pred = serde_json::from_value(v).unwrap();
    eval(&pr, &m(), &ti())
}

#[test]
fn meta_eq_numbers_loosely() {
    assert!(p(json!({"meta_eq": {"{a}.expert_count": 256}})).unwrap());
    assert!(p(json!({"meta_eq": {"{a}.expert_count": 256.0}})).unwrap());
    assert!(p(json!({"meta_eq": {"general.file_type": 7}})).unwrap());
    assert!(!p(json!({"meta_eq": {"{a}.expert_count": 128}})).unwrap());
    assert!(p(json!({"meta_eq": {"{a}.name": "Flash", "{a}.flag": false}})).unwrap());
    assert!(p(json!({"meta_eq": {"{a}.sec": [1, 2]}})).unwrap());
    assert!(!p(json!({"meta_eq": {"{a}.sec": [1]}})).unwrap());
}

#[test]
fn meta_eq_missing_key_is_false() {
    assert!(!p(json!({"meta_eq": {"{a}.nope": 1}})).unwrap());
}

#[test]
fn meta_in() {
    assert!(p(json!({"meta_in": {"{a}.name": ["Pro", "Flash"]}})).unwrap());
    assert!(!p(json!({"meta_in": {"{a}.name": ["Pro"]}})).unwrap());
    assert!(!p(json!({"meta_in": {"{a}.nope": [1]}})).unwrap());
}

#[test]
fn tensors() {
    assert!(p(json!({"has_tensor": "blk.0.attn_qkv_gate.weight"})).unwrap());
    assert!(!p(json!({"has_tensor": "blk.0.attn_q.weight"})).unwrap());
    assert!(p(json!({"no_tensor": "blk.0.attn_q.weight"})).unwrap());
    fails_with(
        p(json!({"has_tensor": "blk.{i}.attn_q.weight"})),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn formats() {
    assert!(p(json!({"fmt": {"blk.0.attn_qkv_gate.weight": ["q8_0", "q4_k"]}})).unwrap());
    assert!(!p(json!({"fmt": {"blk.0.attn_qkv_gate.weight": ["f32"]}})).unwrap());
    assert!(
        p(json!({"fmt": {"token_embd.weight": ["f16"], "blk.0.ssm_beta_alpha.weight": ["f32"]}}))
            .unwrap()
    );
    assert!(!p(json!({"fmt": {"blk.9.x": ["f32"]}})).unwrap());
}

#[test]
fn combinators() {
    assert!(p(json!({"all": []})).unwrap());
    assert!(!p(json!({"any": []})).unwrap());
    assert!(
        p(json!({"all": [{"has_tensor": "token_embd.weight"}, {"not": {"has_tensor": "x"}}]}))
            .unwrap()
    );
    assert!(
        p(json!({"any": [{"has_tensor": "x"}, {"meta_eq": {"{a}.expert_count": 256}}]})).unwrap()
    );
    assert!(!p(json!({"not": {"all": []}})).unwrap());
}

#[test]
fn errors_propagate_through_combinators() {
    fails_with(
        p(json!({"any": [{"has_tensor": "{zz}"}]})),
        ErrorKind::Format,
        "",
    );
    fails_with(
        p(json!({"not": {"meta_eq": {"{b}.x": 1}}})),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn architecture_needed_for_a() {
    let pr: Pred = serde_json::from_value(json!({"meta_eq": {"{a}.x": 1}})).unwrap();
    fails_with(eval(&pr, &meta(&[]), &ti()), ErrorKind::Format, "");
}
