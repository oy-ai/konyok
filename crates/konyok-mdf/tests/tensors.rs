// SPDX-License-Identifier: Apache-2.0

//! M1-09: `tensors::index`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::GgmlType;
use konyok_loader::gguf::GgufValue;
use konyok_mdf::tensors::index;

#[test]
fn shapes_types_and_bytes() {
    let g = gguf(
        &[("general.architecture", GgufValue::Str("toy".into()))],
        &[
            ("a", &[4, 8], GgmlType::F32),
            ("b", &[2, 64], GgmlType::Q8_0),
            ("c", &[16], GgmlType::F16),
        ],
    );
    let ti = index(&g).unwrap();
    assert_eq!(ti.0.len(), 3);
    assert_eq!(ti.get("a").unwrap().ty, ty(&[4, 8], GgmlType::F32));
    assert_eq!(ti.get("a").unwrap().bytes, 128);
    assert_eq!(ti.get("b").unwrap().ty, ty(&[2, 64], GgmlType::Q8_0));
    assert_eq!(ti.get("b").unwrap().bytes, 2 * 2 * 34);
    assert_eq!(ti.get("c").unwrap().ty, ty(&[16], GgmlType::F16));
    assert_eq!(ti.get("c").unwrap().bytes, 32);
}

#[test]
fn the_toy_index() {
    let ti = index(&toy_gguf()).unwrap();
    let (_, want) = toy_header();
    assert_eq!(ti, want);
}

#[test]
fn empty_source() {
    let g = gguf(&[("general.architecture", GgufValue::Str("x".into()))], &[]);
    assert!(index(&g).unwrap().0.is_empty());
}

#[test]
fn three_dimensional_banks() {
    let g = gguf(
        &[],
        &[("blk.0.ffn_up_exps.weight", &[4, 16, 32], GgmlType::Q8_0)],
    );
    let ti = index(&g).unwrap();
    assert_eq!(
        ti.get("blk.0.ffn_up_exps.weight").unwrap().ty.shape,
        vec![4, 16, 32]
    );
}

#[test]
fn many_tensors() {
    let names: Vec<String> = (0..300).map(|k| format!("t{k}")).collect();
    let ts: Vec<(&str, &[usize], GgmlType)> = names
        .iter()
        .map(|n| (n.as_str(), &[2usize][..], GgmlType::F32))
        .collect();
    let ti = index(&gguf(&[], &ts)).unwrap();
    assert_eq!(ti.0.len(), 300);
    assert!(ti.contains("t299"));
}

#[test]
fn bf16() {
    let ti = index(&gguf(&[], &[("w", &[8], GgmlType::BF16)])).unwrap();
    assert_eq!(ti.get("w").unwrap().ty.ggml, GgmlType::BF16);
}

#[test]
fn scalar_like_tensors() {
    let ti = index(&gguf(&[], &[("s", &[1], GgmlType::F32)])).unwrap();
    assert_eq!(ti.get("s").unwrap().ty.shape, vec![1]);
    assert_eq!(ti.get("s").unwrap().bytes, 4);
}

#[test]
fn names_are_kept_verbatim() {
    let ti = index(&gguf(&[], &[("blk.0.ssm_a", &[4], GgmlType::F32)])).unwrap();
    assert!(ti.contains("blk.0.ssm_a"));
}
