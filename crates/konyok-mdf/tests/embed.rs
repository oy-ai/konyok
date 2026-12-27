// SPDX-License-Identifier: Apache-2.0

//! M1-27 (`read_*`) and M1-28 (`put_*`): the GGUF embedding keys.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_loader::source::sha256_hex;
use konyok_loader::{MetaValue, Metadata};
use konyok_mdf::embed::{KEY, KEY_OPSET, KEY_REV, KEY_SHA256, KEY_VERSION, put, read};

fn embedded(yaml: &str, version: u64, opset: u64, rev: u64, sha: &str) -> Metadata {
    meta(&[
        ("general.architecture", s("x")),
        (KEY, s(yaml)),
        (KEY_VERSION, u(version)),
        (KEY_OPSET, u(opset)),
        (KEY_REV, u(rev)),
        (KEY_SHA256, s(sha)),
    ])
}

#[test]
fn read_absent_is_none() {
    assert_eq!(
        read(&meta(&[("general.architecture", s("x"))]), &LIM).unwrap(),
        None
    );
}

#[test]
fn read_valid() {
    let e = read(
        &embedded(TOY_YAML, 1, 1, 7, &sha256_hex(TOY_YAML.as_bytes())),
        &LIM,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        (e.yaml.as_str(), e.version, e.opset, e.rev),
        (TOY_YAML, 1, 1, 7)
    );
    assert_eq!(e.sha256, sha256_hex(TOY_YAML.as_bytes()));
}

#[test]
fn read_newer_versions_need_a_newer_engine() {
    let sha = sha256_hex(TOY_YAML.as_bytes());
    fails_with(
        read(&embedded(TOY_YAML, 2, 1, 1, &sha), &LIM),
        ErrorKind::Unsupported,
        "newer",
    );
    fails_with(
        read(&embedded(TOY_YAML, 1, 2, 1, &sha), &LIM),
        ErrorKind::Unsupported,
        "newer",
    );
}

#[test]
fn read_sha_mismatch() {
    fails_with(
        read(&embedded(TOY_YAML, 1, 1, 1, &"0".repeat(64)), &LIM),
        ErrorKind::Format,
        "sha256",
    );
}

#[test]
fn read_missing_or_mistyped_keys() {
    let sha = sha256_hex(TOY_YAML.as_bytes());
    for drop in [KEY_VERSION, KEY_OPSET, KEY_REV, KEY_SHA256] {
        let mut m = embedded(TOY_YAML, 1, 1, 1, &sha);
        m.0.remove(drop);
        fails_with(read(&m, &LIM), ErrorKind::Format, drop);
    }
    let mut m = embedded(TOY_YAML, 1, 1, 1, &sha);
    m.0.insert(KEY.into(), MetaValue::UInt(3));
    fails_with(read(&m, &LIM), ErrorKind::Format, KEY);
    let mut m = embedded(TOY_YAML, 1, 1, 1, &sha);
    m.0.insert(KEY_REV.into(), MetaValue::UInt(1 << 40));
    fails_with(read(&m, &LIM), ErrorKind::Format, KEY_REV);
    let mut m = embedded(TOY_YAML, 1, 1, 1, &sha);
    m.0.insert(KEY_VERSION.into(), MetaValue::Int(-1));
    fails_with(read(&m, &LIM), ErrorKind::Format, KEY_VERSION);
}

#[test]
fn read_size_limit() {
    let big = "a".repeat(LIM.max_bytes + 1);
    fails_with(
        read(&embedded(&big, 1, 1, 1, &sha256_hex(big.as_bytes())), &LIM),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn put_writes_all_keys() {
    let mut m = meta(&[("general.architecture", s("x")), (KEY_REV, u(1))]);
    put(&mut m, TOY_YAML, 5).unwrap();
    assert_eq!(m.get(KEY), Some(&s(TOY_YAML)));
    assert_eq!(m.get(KEY_VERSION), Some(&u(1)));
    assert_eq!(m.get(KEY_OPSET), Some(&u(1)));
    assert_eq!(m.get(KEY_REV), Some(&u(5)));
    assert_eq!(
        m.get(KEY_SHA256),
        Some(&s(&sha256_hex(TOY_YAML.as_bytes())))
    );
}

#[test]
fn put_then_read_round_trips() {
    let mut m = meta(&[]);
    put(&mut m, TOY_YAML, 3).unwrap();
    let e = read(&m, &LIM).unwrap().unwrap();
    assert_eq!((e.yaml.as_str(), e.rev), (TOY_YAML, 3));
}

#[test]
fn put_refuses_empty_or_huge() {
    let mut m = meta(&[]);
    fails_with(put(&mut m, "", 1), ErrorKind::InvalidInput, "");
    fails_with(
        put(&mut m, &"a".repeat(LIM.max_bytes + 1), 1),
        ErrorKind::InvalidInput,
        "",
    );
    assert!(m.0.is_empty(), "meta unchanged on error");
}
