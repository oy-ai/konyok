// SPDX-License-Identifier: Apache-2.0

//! M1-08: `template::expand`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::template::expand;

#[test]
fn substitutes_variables() {
    assert_eq!(
        expand("blk.{i}.attn_q.weight", &[("i", "3")]).unwrap(),
        "blk.3.attn_q.weight"
    );
    assert_eq!(
        expand("{a}.block_count", &[("a", "qwen35moe")]).unwrap(),
        "qwen35moe.block_count"
    );
    assert_eq!(
        expand("{s}.{i}.{k}", &[("s", "moe"), ("i", "0"), ("k", "7")]).unwrap(),
        "moe.0.7"
    );
    assert_eq!(
        expand("token_embd.weight", &[]).unwrap(),
        "token_embd.weight"
    );
}

#[test]
fn the_last_binding_wins() {
    assert_eq!(expand("{i}", &[("i", "1"), ("i", "2")]).unwrap(), "2");
}

#[test]
fn unknown_or_malformed_variables() {
    fails_with(expand("blk.{j}.x", &[("i", "0")]), ErrorKind::Format, "j");
    for t in ["blk.{i.x", "blk.i}.x", "blk.{}.x", "blk.{{i}}.x", "{"] {
        fails_with(expand(t, &[("i", "0")]), ErrorKind::Format, "");
    }
}

#[test]
fn result_character_set() {
    for t in ["a b", "a/b", "../etc/passwd", "a\u{0}b", "a\nb", "é", "a:b"] {
        fails_with(expand(t, &[]), ErrorKind::Format, "");
    }
    fails_with(expand("x.{v}", &[("v", "a/b")]), ErrorKind::Format, "");
    assert_eq!(expand("A-z_0.9", &[]).unwrap(), "A-z_0.9");
}

#[test]
fn length_bounds() {
    fails_with(expand("", &[]), ErrorKind::Format, "");
    let max = "a".repeat(256);
    assert_eq!(expand(&max, &[]).unwrap(), max);
    fails_with(expand(&"a".repeat(257), &[]), ErrorKind::Format, "");
    let v = "b".repeat(250);
    fails_with(expand("prefix.{v}", &[("v", &v)]), ErrorKind::Format, "");
}

#[test]
fn errors_escape_hostile_names() {
    let e = fails(expand("a\u{1b}[31mred", &[]));
    assert!(!e.to_string().contains('\u{1b}'), "{e:?}");
}

#[test]
fn many_variables() {
    let vars: Vec<(String, String)> = (0..50).map(|k| (format!("v{k}"), k.to_string())).collect();
    let refs: Vec<(&str, &str)> = vars.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    assert_eq!(expand("{v0}.{v49}", &refs).unwrap(), "0.49");
}

#[test]
fn empty_value_is_allowed_inside_text() {
    assert_eq!(expand("x{s}y", &[("s", "")]).unwrap(), "xy");
}
