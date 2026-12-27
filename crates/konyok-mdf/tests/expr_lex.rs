// SPDX-License-Identifier: Apache-2.0

//! M1-04: `expr::lex`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::expr::lex;
use konyok_mdf::schema::Tok::{self, *};

fn ok(s: &str) -> Vec<Tok> {
    lex(s, &LIM).unwrap()
}

#[test]
fn numbers_names_and_bools() {
    assert_eq!(ok("42"), [Int(42)]);
    assert_eq!(ok("1.5"), [Float(1.5)]);
    assert_eq!(ok("1e-6"), [Float(1e-6)]);
    assert_eq!(ok("2.5E3"), [Float(2500.0)]);
    assert_eq!(ok("true false"), [Bool(true), Bool(false)]);
    assert_eq!(
        ok("n_embd _x x9"),
        [
            Ident("n_embd".into()),
            Ident("_x".into()),
            Ident("x9".into())
        ]
    );
}

#[test]
fn punctuation_longest_match_first() {
    assert_eq!(
        ok("a<=b>=c==d!=e<f>g"),
        [
            Ident("a".into()),
            Punct("<="),
            Ident("b".into()),
            Punct(">="),
            Ident("c".into()),
            Punct("=="),
            Ident("d".into()),
            Punct("!="),
            Ident("e".into()),
            Punct("<"),
            Ident("f".into()),
            Punct(">"),
            Ident("g".into())
        ]
    );
    assert_eq!(
        ok("!a||b&&c"),
        [
            Punct("!"),
            Ident("a".into()),
            Punct("||"),
            Ident("b".into()),
            Punct("&&"),
            Ident("c".into())
        ]
    );
    assert_eq!(
        ok("f(a[1], b.c) % 2"),
        [
            Ident("f".into()),
            Punct("("),
            Ident("a".into()),
            Punct("["),
            Int(1),
            Punct("]"),
            Punct(","),
            Ident("b".into()),
            Punct("."),
            Ident("c".into()),
            Punct(")"),
            Punct("%"),
            Int(2)
        ]
    );
}

#[test]
fn minus_is_a_token_not_a_sign() {
    assert_eq!(ok("-1"), [Punct("-"), Int(1)]);
    assert_eq!(
        ok("2*H*D - 1"),
        [
            Int(2),
            Punct("*"),
            Ident("H".into()),
            Punct("*"),
            Ident("D".into()),
            Punct("-"),
            Int(1)
        ]
    );
}

#[test]
fn quoted_templates() {
    assert_eq!(
        ok("has('blk.{i}.ffn_up_shexp.weight')"),
        [
            Ident("has".into()),
            Punct("("),
            Str("blk.{i}.ffn_up_shexp.weight".into()),
            Punct(")")
        ]
    );
    assert_eq!(ok("''"), [Str(String::new())]);
    fails_with(lex("'open", &LIM), ErrorKind::Format, "");
}

#[test]
fn bad_characters() {
    for s in [
        "a | b",
        "a & b",
        "a = b",
        "a ; b",
        "#",
        "a\nb",
        "$x",
        "a ? b : c",
        "\u{0}",
    ] {
        fails_with(lex(s, &LIM), ErrorKind::Format, "");
    }
}

#[test]
fn bad_numbers() {
    for s in ["99999999999999999999", "1.", ".5", "1e999", "1e", "0x10"] {
        fails_with(lex(s, &LIM), ErrorKind::Format, "");
    }
}

#[test]
fn empty_and_too_long() {
    fails_with(lex("", &LIM), ErrorKind::Format, "");
    fails_with(lex("   ", &LIM), ErrorKind::Format, "");
    let long = "a+".repeat(128) + "a";
    assert_eq!(long.len(), 257);
    fails_with(lex(&long, &LIM), ErrorKind::Format, "");
    let exact = "a+".repeat(127) + "aa";
    assert_eq!(exact.len(), 256);
    assert!(lex(&exact, &LIM).is_ok());
}

#[test]
fn whitespace_is_dropped() {
    assert_eq!(ok("  a\t+  1 "), [Ident("a".into()), Punct("+"), Int(1)]);
}
