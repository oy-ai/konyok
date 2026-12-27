// SPDX-License-Identifier: Apache-2.0

//! M1-02: `yaml::scalar`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_mdf::node::Node;
use konyok_mdf::yaml::scalar;

fn plain(s: &str) -> Node {
    scalar(s, false)
}

#[test]
fn null_and_bools() {
    assert_eq!(plain("~"), Node::Null);
    assert_eq!(plain("null"), Node::Null);
    assert_eq!(plain("true"), Node::Bool(true));
    assert_eq!(plain("false"), Node::Bool(false));
    for s in ["True", "TRUE", "yes", "on", "no", "off", "Null", "NULL"] {
        assert_eq!(plain(s), Node::str(s), "{s}");
    }
}

#[test]
fn decimal_and_hex_ints() {
    assert_eq!(plain("0"), Node::Int(0));
    assert_eq!(plain("42"), Node::Int(42));
    assert_eq!(plain("-7"), Node::Int(-7));
    assert_eq!(plain("+7"), Node::Int(7));
    assert_eq!(plain("0x1F"), Node::Int(31));
    assert_eq!(plain("0xff"), Node::Int(255));
    assert_eq!(plain("9223372036854775807"), Node::Int(i64::MAX));
    assert_eq!(plain("-9223372036854775808"), Node::Int(i64::MIN));
}

#[test]
fn overflowing_ints_stay_strings() {
    assert_eq!(
        plain("9223372036854775808"),
        Node::str("9223372036854775808")
    );
    assert_eq!(plain("0x8000000000000000"), Node::str("0x8000000000000000"));
    assert_eq!(plain("-0x10"), Node::str("-0x10"));
    assert_eq!(plain("0x"), Node::str("0x"));
}

#[test]
fn finite_floats() {
    assert_eq!(plain("1.5"), Node::Float(1.5));
    assert_eq!(plain("-0.25"), Node::Float(-0.25));
    assert_eq!(plain("1.0e-12"), Node::Float(1.0e-12));
    assert_eq!(plain("1e6"), Node::Float(1e6));
    assert_eq!(plain("1."), Node::Float(1.0));
    assert_eq!(plain(".5"), Node::Float(0.5));
    assert_eq!(plain("2E+3"), Node::Float(2000.0));
}

#[test]
fn non_finite_floats_stay_strings() {
    for s in [
        "1e999", "-1e999", ".inf", "-.inf", ".nan", "nan", "inf", "NaN",
    ] {
        assert_eq!(plain(s), Node::str(s), "{s}");
    }
}

#[test]
fn other_plain_text_is_a_string() {
    for s in [
        "silu",
        "q8_0",
        "blk.{i}.attn_q.weight",
        "2*H*D",
        "",
        "1.2.3",
        "1e",
        "0b101",
        "12abc",
        "- 1",
    ] {
        assert_eq!(plain(s), Node::str(s), "{s:?}");
    }
}

#[test]
fn quoted_is_always_a_string() {
    for s in ["1", "true", "~", "null", "1.5", "0x10", ""] {
        assert_eq!(scalar(s, true), Node::str(s), "{s:?}");
    }
}

#[test]
fn leading_zeros_and_signs() {
    assert_eq!(plain("007"), Node::Int(7));
    assert_eq!(plain("-0"), Node::Int(0));
    assert_eq!(plain("+-1"), Node::str("+-1"));
    assert_eq!(plain("--1"), Node::str("--1"));
}
