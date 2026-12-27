// SPDX-License-Identifier: Apache-2.0

//! M1-05: `expr::parse`. Depends on M1-04 (`lex`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::expr::parse;
use konyok_mdf::schema::{BinOp::*, Expr, UnOp};

fn p(s: &str) -> Expr {
    parse(s, &LIM).unwrap()
}
fn v(n: &str) -> Box<Expr> {
    Box::new(Expr::Var(n.into()))
}
fn i(n: i64) -> Box<Expr> {
    Box::new(Expr::Int(n))
}
fn b(op: konyok_mdf::schema::BinOp, l: Box<Expr>, r: Box<Expr>) -> Box<Expr> {
    Box::new(Expr::Binary(op, l, r))
}

#[test]
fn precedence() {
    assert_eq!(p("a + b * c"), *b(Add, v("a"), b(Mul, v("b"), v("c"))));
    assert_eq!(p("a * b + c"), *b(Add, b(Mul, v("a"), v("b")), v("c")));
    assert_eq!(p("a || b && c"), *b(Or, v("a"), b(And, v("b"), v("c"))));
    assert_eq!(p("a + 1 == b"), *b(Eq, b(Add, v("a"), i(1)), v("b")));
    assert_eq!(
        p("a < b && c >= 2"),
        *b(And, b(Lt, v("a"), v("b")), b(Ge, v("c"), i(2)))
    );
}

#[test]
fn left_associative() {
    assert_eq!(p("a - b - c"), *b(Sub, b(Sub, v("a"), v("b")), v("c")));
    assert_eq!(p("a / b % c"), *b(Rem, b(Div, v("a"), v("b")), v("c")));
}

#[test]
fn unary_and_parens() {
    assert_eq!(p("-1"), Expr::Unary(UnOp::Neg, i(1)));
    assert_eq!(p("!a"), Expr::Unary(UnOp::Not, v("a")));
    assert_eq!(
        p("--a"),
        Expr::Unary(UnOp::Neg, Box::new(Expr::Unary(UnOp::Neg, v("a"))))
    );
    assert_eq!(p("(a + b) * c"), *b(Mul, b(Add, v("a"), v("b")), v("c")));
    assert_eq!(
        p("-a * b"),
        *b(Mul, Box::new(Expr::Unary(UnOp::Neg, v("a"))), v("b"))
    );
}

#[test]
fn atoms() {
    assert_eq!(p("1.5"), Expr::Float(1.5));
    assert_eq!(p("true"), Expr::Bool(true));
    assert_eq!(p("'x.{i}'"), Expr::Str("x.{i}".into()));
    assert_eq!(p("c.E"), Expr::Field("c".into(), "E".into()));
    assert_eq!(
        p("sec[i + 1]"),
        Expr::Index("sec".into(), b(Add, v("i"), i(1)))
    );
    assert_eq!(
        p("min(a, 2)"),
        Expr::Call("min".into(), vec![*v("a"), Expr::Int(2)])
    );
    assert_eq!(
        p("has('t')"),
        Expr::Call("has".into(), vec![Expr::Str("t".into())])
    );
    assert_eq!(p("len"), Expr::Var("len".into()));
}

#[test]
fn the_spec_examples_parse() {
    for s in [
        "2*ds*gk + di",
        "D == Dv",
        "rot % 2 == 0 && rot <= D",
        "kx >= 1 && kx <= nx",
        "fs > 0 && has('blk.{i}.ffn_up_shexp.weight')",
        "contains(ngl, i)",
        "i == last_le(kvl, i)",
        "(dc-1)*ch",
        "if(i == 0, 1, div_ceil(E, 2))",
    ] {
        parse(s, &LIM).unwrap_or_else(|e| panic!("{s}: {e}"));
    }
}

#[test]
fn syntax_errors() {
    for s in [
        "a +",
        "(a",
        "a)",
        "a b",
        "f(1)",
        "min()",
        "min(1,)",
        "a < b < c",
        "a == b == c",
        "x[1",
        "x[]",
        "1[2]",
        "a.",
        ".a",
        "a..b",
        "a.b.c",
        ",",
    ] {
        fails_with(parse(s, &LIM), ErrorKind::Format, "");
    }
}

#[test]
fn depth_limit() {
    let ok = format!("{}1", "-".repeat(15));
    assert!(parse(&ok, &LIM).is_ok(), "{ok}");
    let deep = format!("{}1", "-".repeat(16));
    fails_with(parse(&deep, &LIM), ErrorKind::Format, "");
    let parens = format!("{}1{}", "(".repeat(127), ")".repeat(127));
    fails_with(parse(&parens, &LIM), ErrorKind::Format, "");
    let sum = (0..17).map(|_| "a").collect::<Vec<_>>().join("+");
    fails_with(parse(&sum, &LIM), ErrorKind::Format, "");
}

#[test]
fn lexer_errors_propagate() {
    fails_with(parse("a = b", &LIM), ErrorKind::Format, "");
    fails_with(parse(&"a".repeat(300), &LIM), ErrorKind::Format, "");
}
