// SPDX-License-Identifier: Apache-2.0

//! M1-06: `expr::eval` (on hand-built trees: independent of the lexer and parser).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::expr::eval;
use konyok_mdf::resolved::{Val, VarEnv};
use konyok_mdf::schema::{BinOp, BinOp::*, Expr, UnOp};

fn x(n: i64) -> Expr {
    Expr::Int(n)
}
fn fl(v: f64) -> Expr {
    Expr::Float(v)
}
fn var(n: &str) -> Expr {
    Expr::Var(n.into())
}
fn un(op: UnOp, a: Expr) -> Expr {
    Expr::Unary(op, Box::new(a))
}
fn bin(op: BinOp, a: Expr, b: Expr) -> Expr {
    Expr::Binary(op, Box::new(a), Box::new(b))
}
fn env() -> VarEnv {
    VarEnv::new(&[
        ("E", int(64)),
        ("eps", Val::Float(1e-6)),
        ("big", int(i64::MAX)),
        ("on", Val::Bool(true)),
        ("sec", list(&[11, 11, 10, 0])),
        ("name", Val::Str("silu".into())),
    ])
}
fn ev(e: Expr) -> Val {
    eval(&e, &env()).unwrap()
}

#[test]
fn integer_arithmetic() {
    assert_eq!(ev(bin(Add, bin(Mul, x(2), var("E")), x(1))), int(129));
    assert_eq!(ev(bin(Div, x(7), x(2))), int(3));
    assert_eq!(ev(bin(Div, x(-7), x(2))), int(-3));
    assert_eq!(ev(bin(Rem, x(-7), x(2))), int(-1));
    assert_eq!(ev(bin(Sub, x(3), x(5))), int(-2));
    assert_eq!(ev(un(UnOp::Neg, var("E"))), int(-64));
}

#[test]
fn float_promotion() {
    assert_eq!(ev(bin(Mul, x(2), fl(0.5))), Val::Float(1.0));
    assert_eq!(ev(bin(Div, var("E"), fl(4.0))), Val::Float(16.0));
    assert_eq!(ev(bin(Lt, var("eps"), x(1))), Val::Bool(true));
    assert_eq!(ev(bin(Eq, x(2), fl(2.0))), Val::Bool(true));
}

#[test]
fn overflow_and_division_by_zero_are_errors() {
    for e in [
        bin(Add, var("big"), x(1)),
        bin(Mul, var("big"), x(2)),
        un(UnOp::Neg, bin(Sub, un(UnOp::Neg, var("big")), x(1))),
        bin(Div, x(1), x(0)),
        bin(Rem, x(1), x(0)),
        bin(Div, fl(1.0), fl(0.0)),
        bin(Mul, fl(1e300), fl(1e300)),
    ] {
        fails_with(eval(&e, &env()), ErrorKind::Format, "");
    }
}

#[test]
fn comparisons_and_logic() {
    assert_eq!(
        ev(bin(And, bin(Ge, var("E"), x(1)), bin(Le, var("E"), x(64)))),
        Val::Bool(true)
    );
    assert_eq!(
        ev(bin(Ne, Expr::Str("a".into()), Expr::Str("b".into()))),
        Val::Bool(true)
    );
    assert_eq!(ev(bin(Eq, var("on"), Expr::Bool(true))), Val::Bool(true));
    assert_eq!(ev(un(UnOp::Not, var("on"))), Val::Bool(false));
    assert_eq!(ev(bin(Eq, var("sec"), var("sec"))), Val::Bool(true));
}

#[test]
fn short_circuit_hides_the_right_side() {
    assert_eq!(
        ev(bin(Or, Expr::Bool(true), var("undefined"))),
        Val::Bool(true)
    );
    assert_eq!(
        ev(bin(And, Expr::Bool(false), bin(Div, x(1), x(0)))),
        Val::Bool(false)
    );
    fails_with(
        eval(&bin(And, Expr::Bool(true), var("undefined")), &env()),
        ErrorKind::Format,
        "undefined",
    );
}

#[test]
fn type_errors() {
    for e in [
        bin(And, x(1), Expr::Bool(true)),
        bin(Add, var("on"), x(1)),
        bin(Lt, Expr::Str("a".into()), Expr::Str("b".into())),
        un(UnOp::Not, x(1)),
        un(UnOp::Neg, var("name")),
        bin(Add, var("sec"), x(1)),
    ] {
        fails_with(eval(&e, &env()), ErrorKind::Format, "");
    }
}

#[test]
fn names_indexing_and_fields() {
    assert_eq!(ev(var("name")), Val::Str("silu".into()));
    assert_eq!(ev(Expr::Index("sec".into(), Box::new(x(2)))), int(10));
    fails_with(eval(&var("nope"), &env()), ErrorKind::Format, "nope");
    fails_with(
        eval(&Expr::Index("sec".into(), Box::new(x(4))), &env()),
        ErrorKind::Format,
        "",
    );
    fails_with(
        eval(&Expr::Index("sec".into(), Box::new(x(-1))), &env()),
        ErrorKind::Format,
        "",
    );
    fails_with(
        eval(&Expr::Index("E".into(), Box::new(x(0))), &env()),
        ErrorKind::Format,
        "",
    );
    fails_with(
        eval(&Expr::Field("c".into(), "E".into()), &env()),
        ErrorKind::Format,
        "",
    );
}

#[test]
fn strings_stay_unexpanded() {
    assert_eq!(
        ev(Expr::Str("blk.{i}.x".into())),
        Val::Str("blk.{i}.x".into())
    );
}

#[test]
fn calls_go_through_call() {
    let e = Expr::Call("min".into(), vec![x(3), var("E")]);
    assert_eq!(ev(e), int(3));
}
