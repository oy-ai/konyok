// SPDX-License-Identifier: Apache-2.0

//! U01: `pow(x, y)` in `expr::call` (konyok-m2b DB1).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::expr::call;
use konyok_mdf::resolved::{Val, VarEnv};

fn pow(x: Val, y: Val) -> konyok_core::Result<Val> {
    call("pow", &[x, y], &VarEnv::new(&[]))
}
fn ok(x: Val, y: Val) -> f64 {
    match pow(x, y).unwrap() {
        Val::Float(v) => v,
        other => panic!("pow must return a Float, got {other:?}"),
    }
}

#[test]
fn numbers_give_a_float() {
    assert_eq!(ok(int(2), int(10)), 1024.0);
    assert_eq!(ok(Val::Float(2.0), Val::Float(-1.0)), 0.5);
    assert_eq!(ok(int(-2), int(3)), -8.0);
    assert_eq!(ok(int(5), int(0)), 1.0);
    assert_eq!(ok(Val::Float(1e4), Val::Float(0.25)), 10.0);
}

#[test]
fn half_powers_are_sqrt_exact() {
    for x in [2.0_f64, 3.0, 64.0, 1e-6, 12345.678] {
        assert_eq!(
            ok(Val::Float(x), Val::Float(0.5)).to_bits(),
            x.sqrt().to_bits()
        );
        assert_eq!(
            ok(Val::Float(x), Val::Float(-0.5)).to_bits(),
            (1.0 / x.sqrt()).to_bits()
        );
    }
    assert_eq!(ok(int(256), Val::Float(-0.5)), 1.0 / 16.0);
}

#[test]
fn refusals() {
    fails_with(pow(int(-2), Val::Float(0.5)), ErrorKind::Format, "pow");
    fails_with(
        pow(Val::Float(-8.0), Val::Float(1.0 / 3.0)),
        ErrorKind::Format,
        "pow",
    );
    fails_with(pow(int(0), int(-1)), ErrorKind::Format, "pow");
    fails_with(pow(Val::Float(10.0), int(400)), ErrorKind::Format, "pow");
    fails_with(pow(Val::Bool(true), int(2)), ErrorKind::Format, "pow");
    fails_with(pow(int(2), Val::Str("x".into())), ErrorKind::Format, "pow");
    fails_with(
        call("pow", &[int(2)], &VarEnv::new(&[])),
        ErrorKind::Format,
        "pow",
    );
}

#[test]
fn pow_parses_and_evaluates() {
    let env = VarEnv::new(&[("head_dim", int(64))]);
    let v = konyok_mdf::expr::eval_str("pow(head_dim, -0.5)", &env, &LIM).unwrap();
    assert_eq!(v, Val::Float(0.125));
}
