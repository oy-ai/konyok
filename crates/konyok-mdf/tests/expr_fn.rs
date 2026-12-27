// SPDX-License-Identifier: Apache-2.0

//! M1-07: `expr::call`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_core::ErrorKind;
use konyok_mdf::expr::call;
use konyok_mdf::resolved::{Val, VarEnv};

fn env() -> VarEnv {
    let mut e = VarEnv::new(&[("i", int(3))]);
    e.tensors = tindex(&[(
        "blk.3.ffn_up_shexp.weight",
        &[4, 4],
        konyok_core::GgmlType::F32,
    )]);
    e
}
fn c(f: &str, args: &[Val]) -> Val {
    call(f, args, &env()).unwrap()
}

#[test]
fn min_max() {
    assert_eq!(c("min", &[int(3), int(1), int(2)]), int(1));
    assert_eq!(c("max", &[int(3), int(7)]), int(7));
    assert_eq!(c("max", &[int(3), Val::Float(3.5)]), Val::Float(3.5));
    assert_eq!(c("min", &[int(4)]), int(4));
    fails_with(call("min", &[], &env()), ErrorKind::Format, "min");
    fails_with(
        call("max", &[int(1), Val::Bool(true)], &env()),
        ErrorKind::Format,
        "max",
    );
}

#[test]
fn div_ceil() {
    assert_eq!(c("div_ceil", &[int(7), int(2)]), int(4));
    assert_eq!(c("div_ceil", &[int(8), int(2)]), int(4));
    assert_eq!(c("div_ceil", &[int(0), int(5)]), int(0));
    fails_with(
        call("div_ceil", &[int(1), int(0)], &env()),
        ErrorKind::Format,
        "div_ceil",
    );
    fails_with(
        call("div_ceil", &[int(-1), int(2)], &env()),
        ErrorKind::Format,
        "div_ceil",
    );
    assert_eq!(
        c("div_ceil", &[int(i64::MAX), int(2)]),
        int(i64::MAX / 2 + 1)
    );
}

#[test]
fn len_and_if() {
    assert_eq!(c("len", &[list(&[1, 2, 3])]), int(3));
    assert_eq!(c("len", &[Val::Str("abcd".into())]), int(4));
    assert_eq!(c("if", &[Val::Bool(true), int(1), int(2)]), int(1));
    assert_eq!(
        c("if", &[Val::Bool(false), int(1), Val::Str("x".into())]),
        Val::Str("x".into())
    );
    fails_with(
        call("if", &[int(1), int(1), int(2)], &env()),
        ErrorKind::Format,
        "if",
    );
    fails_with(call("len", &[int(1)], &env()), ErrorKind::Format, "len");
}

#[test]
fn has_expands_the_template() {
    assert_eq!(
        c("has", &[Val::Str("blk.{i}.ffn_up_shexp.weight".into())]),
        Val::Bool(true)
    );
    assert_eq!(
        c("has", &[Val::Str("blk.{i}.nope".into())]),
        Val::Bool(false)
    );
    fails_with(
        call("has", &[Val::Str("blk.{zz}.x".into())], &env()),
        ErrorKind::Format,
        "zz",
    );
    fails_with(call("has", &[int(1)], &env()), ErrorKind::Format, "has");
}

/// CFIX2 (5): `has_key` (a plain environment has no metadata: false; argument kinds checked).
#[test]
fn has_key_checks_its_argument() {
    assert_eq!(c("has_key", &[Val::Str("{i}.x".into())]), Val::Bool(false));
    fails_with(
        call("has_key", &[int(1)], &env()),
        ErrorKind::Format,
        "has_key",
    );
    fails_with(
        call("has_key", &[Val::Str("{zz}".into())], &env()),
        ErrorKind::Format,
        "zz",
    );
}

#[test]
fn contains() {
    assert_eq!(c("contains", &[list(&[1, 5, 9]), int(5)]), Val::Bool(true));
    assert_eq!(c("contains", &[list(&[1, 5, 9]), int(4)]), Val::Bool(false));
    assert_eq!(
        c("contains", &[list(&[1, 5, 9]), Val::Float(5.0)]),
        Val::Bool(true)
    );
    fails_with(
        call("contains", &[int(1), int(1)], &env()),
        ErrorKind::Format,
        "contains",
    );
}

#[test]
fn last_le() {
    assert_eq!(c("last_le", &[list(&[0, 4, 8]), int(6)]), int(4));
    assert_eq!(c("last_le", &[list(&[8, 0, 4]), int(8)]), int(8));
    fails_with(
        call("last_le", &[list(&[4, 8]), int(2)], &env()),
        ErrorKind::Format,
        "last_le",
    );
    fails_with(
        call("last_le", &[list(&[]), int(2)], &env()),
        ErrorKind::Format,
        "last_le",
    );
}

#[test]
fn unknown_function_and_arity() {
    fails_with(call("sqrt", &[int(4)], &env()), ErrorKind::Format, "sqrt");
    fails_with(
        call("div_ceil", &[int(4)], &env()),
        ErrorKind::Format,
        "div_ceil",
    );
    fails_with(
        call("if", &[Val::Bool(true), int(1)], &env()),
        ErrorKind::Format,
        "if",
    );
    fails_with(
        call("contains", &[list(&[1])], &env()),
        ErrorKind::Format,
        "contains",
    );
}

#[test]
fn hostile_sizes_do_not_panic() {
    let big = Val::List((0..100_000).map(int).collect());
    assert_eq!(c("len", std::slice::from_ref(&big)), int(100_000));
    assert_eq!(c("last_le", &[big, int(i64::MAX)]), int(99_999));
}

#[test]
fn slice_takes_a_range() {
    let l = list(&[5, 6, 7, 8]);
    assert_eq!(c("slice", &[l.clone(), int(1), int(3)]), list(&[6, 7]));
    assert_eq!(c("slice", &[l.clone(), int(4), int(4)]), list(&[]));
    for bad in [[int(3), int(2)], [int(-1), int(2)], [int(0), int(5)]] {
        let args = [l.clone(), bad[0].clone(), bad[1].clone()];
        fails_with(call("slice", &args, &env()), ErrorKind::Format, "slice");
    }
    fails_with(
        call("slice", &[int(1), int(0), int(0)], &env()),
        ErrorKind::Format,
        "slice",
    );
    let big = Val::List((0..100_000).map(int).collect());
    fails_with(
        call("slice", &[big.clone(), int(0), int(i64::MAX)], &env()),
        ErrorKind::Format,
        "slice",
    );
    assert_eq!(
        c("slice", &[big, int(99_998), int(100_000)]),
        list(&[99_998, 99_999])
    );
}

/// konyok-modeldef §6.6 M2b Q3: an hparam that is one value or one per layer (gemma4
/// `head_count_kv`) is read with `at(x, i)`.
#[test]
fn at_takes_a_scalar_or_an_element() {
    assert_eq!(c("at", &[list(&[8, 2]), int(1)]), int(2));
    assert_eq!(c("at", &[int(4), int(1)]), int(4));
    assert_eq!(c("at", &[Val::Float(0.5), int(9)]), Val::Float(0.5));
    for bad in [
        [list(&[8, 2]), int(2)],
        [list(&[8, 2]), int(-1)],
        [int(4), Val::Float(1.0)],
        [Val::Str("x".into()), int(0)],
    ] {
        fails_with(call("at", &bad, &env()), ErrorKind::Format, "at");
    }
}
