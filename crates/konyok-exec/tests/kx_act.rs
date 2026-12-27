// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-act): `glu` with every `fn` and with `merged: true` (one input `a[T,(K,)2W]`) =
//! `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_mdf::resolved::{AttrVal, Val};

#[test]
fn glu_fns() {
    for fun in ["geglu", "geglu_tanh"] {
        check(
            &Case::new(
                vec![act(&[4, 48], 1), act(&[4, 48], 2)],
                vec![n("glu", a(&[("fn", w(fun))]), &[1, 2])],
            ),
            1e-6,
        );
    }
}

#[test]
fn glu_merged() {
    for fun in ["swiglu", "geglu", "geglu_tanh"] {
        for shape in [&[4, 96][..], &[3, 2, 32]] {
            check(
                &Case::new(
                    vec![act(shape, 3)],
                    vec![n(
                        "glu",
                        a(&[("fn", w(fun)), ("merged", AttrVal::Val(Val::Bool(true)))]),
                        &[1],
                    )],
                ),
                1e-6,
            );
        }
    }
}

/// KX-act: the guard refuses a `fn` the kernel does not run (`act` `softplus`) and holds on the
/// ones it does.
#[test]
fn guard_refuses_unrun_fn() {
    let case = |fun: &str| {
        Case::new(
            vec![act(&[3, 32], 4)],
            vec![n("act", a(&[("fn", w(fun))]), &[1])],
        )
    };
    for fun in ["silu", "sigmoid"] {
        assert!(common::lift::matched(&case(fun), "k_act").3, "act {fun}");
    }
    assert!(
        !common::lift::matched(&case("softplus"), "k_act").3,
        "act softplus"
    );
}
