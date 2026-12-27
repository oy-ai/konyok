// SPDX-License-Identifier: Apache-2.0

//! K04: `act`, `glu`, `gate` = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ops::NumericsProfile;

#[test]
fn act_silu_and_sigmoid() {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for fun in ["silu", "sigmoid"] {
            let mut c = Case::new(
                vec![act(&[3, 32], 1)],
                vec![n("act", a(&[("fn", w(fun))]), &[1])],
            );
            c.profile = p;
            check(&c, 1e-6);
        }
    }
}

#[test]
fn glu_swiglu() {
    check(
        &Case::new(
            vec![act(&[4, 48], 1), act(&[4, 48], 2)],
            vec![n("glu", a(&[("fn", w("swiglu"))]), &[1, 2])],
        ),
        1e-6,
    );
}

#[test]
fn gate_sigmoid_and_silu() {
    for fun in ["sigmoid", "silu"] {
        check(
            &Case::new(
                vec![act(&[2, 4, 16], 3), act(&[2, 4, 16], 4)],
                vec![n("gate", a(&[("fn", w(fun))]), &[1, 2])],
            ),
            1e-6,
        );
    }
}

/// TDK: gemma4's GeGLU (`geglu`, `geglu_tanh`), two inputs, rows and `[T, K, W]` experts.
#[test]
fn glu_geglu() {
    for fun in ["geglu", "geglu_tanh"] {
        for shape in [&[4usize, 48][..], &[3, 2, 16][..]] {
            check(
                &Case::new(
                    vec![act(shape, 5), act(shape, 6)],
                    vec![n("glu", a(&[("fn", w(fun))]), &[1, 2])],
                ),
                1e-6,
            );
        }
    }
}

/// TDK: `merged: true` (gemma4 `ffn_gate_up_exps`): one input `[.., 2W]`, the first half activated.
#[test]
fn glu_merged() {
    let yes = konyok_mdf::resolved::AttrVal::Val(konyok_mdf::resolved::Val::Bool(true));
    for fun in ["swiglu", "geglu_tanh"] {
        for shape in [&[4usize, 48][..], &[3, 2, 32][..]] {
            check(
                &Case::new(
                    vec![act(shape, 7)],
                    vec![n(
                        "glu",
                        a(&[("fn", w(fun)), ("merged", yes.clone())]),
                        &[1],
                    )],
                ),
                1e-6,
            );
        }
    }
}

/// V12-09 (3v): `act` `gelu` (erf) and `gelu_tanh` (the vision towers' MLP), and the guard
/// takes them.
#[test]
fn act_gelu_and_gelu_tanh() {
    for fun in ["gelu", "gelu_tanh"] {
        let c = Case::new(
            vec![act(&[3, 32], 8)],
            vec![n("act", a(&[("fn", w(fun))]), &[1])],
        );
        assert!(common::lift::matched(&c, "k_act").3, "guard: act {fun}");
        check(&c, 1e-6);
    }
}
