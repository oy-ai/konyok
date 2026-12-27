// SPDX-License-Identifier: Apache-2.0

//! K03: `rms_norm`, `l2_norm`, `layer_norm` = `Brick::eval` (F32 and GgmlCpu profiles).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ops::NumericsProfile;

fn rms(w: usize, over: Option<usize>) -> N {
    let g = over.unwrap_or(w);
    let mut attrs = vec![("eps", f(1e-6))];
    if let Some(o) = over {
        attrs.push(("over", i(o as i64)));
    }
    let mut x = n("rms_norm", a(&attrs), &[1]);
    x.w = vec![("g", vec![g as u64], seeded(g, 9, 1.0))];
    x
}

#[test]
fn rms_norm_rows() {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        let mut c = Case::new(vec![act(&[4, 64], 1)], vec![rms(64, None)]);
        c.profile = p;
        check(&c, 1e-6);
    }
}

#[test]
fn rms_norm_over_heads() {
    check(
        &Case::new(vec![act(&[3, 4, 16], 2)], vec![rms(64, Some(16))]),
        1e-6,
    );
}

#[test]
fn l2_norm_rows() {
    check(
        &Case::new(
            vec![act(&[3, 32], 3)],
            vec![n("l2_norm", a(&[("eps", f(1e-6))]), &[1])],
        ),
        1e-6,
    );
}

/// V12-24: `layer_norm` (weight and bias; the fused kernel on cube devices) = `Brick::eval`.
#[test]
fn layer_norm_rows() {
    let mut x = n("layer_norm", a(&[("eps", f(1e-5))]), &[1]);
    x.w = vec![
        ("g", vec![64], seeded(64, 9, 1.0)),
        ("b", vec![64], seeded(64, 10, 0.5)),
    ];
    check(&Case::new(vec![act(&[4, 64], 4)], vec![x]), 1e-5);
}
