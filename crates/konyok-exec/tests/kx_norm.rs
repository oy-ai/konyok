// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-norm): `l2_norm` with `over` and `mode: add`, `rms_norm` with `over` = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ops::NumericsProfile;

fn l2(attrs: &[(&str, konyok_mdf::resolved::AttrVal)], shape: &[usize]) -> Case {
    Case::new(vec![act(shape, 5)], vec![n("l2_norm", a(attrs), &[1])])
}

#[test]
fn l2_norm_over() {
    check(&l2(&[("eps", f(1e-6)), ("over", i(16))], &[3, 4, 16]), 1e-6);
}

#[test]
fn l2_norm_mode_add() {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for (attrs, shape) in [
            (vec![("mode", w("add")), ("eps", f(1e-3))], &[3, 32][..]),
            (vec![("mode", w("add")), ("over", i(8))], &[2, 4, 8]),
            (vec![("mode", w("clamp"))], &[2, 32]),
        ] {
            let mut c = l2(&attrs, shape);
            c.profile = p;
            check(&c, 1e-6);
        }
    }
}

#[test]
fn rms_norm_over_lanes() {
    let mut x = n("rms_norm", a(&[("eps", f(1e-6)), ("over", i(8))]), &[1]);
    x.w = vec![("g", vec![8], seeded(8, 9, 1.0))];
    check(&Case::new(vec![act(&[3, 64], 6)], vec![x]), 1e-6);
}
