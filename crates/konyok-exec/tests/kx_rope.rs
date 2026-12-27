// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-rope): `rope` with `freqs: true` (weight `freqs[n_rot/2]` divides each pair's angle) =
//! `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_mdf::resolved::{AttrVal, Val};
use konyok_ops::NumericsProfile;

#[test]
fn freqs_kinds_and_profiles() {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for (kind, n_rot) in [("neox", 32), ("neox", 16), ("normal", 32)] {
            let mut x = n(
                "rope",
                a(&[
                    ("kind", w(kind)),
                    ("n_rot", i(n_rot)),
                    ("theta", f(1e6)),
                    ("freqs", AttrVal::Val(Val::Bool(true))),
                ]),
                &[1],
            );
            let half = n_rot as usize / 2;
            let ff = (0..half).map(|j| 1.0 + j as f32 * 0.5).collect();
            x.w = vec![("freqs", vec![half as u64], ff)];
            let mut c = Case::new(vec![act(&[5, 2, 32], 1)], vec![x]);
            c.profile = p;
            check(&c, 1e-5);
        }
    }
}
