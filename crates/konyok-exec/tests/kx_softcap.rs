// SPDX-License-Identifier: Apache-2.0

//! DB2 (KX-softcap): `softcap` (`cap · tanh(x / cap)`) = `Brick::eval`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ops::NumericsProfile;

#[test]
fn caps_and_profiles() {
    for p in [NumericsProfile::F32, NumericsProfile::GgmlCpu] {
        for cap in [30.0, 0.5] {
            let mut c = Case::new(
                vec![act(&[3, 64], 1)],
                vec![n("softcap", a(&[("cap", f(cap))]), &[1])],
            );
            c.profile = p;
            check(&c, 1e-6);
        }
    }
}
