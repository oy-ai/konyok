// SPDX-License-Identifier: Apache-2.0

//! `scale` with `fn = softplus`: the kernel matches `Brick::eval` and the known values.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

use konyok_ir::ty::HostVal;

/// A `scale` node: weight `s` of 64 values, `fn = softplus`, `factor` as `mul` when present.
fn weighted(factor: Option<f64>) -> N {
    let mut attrs = a(&[("fn", w("softplus"))]);
    if let Some(value) = factor {
        attrs.push(("mul".into(), f(value)));
    }
    let mut x = n("scale", attrs, &[1]);
    x.w = vec![("s", vec![64], seeded(64, 5, 3.0))];
    x
}

#[test]
fn equals_the_host_function() {
    for factor in [None, Some(0.5)] {
        let case = Case::new(vec![act(&[5, 64], 1)], vec![weighted(factor)]);
        check(&case, 1e-5);
    }
}

#[test]
#[allow(clippy::approx_constant)]
fn known_values() {
    let mut node = n("scale", a(&[("fn", w("softplus"))]), &[1]);
    node.w = vec![("s", vec![4], vec![0.0, 1.0, -1.0, 20.0])];
    let case = Case::new(
        vec![HostVal::F32 {
            shape: vec![1, 4],
            data: vec![1.0; 4],
        }],
        vec![node],
    );
    let mut built = build(&case);
    let hit = single_match(&built.g, 0);
    let kernel = accepting(&built.g, 0);
    run_kernel(&mut built, &case, kernel, &hit);
    let out = built.g.nodes[0].outs[0] as usize;
    let got = built.e.vals[out].as_ref().unwrap().to_host().unwrap();
    let HostVal::F32 { data, .. } = got else {
        panic!("scale: not an activation: {got:?}");
    };
    let want = [0.6931472f32, 1.3132617, 0.3132617, 20.0];
    assert_eq!(data.len(), want.len());
    for (position, (value, target)) in data.iter().zip(want).enumerate() {
        assert!(
            (value - target).abs() <= 1e-5,
            "[{position}] {value} vs softplus {target} (tol 1e-5)"
        );
    }
}
