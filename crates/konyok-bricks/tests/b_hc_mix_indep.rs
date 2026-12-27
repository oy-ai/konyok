// SPDX-License-Identifier: Apache-2.0

//! B17c `hc_mix` kind indep against hy4's `hc_pre` gates (model.rs): pre = sigmoid(m*scale0 + base) + eps,
//! post = mag * sigmoid(m*scale1 + base) + eps, from the rms-normed flattened streams.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn indep_matches_reference() {
    let (t, l, e) = (3, 4, 8);
    let d = l * e;
    let x = rnd(t * d, 20);
    let f: Vec<f32> = rnd(2 * l * d, 21).iter().map(|v| v * 0.5).collect();
    let (base, sc) = (rnd(2 * l, 22), vec![0.7, 1.2]);
    let (eps, mag) = (1e-6f32, 2.0f32);
    let sg = |v: f32| 1.0 / (1.0 + (-v).exp());
    let mut want = Vec::new();
    for r in 0..t {
        let xs = &x[r * d..(r + 1) * d];
        let inv = 1.0 / (xs.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
        let m: Vec<f32> = (0..2 * l)
            .map(|j| {
                f[j * d..(j + 1) * d]
                    .iter()
                    .zip(xs)
                    .map(|(a, b)| a * b * inv)
                    .sum()
            })
            .collect();
        want.extend((0..l).map(|h| sg(m[h] * sc[0] + base[h]) + eps));
        want.extend((0..l).map(|h| mag * sg(m[l + h] * sc[1] + base[l + h]) + eps));
    }
    let got = run(
        "hc_mix",
        "kind=indep mag=2 eps=1e-6 norm_eps=1e-6",
        &[fv(&[t, l, e], x)],
        &[
            Some(&Wt::f32(&[8, 32], &f)),
            Some(&Wt::f32(&[8], &base)),
            Some(&Wt::f32(&[2], &sc)),
        ],
    );
    let (shape, g) = f32_of(&got[0]);
    assert_eq!(shape, [t, 2 * l]);
    close(g, &want, 1e-4);
}
