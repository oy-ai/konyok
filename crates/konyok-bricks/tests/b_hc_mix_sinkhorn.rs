// SPDX-License-Identifier: Apache-2.0

//! B17b `hc_mix` kind sinkhorn against the engine's `mixes` (deepseek41 model.rs, `build_hc_mixes`),
//! restated here: rms_norm of the flattened streams, `fn`, affine, sigmoid gates, softmax rows, Sinkhorn.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[allow(clippy::too_many_arguments)]
fn oracle(
    x: &[f32],
    t: usize,
    l: usize,
    e: usize,
    f: &[f32],
    base: &[f32],
    sc: &[f32],
    iters: usize,
    eps: f32,
    ne: f32,
) -> Vec<f32> {
    let (d, nm) = (l * e, (2 + l) * l);
    let sg = |v: f32| 1.0 / (1.0 + (-v).exp());
    let mut out = Vec::new();
    for r in 0..t {
        let xs = &x[r * d..(r + 1) * d];
        let inv = 1.0 / (xs.iter().map(|v| v * v).sum::<f32>() / d as f32 + ne).sqrt();
        let m: Vec<f32> = (0..nm)
            .map(|j| {
                f[j * d..(j + 1) * d]
                    .iter()
                    .zip(xs)
                    .map(|(a, b)| a * b * inv)
                    .sum()
            })
            .collect();
        out.extend((0..l).map(|h| sg(m[h] * sc[0] + base[h]) + eps));
        out.extend((0..l).map(|h| sg(m[l + h] * sc[1] + base[l + h]) * 2.0));
        let mut c = vec![0f32; l * l];
        for s in 0..l {
            let v: Vec<f32> = (0..l)
                .map(|dd| m[2 * l + dd + l * s] * sc[2] + base[2 * l + dd + l * s])
                .collect();
            let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = v.iter().map(|a| (a - mx).exp()).collect();
            let sum: f32 = ex.iter().sum();
            for dd in 0..l {
                c[dd + l * s] = ex[dd] / sum + eps;
            }
        }
        let cols = |c: &mut [f32]| {
            for dd in 0..l {
                let z = eps + (0..l).map(|s| c[dd + l * s]).sum::<f32>();
                (0..l).for_each(|s| c[dd + l * s] /= z);
            }
        };
        let rows = |c: &mut [f32]| {
            for s in 0..l {
                let z = eps + (0..l).map(|dd| c[dd + l * s]).sum::<f32>();
                (0..l).for_each(|dd| c[dd + l * s] /= z);
            }
        };
        cols(&mut c);
        for _ in 1..iters {
            rows(&mut c);
            cols(&mut c);
        }
        out.extend(c);
    }
    out
}

#[test]
fn sinkhorn_matches_reference() {
    let (t, l, e) = (3, 4, 8);
    let x = rnd(t * l * e, 10);
    let f: Vec<f32> = rnd(24 * 32, 11).iter().map(|v| v * 0.5).collect();
    let (base, sc) = (rnd(24, 12), vec![0.8, 1.1, 0.9]);
    for iters in [1, 3, 20] {
        let attrs = format!("kind=sinkhorn iters={iters} eps=1e-6 norm_eps=1e-6");
        let got = run(
            "hc_mix",
            &attrs,
            &[fv(&[t, l, e], x.clone())],
            &[
                Some(&Wt::f32(&[24, 32], &f)),
                Some(&Wt::f32(&[24], &base)),
                Some(&Wt::f32(&[3], &sc)),
            ],
        );
        let (shape, g) = f32_of(&got[0]);
        assert_eq!(shape, [t, 24]);
        close(
            g,
            &oracle(&x, t, l, e, &f, &base, &sc, iters, 1e-6, 1e-6),
            1e-4,
        );
    }
}
