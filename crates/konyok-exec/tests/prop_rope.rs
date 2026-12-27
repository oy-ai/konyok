// SPDX-License-Identifier: Apache-2.0

//! konyok-m2b GM2: `f/prop_rope.rs::Rope::apply` = NeoX over the first `n_rot` dims with angle
//! `pos · θ^(−2i/n_rot) / ff[i]` (f64, then f32); the dims past `n_rot` unchanged.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use burn::tensor::{Tensor, TensorData};
use common::*;
use konyok_exec::f::prop_rope::Rope;

fn want(
    x: &[f32],
    [h, s, d]: [usize; 3],
    n_rot: usize,
    theta: f32,
    ff: Option<&[f32]>,
    pos0: usize,
) -> Vec<f32> {
    let half = n_rot / 2;
    let mut y = x.to_vec();
    for hh in 0..h {
        for t in 0..s {
            let row = (hh * s + t) * d;
            for i in 0..half {
                let inv = f64::from(theta).powf(-2.0 * i as f64 / n_rot as f64);
                let a = (pos0 + t) as f64 * inv / ff.map_or(1.0, |f| f64::from(f[i]));
                let (c, sn) = (a.cos() as f32, a.sin() as f32);
                let (x0, x1) = (x[row + i], x[row + half + i]);
                y[row + i] = x0 * c - x1 * sn;
                y[row + half + i] = x0 * sn + x1 * c;
            }
        }
    }
    y
}

#[test]
fn apply_matches_the_formula() {
    let (device, _) = dev();
    let (h, s, d) = (2, 3, 32);
    let x = seeded(h * s * d, 1, 1.0);
    for (n_rot, ff) in [
        (32, None),
        (16, Some(vec![1.0, 1.5, 2.0, 1e30, 3.0, 1.0, 0.5, 4.0])),
    ] {
        let r = Rope::new(n_rot, 1e6, ff.clone());
        let xt = Tensor::<4>::from_data(TensorData::new(x.clone(), [1, h, s, d]), &device);
        let got = konyok_ops::tensor::to_host(r.apply(xt, 7)).unwrap();
        let w = want(&x, [h, s, d], n_rot, 1e6, ff.as_deref(), 7);
        for (k, (a, b)) in got.iter().zip(&w).enumerate() {
            assert!((a - b).abs() <= 1e-5, "n_rot {n_rot} [{k}] {a} vs {b}");
        }
    }
}
