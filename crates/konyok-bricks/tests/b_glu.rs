// SPDX-License-Identifier: Apache-2.0

//! B07 `glu`: references `konyok_ops::reference::{swiglu, geglu_erf, geglu_tanh}` (inputs: the
//! activated half, then the linear half).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::reference as r;

#[test]
fn glu_infer_accepts() {
    ok("glu", "fn=swiglu | a T,8; a T,8 | a T,8 | ");
    ok("glu", "fn=geglu_tanh | a T,2,4; a T,2,4 | a T,2,4 | ");
    ok("glu", "fn=swiglu clamp=10 | a T,8; a T,8 | a T,8 | ");
    ok("glu", "fn=swiglu clamp=0 | a T,8; a T,8 | a T,8 | ");
    ok("glu", "fn=swiglu clamp=7.5 merged=true | a T,16 | a T,8 | ");
}

#[test]
fn glu_infer_rejects() {
    for (a, i) in [
        ("", "a T,8; a T,8"),
        ("fn=reglu", "a T,8; a T,8"),
        ("fn=swiglu limit=7", "a T,8; a T,8"),
        ("fn=swiglu", "a T,8; a T,6"),
        ("fn=swiglu", "a T,8; a T,2,4"),
        ("fn=swiglu", "a T,8"),
        ("fn=swiglu", "ids T; ids T"),
        ("fn=geglu clamp=10", "a T,8; a T,8"),
        ("fn=geglu_tanh clamp=0", "a T,8; a T,8"),
        ("fn=swiglu clamp=x", "a T,8; a T,8"),
        ("fn=swiglu clamp=true", "a T,8; a T,8"),
    ] {
        no("glu", a, i);
    }
}

#[test]
fn glu_eval_matches_reference() {
    let (g, u) = (rnd(24, 24), rnd(24, 25));
    type Glu = fn(&[f32], &[f32], &mut [f32]) -> konyok_core::Result<()>;
    let fns: [(&str, Glu); 3] = [
        ("swiglu", r::swiglu),
        ("geglu", r::geglu_erf),
        ("geglu_tanh", r::geglu_tanh),
    ];
    for (f, glu) in fns {
        let mut want = vec![0.0; 24];
        glu(&g, &u, &mut want).unwrap();
        let out = run(
            "glu",
            &format!("fn={f}"),
            &[fv(&[3, 8], g.clone()), fv(&[3, 8], u.clone())],
            &[],
        );
        assert_eq!(out, vec![fv(&[3, 8], want)], "{f}");
    }
}

/// Clamped SwiGLU, one oracle per engine at 4c1df10 (all: `lim > 1e-6` → gate capped above at
/// `lim`, up clamped to ±lim, then `silu(g) · u`).
#[test]
fn glu_clamp_matches_the_engines() {
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let ds = |g: f32, u: f32, lim: f32| {
        if lim > 1e-6 {
            let g = g.min(lim);
            let u = u.clamp(-lim, lim);
            g / (1.0 + (-g).exp()) * u
        } else {
            g / (1.0 + (-g).exp()) * u
        }
    };
    let hy = |g: f32, u: f32, lim: f32| {
        if lim > 1e-6 {
            silu(g.min(lim)) * u.clamp(-lim, lim)
        } else {
            silu(g) * u
        }
    };
    let msl = |g: f32, u: f32, lim: f32| {
        let (mut gv, mut uv) = (g, u);
        if lim > 1e-6 {
            gv = gv.min(lim);
            uv = uv.clamp(-lim, lim);
        }
        silu(gv) * uv
    };
    type Eng<'a> = (&'a str, &'a dyn Fn(f32, f32, f32) -> f32);
    let engines: [Eng<'_>; 3] = [("ds", &ds), ("hy", &hy), ("msl", &msl)];
    let g: Vec<f32> = rnd(48, 26).iter().map(|v| v * 30.0).collect();
    let u: Vec<f32> = rnd(48, 27).iter().map(|v| v * 30.0).collect();
    let plain = run(
        "glu",
        "fn=swiglu",
        &[fv(&[6, 8], g.clone()), fv(&[6, 8], u.clone())],
        &[],
    );
    for lim in [10.0f32, 7.5, 1e-6, 0.0] {
        let a = format!("fn=swiglu clamp={lim}");
        let out = run(
            "glu",
            &a,
            &[fv(&[6, 8], g.clone()), fv(&[6, 8], u.clone())],
            &[],
        );
        for (name, eng) in engines {
            let want: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| eng(g, u, lim)).collect();
            assert_eq!(out, vec![fv(&[6, 8], want)], "{name} clamp {lim}");
        }
        let gu: Vec<f32> = (0..6)
            .flat_map(|r| [&g[r * 8..][..8], &u[r * 8..][..8]].concat())
            .collect();
        let m = run("glu", &format!("{a} merged=true"), &[fv(&[6, 16], gu)], &[]);
        assert_eq!(m, out, "merged clamp {lim}");
        assert_eq!(
            out == plain,
            lim <= 1e-6,
            "clamp {lim} changes the values iff on"
        );
    }
}
