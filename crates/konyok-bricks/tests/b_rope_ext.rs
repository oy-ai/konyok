// SPDX-License-Identifier: Apache-2.0

//! B10x `rope` M3 attrs: `yarn` = factor, beta_fast, beta_slow, n_ctx_orig (YaRN with ext_factor 1, freq_scale = 1/factor,
//! magnitude cancelled as deepseek41's `dsv4_rope_attn_factor`), `off` (the rotated dims are off..off+n_rot), `inverse`
//! (the angle's sign flips). Oracle: deepseek41 rope.rs (ggml `rope_yarn`), kind normal.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn rope_ext_infer_accepts() {
    ok(
        "rope",
        "kind=normal n_rot=4 yarn=16,32,1,4096 | a T,2,8 | a T,2,8 | ",
    );
    ok(
        "rope",
        "kind=normal n_rot=4 off=4 inverse=true | a T,2,8 | a T,2,8 | ",
    );
    ok(
        "rope",
        "kind=neox n_rot=4 off=2 yarn=4,32,1,64 | a T,2,8; pos T,4 | a T,2,8 | ",
    );
    ok("rope", "kind=normal inverse=false | a T,2,8 | a T,2,8 | ");
}

#[test]
fn rope_ext_infer_rejects() {
    let i = "a T,2,8";
    for (a, i) in [
        ("n_rot=4 yarn=16,32,1", i),
        ("n_rot=4 yarn=16,32,1,4096,1", i),
        ("n_rot=4 yarn=0,32,1,4096", i),
        ("n_rot=4 yarn=16,32,1,0", i),
        ("n_rot=4 yarn=16,1,32,4096", i),
        ("n_rot=4 off=6", i),
        ("n_rot=4 off=-1", i),
        ("n_rot=4 inverse=2", i),
        ("n_rot=4 inverse=maybe", i),
    ] {
        no("rope", a, i);
    }
}

/// ggml `rope_yarn` cos / sin per pair at position `p`; `sign` -1 is the inverse.
#[allow(clippy::too_many_arguments)]
fn cache(
    n: usize,
    base: f32,
    factor: f32,
    bf: f32,
    bs: f32,
    ctx: f32,
    p: f32,
    sign: f32,
) -> Vec<(f32, f32)> {
    let corr =
        |r: f32| n as f32 * (ctx / (r * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln());
    let (lo, hi) = (
        corr(bf).floor().max(0.0),
        corr(bs).ceil().min((n - 1) as f32),
    );
    let (fs, step) = (1.0 / factor, base.powf(-2.0 / n as f32));
    let mut theta = p;
    (0..n / 2)
        .map(|i| {
            let ramp = 1.0 - ((i as f32 - lo) / (hi - lo).max(0.001)).clamp(0.0, 1.0);
            let th = fs * theta * (1.0 - ramp) + theta * ramp;
            theta *= step;
            (th.cos(), th.sin() * sign)
        })
        .collect()
}

fn rotate(x: &mut [f32], c: &[(f32, f32)], off: usize) {
    for (i, &(c, s)) in c.iter().enumerate() {
        let (a, b) = (x[off + 2 * i], x[off + 2 * i + 1]);
        x[off + 2 * i] = a * c - b * s;
        x[off + 2 * i + 1] = a * s + b * c;
    }
}

#[test]
fn rope_ext_matches_reference() {
    let (t, h, d, pos0) = (3, 2, 8, 5);
    let x = rnd(t * h * d, 120);
    let s = seqs(&[(t, pos0)]);
    let run1 = |attrs: &str, x: Vec<f32>| {
        f32_of(&eval("rope", attrs, &[fv(&[t, h, d], x)], &[], None, &s).unwrap()[0])
            .1
            .to_vec()
    };
    for (attrs, sign) in [
        ("kind=normal n_rot=4 off=4 yarn=4,32,1,64", 1.0),
        (
            "kind=normal n_rot=4 off=4 yarn=4,32,1,64 inverse=true",
            -1.0,
        ),
    ] {
        let mut want = x.clone();
        for (i, head) in want.chunks_mut(d).enumerate() {
            rotate(
                head,
                &cache(
                    4,
                    10_000.0,
                    4.0,
                    32.0,
                    1.0,
                    64.0,
                    (pos0 + i / h) as f32,
                    sign,
                ),
                4,
            );
        }
        close(&run1(attrs, x.clone()), &want, 1e-4);
    }
    let fwd = run1("kind=normal n_rot=4 off=4 yarn=4,32,1,64", x.clone());
    assert!(
        fwd.chunks(d)
            .zip(x.chunks(d))
            .all(|(f, o)| f[..4] == o[..4])
    );
    close(
        &run1("kind=normal n_rot=4 off=4 yarn=4,32,1,64 inverse=true", fwd),
        &x,
        1e-4,
    );
}

/// hy:model.rs `rope_neox` (4c1df10): NeoX pairs `i`, `i + n/2` of `x[off .. off + n]`.
fn rope_neox(x: &mut [f32], off: usize, n: usize, p: usize, base: f32) {
    let theta_scale = base.powf(-2.0 / n as f32);
    let mut theta = p as f32;
    for i in 0..n / 2 {
        let (c, s) = (theta.cos(), theta.sin());
        let x0 = x[off + i];
        let x1 = x[off + i + n / 2];
        x[off + i] = x0 * c - x1 * s;
        x[off + i + n / 2] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

#[test]
fn rope_ext_neox_off_matches_hy() {
    let (t, h, d) = (3, 2, 8);
    let x = rnd(t * h * d, 121);
    let tp = [9u32, 2, 4];
    let pv = || uv(&[t, 4], tp.iter().flat_map(|&p| [p, 0, 0, 0]).collect());
    let s = seqs(&[(t, 0)]);
    let mut want = x.clone();
    for (i, head) in want.chunks_mut(d).enumerate() {
        rope_neox(head, 2, 4, tp[i / h] as usize, 10_000.0);
    }
    let run1 = |attrs: &str, x: Vec<f32>| {
        f32_of(&eval("rope", attrs, &[fv(&[t, h, d], x), pv()], &[], None, &s).unwrap()[0])
            .1
            .to_vec()
    };
    let fwd = run1("kind=neox n_rot=4 off=2", x.clone());
    close(&fwd, &want, 1e-5);
    close(&run1("kind=neox n_rot=4 off=2 inverse=true", fwd), &x, 1e-5);
}
