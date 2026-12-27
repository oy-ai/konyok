// SPDX-License-Identifier: Apache-2.0

//! V07 `patch_embed`: a p×p, stride-p conv over `pix[H,W,3]` as im2col + GEMM (deepseek41
//! `vision/msl.rs::{v_im2col, v_gemm}`): patch `(py, px)` is row `py·gw + px`, its column
//! `c·p² + ky·p + kx` = `pix[py·p+ky, px·p+kx, c]`; positions `(0, py, px, 0)`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn patch_embed_infer_accepts() {
    ok(
        "patch_embed",
        "patch=2 dim=6 | pix T,T,3 | a T,6; ids T,4 | w 6,12; b? 6",
    );
    ok(
        "patch_embed",
        "patch=14 dim=8 pos=none | pix T,T,3 | a T,8; ids T,4 | w 8,588; b? 8",
    );
    ok(
        "patch_embed",
        "patch=2 dim=6 pos=learned_xy grid=16 | pix T,T,3 | a T,6; ids T,4 | w 6,12; b? 6; pos_x 16,6; pos_y 16,6",
    );
    ok(
        "patch_embed",
        "patch=2 dim=6 w_layout=flat | pix T,T,3 | a T,6; ids T,4 | w 6,12; b? 6",
    );
    ok(
        "patch_embed",
        "patch=14 dim=8 w_layout=conv | pix T,T,3 | a T,8; ids T,4 | w 8,3,14,14; b? 8",
    );
    ok(
        "patch_embed",
        "patch=2 dim=6 pos=learned_xy grid=16 w_layout=conv | pix T,T,3 | a T,6; ids T,4 | w 6,3,2,2; b? 6; pos_x 16,6; pos_y 16,6",
    );
}

#[test]
fn patch_embed_infer_rejects() {
    for (a, i) in [
        ("dim=6", "pix T,T,3"),
        ("patch=2", "pix T,T,3"),
        ("patch=0 dim=6", "pix T,T,3"),
        ("patch=65 dim=6", "pix T,T,3"),
        ("patch=2 dim=6 pos=learned_xy", "pix T,T,3"),
        ("patch=2 dim=6 grid=16", "pix T,T,3"),
        ("patch=2 dim=6 pos=sincos", "pix T,T,3"),
        ("patch=2 dim=6 stride=2", "pix T,T,3"),
        ("patch=2 dim=6", "a T,T,3"),
        ("patch=2 dim=6", "pix T,T,4"),
        ("patch=2 dim=6", "a T,T,4"),
        ("patch=2 dim=6", "a T,3"),
        ("patch=2 dim=6", "ids T"),
        ("patch=2 dim=6 w_layout=hwc", "pix T,T,3"),
        ("patch=2 dim=6 w_layout=1", "pix T,T,3"),
    ] {
        no("patch_embed", a, i);
    }
}

#[test]
fn patch_embed_eval_matches_reference() {
    let (p, e, gh, gw) = (2, 6, 2, 3);
    let (h, w) = (gh * p, gw * p);
    let pix = rnd(h * w * 3, 64);
    let wt = Wt::f32(&[6, 12], &rnd(e * 3 * p * p, 65));
    let b = Wt::f32(&[6], &rnd(e, 66));
    let (px_t, py_t) = (
        Wt::f32(&[4, 6], &rnd(4 * e, 67)),
        Wt::f32(&[4, 6], &rnd(4 * e, 68)),
    );
    let (wv, bv) = (wt.vals(), b.vals());
    for learned in [false, true] {
        let (a, ws) = if learned {
            (
                "patch=2 dim=6 pos=learned_xy grid=4",
                vec![Some(&wt), Some(&b), Some(&px_t), Some(&py_t)],
            )
        } else {
            ("patch=2 dim=6", vec![Some(&wt), None])
        };
        let out = run("patch_embed", a, &[fv(&[h, w, 3], pix.clone())], &ws);
        let (mut want, mut pos) = (vec![], vec![]);
        for (py, px) in (0..gh).flat_map(|y| (0..gw).map(move |x| (y, x))) {
            let col: Vec<f32> = (0..3 * p * p)
                .map(|i| pix[((py * p + (i % (p * p)) / p) * w + px * p + i % p) * 3 + i / (p * p)])
                .collect();
            for o in 0..e {
                let mut v = col
                    .iter()
                    .zip(&wv[o * 12..(o + 1) * 12])
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
                if learned {
                    v += bv[o] + px_t.vals()[px * e + o] + py_t.vals()[py * e + o];
                }
                want.push(v);
            }
            pos.extend([0, py as u32, px as u32, 0]);
        }
        assert_eq!(out.len(), 2);
        let (shape, y) = f32_of(&out[0]);
        assert_eq!(shape, [gh * gw, e]);
        close(y, &want, 1e-5);
        assert_eq!(out[1], uv(&[gh * gw, 4], pos));
    }
    assert!(fails(
        "patch_embed",
        "patch=2 dim=6",
        &[fv(&[3, 4, 3], rnd(36, 1))],
        &[Some(&wt), None]
    ));
    let wide = fv(&[2, 10, 3], rnd(60, 2));
    assert!(fails(
        "patch_embed",
        "patch=2 dim=6 pos=learned_xy grid=4",
        &[wide],
        &[Some(&wt), None, Some(&px_t), Some(&py_t)]
    ));
}

/// `w_layout: conv` reads the same bytes as flat (rows of `c·p² + ky·p + kx`): equal outputs.
#[test]
fn patch_embed_conv_layout_is_the_flat_bytes() {
    let (p, e) = (2, 6);
    let pix = fv(&[4, 6, 3], rnd(72, 70));
    let vals = rnd(e * 3 * p * p, 71);
    let (flat, conv) = (Wt::f32(&[6, 12], &vals), Wt::f32(&[6, 3, 2, 2], &vals));
    let b = Wt::f32(&[6], &rnd(e, 72));
    let want = run(
        "patch_embed",
        "patch=2 dim=6",
        std::slice::from_ref(&pix),
        &[Some(&flat), Some(&b)],
    );
    let got = run(
        "patch_embed",
        "patch=2 dim=6 w_layout=conv",
        &[pix],
        &[Some(&conv), Some(&b)],
    );
    assert_eq!(got, want);
}

/// 3v NV1: `pos: learned_grid` (weight `pos_g[grid·grid, dim]`), `scale`, `shift`.
#[test]
fn patch_embed_nv1_infer() {
    ok(
        "patch_embed",
        "patch=2 dim=6 pos=learned_grid grid=3 | pix T,T,3 | a T,6; ids T,4 | w 6,12; b? 6; pos_g 9,6",
    );
    ok(
        "patch_embed",
        "patch=2 dim=6 scale=2 shift=-1 | pix T,T,3 | a T,6; ids T,4 | w 6,12; b? 6",
    );
    for a in [
        "patch=2 dim=6 pos=learned_grid",
        "patch=2 dim=6 pos=learned_grid grid=0",
        "patch=2 dim=6 scale=x",
        "patch=2 dim=6 shift=y",
    ] {
        no("patch_embed", a, "pix T,T,3");
    }
}

/// B1 (ggml `upscale` bilinear, aligned corners; clip.cpp `resize_position_embeddings`) written out:
/// the value of patch (py, px) of a gh × gw grid from a G × G table (row `y·G + x`).
#[allow(clippy::too_many_arguments)]
fn bilinear(
    t: &[f32],
    g: usize,
    e: usize,
    gh: usize,
    gw: usize,
    py: usize,
    px: usize,
    o: usize,
) -> f32 {
    if gh == g && gw == g {
        return t[(py * g + px) * e + o];
    }
    let axis = |n: usize, i: usize| -> (usize, usize, f32) {
        let sf = if n > 1 && g > 1 {
            (n - 1) as f32 / (g - 1) as f32
        } else {
            n as f32 / g as f32
        };
        let f = i as f32 / sf;
        let i0 = (f.floor() as i64).clamp(0, g as i64 - 1) as usize;
        let i1 = (f.floor() as i64 + 1).clamp(0, g as i64 - 1) as usize;
        (i0, i1, (f - i0 as f32).clamp(0.0, 1.0))
    };
    let (x0, x1, dx) = axis(gw, px);
    let (y0, y1, dy) = axis(gh, py);
    let at = |y: usize, x: usize| t[(y * g + x) * e + o];
    at(y0, x0) * (1.0 - dx) * (1.0 - dy)
        + at(y0, x1) * dx * (1.0 - dy)
        + at(y1, x0) * (1.0 - dx) * dy
        + at(y1, x1) * dx * dy
}

/// V12-02: `learned_grid` adds the table resized to the patch grid (B1) like `learned_xy`: a 3 × 3
/// table on a 2 × 3, a 3 × 3 (used as is) and a 4 × 5 grid (interpolated).
#[test]
fn learned_grid_is_bilinear() {
    let (p, e, g) = (2usize, 6usize, 3usize);
    let wt = Wt::f32(&[6, 12], &rnd(e * 3 * p * p, 80));
    let b = Wt::f32(&[6], &rnd(e, 81));
    let tab = Wt::f32(&[9, 6], &rnd(g * g * e, 82));
    let tv = tab.vals();
    for (gh, gw) in [(2usize, 3usize), (3, 3), (4, 5)] {
        let pix = fv(&[gh * p, gw * p, 3], rnd(gh * gw * p * p * 3, 83));
        let base = run(
            "patch_embed",
            "patch=2 dim=6",
            std::slice::from_ref(&pix),
            &[Some(&wt), Some(&b)],
        );
        let out = run(
            "patch_embed",
            "patch=2 dim=6 pos=learned_grid grid=3",
            &[pix],
            &[Some(&wt), Some(&b), Some(&tab)],
        );
        let mut want = f32_of(&base[0]).1.to_vec();
        for (py, px) in (0..gh).flat_map(|y| (0..gw).map(move |x| (y, x))) {
            for o in 0..e {
                want[(py * gw + px) * e + o] += bilinear(&tv, g, e, gh, gw, py, px, o);
            }
        }
        close(f32_of(&out[0]).1, &want, 1e-6);
        assert_eq!(out[1], base[1], "{gh}x{gw} positions");
    }
}

/// V12-02: `scale`, `shift`: the column value is `pix · scale + shift` (gemma4v `2·x − 1`); the
/// defaults (1, 0) are today's result.
#[test]
fn input_affine() {
    let (p, e) = (2usize, 6usize);
    let raw = rnd(4 * 6 * 3, 84);
    let wt = Wt::f32(&[6, 12], &rnd(e * 3 * p * p, 85));
    let got = run(
        "patch_embed",
        "patch=2 dim=6 scale=2 shift=-1",
        &[fv(&[4, 6, 3], raw.clone())],
        &[Some(&wt), None],
    );
    let moved: Vec<f32> = raw.iter().map(|v| v * 2.0 + -1.0).collect();
    let want = run(
        "patch_embed",
        "patch=2 dim=6",
        &[fv(&[4, 6, 3], moved)],
        &[Some(&wt), None],
    );
    assert_eq!(got, want);
    let one = run(
        "patch_embed",
        "patch=2 dim=6 scale=1 shift=0",
        &[fv(&[4, 6, 3], raw.clone())],
        &[Some(&wt), None],
    );
    let plain = run(
        "patch_embed",
        "patch=2 dim=6",
        &[fv(&[4, 6, 3], raw)],
        &[Some(&wt), None],
    );
    assert_eq!(one, plain);
}
