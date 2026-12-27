// SPDX-License-Identifier: Apache-2.0

//! NV4 / V12-04: `k_patch_embed`, `k_pixel_merge` = `Brick::eval` (the image `pix[T,T,3]` and the
//! positions `ids[T,4]` typed through `Case::tys`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::{Dim, VKind, VTy};

fn pix(h: usize, w: usize, seed: u64) -> (konyok_ir::ty::HostVal, VTy) {
    (
        act(&[h, w, 3], seed),
        VTy::new(VKind::Pix, &[Dim::T, Dim::T, Dim::C(3)]),
    )
}

fn wt(slot: &'static str, shape: &[u64], seed: u64) -> (&'static str, Vec<u64>, Vec<f32>) {
    let n = shape.iter().product::<u64>() as usize;
    (slot, shape.to_vec(), seeded(n, seed, 0.5))
}

fn patch_case(
    h: usize,
    w: usize,
    attrs: Vec<(String, konyok_mdf::resolved::AttrVal)>,
    ws: Vec<(&'static str, Vec<u64>, Vec<f32>)>,
) -> Case {
    let (img, ty) = pix(h, w, 7);
    let mut nd = n("patch_embed", attrs, &[1]);
    nd.w = ws;
    let mut c = Case::new(vec![img], vec![nd]);
    c.tys[0] = Some(ty);
    c
}

#[test]
fn patch_flat_bias_learned_xy() {
    let attrs = a(&[
        ("patch", i(4)),
        ("dim", i(6)),
        ("pos", w("learned_xy")),
        ("grid", i(4)),
    ]);
    let ws = vec![
        wt("w", &[6, 48], 1),
        wt("b", &[6], 2),
        wt("pos_x", &[4, 6], 3),
        wt("pos_y", &[4, 6], 4),
    ];
    check(&patch_case(8, 12, attrs, ws), 1e-4);
}

#[test]
fn patch_conv_learned_grid_affine() {
    for (h, wd) in [(12, 8), (12, 12)] {
        let attrs = a(&[
            ("patch", i(4)),
            ("dim", i(6)),
            ("w_layout", w("conv")),
            ("pos", w("learned_grid")),
            ("grid", i(3)),
            ("scale", f(2.0)),
            ("shift", f(-1.0)),
        ]);
        let ws = vec![wt("w", &[6, 3, 4, 4], 5), wt("pos_g", &[9, 6], 6)];
        check(&patch_case(h, wd, attrs, ws), 1e-4);
    }
}

#[test]
fn patch_plain() {
    let attrs = a(&[("patch", i(2)), ("dim", i(4))]);
    check(&patch_case(4, 6, attrs, vec![wt("w", &[4, 12], 8)]), 1e-4);
}

/// `pixel_merge` on a gh × gw grid of `e`-wide rows (positions `(0, y, x, 0)`).
fn merge_case(gh: usize, gw: usize, e: usize, r: i64, mode: &str) -> Case {
    let pos: Vec<u32> = (0..gh * gw)
        .flat_map(|k| [0, (k / gw) as u32, (k % gw) as u32, 0])
        .collect();
    let mut c = Case::new(
        vec![
            act(&[gh * gw, e], 9),
            konyok_ir::ty::HostVal::U32 {
                shape: vec![gh * gw, 4],
                data: pos,
            },
        ],
        vec![n(
            "pixel_merge",
            a(&[("r", i(r)), ("mode", w(mode))]),
            &[1, 2],
        )],
    );
    c.tys[1] = Some(VTy::new(VKind::Ids, &[Dim::T, Dim::C(4)]));
    c
}

#[test]
fn merge_unfold_pads() {
    check(&merge_case(3, 5, 4, 2, "unfold"), 1e-6);
}

#[test]
fn merge_concat() {
    check(&merge_case(4, 6, 4, 2, "concat"), 1e-6);
}

#[test]
fn merge_avg() {
    check(&merge_case(6, 3, 4, 3, "avg"), 1e-5);
}
