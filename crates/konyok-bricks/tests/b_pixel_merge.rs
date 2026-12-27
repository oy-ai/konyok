// SPDX-License-Identifier: Apache-2.0

//! V08 `pixel_merge`: r×r cells of the row-major grid given by `pos` (h = stream 1, w = stream 2).
//! `unfold` (deepseek41 `v_merge`): column `c·r² + ky·r + kx`, zero pad past the grid; `concat`:
//! column `(ky·r + kx)·E + c`; `avg`: the mean. Positions of the merged grid `(0, cy, cx, 0)`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn pixel_merge_infer_accepts() {
    ok("pixel_merge", "r=3 | a T,8; ids T,4 | a T,72; ids T,4 | ");
    ok(
        "pixel_merge",
        "r=2 mode=concat | a T,8; ids T,4 | a T,32; ids T,4 | ",
    );
    ok(
        "pixel_merge",
        "r=2 mode=avg | a T,8; ids T,4 | a T,8; ids T,4 | ",
    );
}

#[test]
fn pixel_merge_infer_rejects() {
    for (a, i) in [
        ("", "a T,8; ids T,4"),
        ("r=0", "a T,8; ids T,4"),
        ("r=9", "a T,8; ids T,4"),
        ("r=2 mode=max", "a T,8; ids T,4"),
        ("r=2 pad=0", "a T,8; ids T,4"),
        ("r=2", "a T,8"),
        ("r=2", "a T,8; ids T,3"),
        ("r=2", "a T,2,4; ids T,4"),
        ("r=2", "ids T,4; a T,8"),
    ] {
        no("pixel_merge", a, i);
    }
}

fn grid_pos(gh: usize, gw: usize) -> HostVal {
    uv(
        &[gh * gw, 4],
        (0..gh * gw)
            .flat_map(|n| [0, (n / gw) as u32, (n % gw) as u32, 0])
            .collect(),
    )
}

#[test]
fn pixel_merge_eval_matches_reference() {
    let (e, gh, gw) = (2, 4, 5);
    let x = rnd(gh * gw * e, 69);
    let at = |y: usize, xx: usize, c: usize| {
        if y < gh && xx < gw {
            x[(y * gw + xx) * e + c]
        } else {
            0.0
        }
    };
    let out = run(
        "pixel_merge",
        "r=3",
        &[fv(&[gh * gw, e], x.clone()), grid_pos(gh, gw)],
        &[],
    );
    let cells: Vec<(usize, usize)> = (0..2).flat_map(|y| (0..2).map(move |x| (y, x))).collect();
    let want: Vec<f32> = cells
        .iter()
        .flat_map(|&(cy, cx)| (0..e * 9).map(move |i| (cy, cx, i)))
        .map(|(cy, cx, i)| at(cy * 3 + (i % 9) / 3, cx * 3 + i % 3, i / 9))
        .collect();
    assert_eq!(out, vec![fv(&[4, 9 * e], want), grid_pos(2, 2)]);
    let (gw, x4) = (4, rnd(16 * e, 70));
    let at = |y: usize, xx: usize, c: usize| x4[(y * gw + xx) * e + c];
    let cells: Vec<(usize, usize)> = (0..2).flat_map(|y| (0..2).map(move |x| (y, x))).collect();
    let out = run(
        "pixel_merge",
        "r=2 mode=concat",
        &[fv(&[16, e], x4.clone()), grid_pos(4, 4)],
        &[],
    );
    let want: Vec<f32> = cells
        .iter()
        .flat_map(|&(cy, cx)| (0..4 * e).map(move |i| (cy, cx, i)))
        .map(|(cy, cx, i)| at(cy * 2 + (i / e) / 2, cx * 2 + (i / e) % 2, i % e))
        .collect();
    assert_eq!(out, vec![fv(&[4, 4 * e], want), grid_pos(2, 2)]);
    let out = run(
        "pixel_merge",
        "r=2 mode=avg",
        &[fv(&[16, e], x4.clone()), grid_pos(4, 4)],
        &[],
    );
    let want: Vec<f32> = cells
        .iter()
        .flat_map(|&(cy, cx)| (0..e).map(move |c| (cy, cx, c)))
        .map(|(cy, cx, c)| {
            (at(cy * 2, cx * 2, c)
                + at(cy * 2, cx * 2 + 1, c)
                + at(cy * 2 + 1, cx * 2, c)
                + at(cy * 2 + 1, cx * 2 + 1, c))
                / 4.0
        })
        .collect();
    let (shape, y) = f32_of(&out[0]);
    assert_eq!(shape, [4, e]);
    close(y, &want, 1e-6);
    assert!(fails(
        "pixel_merge",
        "r=3 mode=concat",
        &[fv(&[16, e], x4.clone()), grid_pos(4, 4)],
        &[]
    ));
    let mut shuffled = grid_pos(4, 4);
    if let HostVal::U32 { data, .. } = &mut shuffled {
        data.swap(2, 6);
    }
    assert!(fails(
        "pixel_merge",
        "r=2",
        &[fv(&[16, e], x4), shuffled],
        &[]
    ));
}
