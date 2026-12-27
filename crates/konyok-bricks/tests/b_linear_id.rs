// SPDX-License-Identifier: Apache-2.0

//! B03 `linear_id`: per pick `(t, k)`, `bank[id] · x[t(, k)]` (the meaning of konyok-quant
//! `cube/moe.rs::{gemv_id, gemm_id}`), checked against `konyok_ops::host::matmul` per pick.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn linear_id_infer_accepts() {
    ok(
        "linear_id",
        "experts=4 out=6 | a T,8; sel T,2 | a T,2,6 | bank 4,6,8",
    );
    ok(
        "linear_id",
        "experts=4 out=8 | a T,2,6; sel T,2 | a T,2,8 | bank 4,8,6",
    );
    ok(
        "linear_id",
        "experts=1 out=1 | a T,3; sel T,1 | a T,1,1 | bank 1,1,3",
    );
}

#[test]
fn linear_id_infer_rejects() {
    for (a, i) in [
        ("experts=4", "a T,8; sel T,2"),
        ("out=6", "a T,8; sel T,2"),
        ("experts=0 out=6", "a T,8; sel T,2"),
        ("experts=4 out=0", "a T,8; sel T,2"),
        ("experts=4 out=6 k=2", "a T,8; sel T,2"),
        ("experts=4 out=6", "a T,3,6; sel T,2"),
        ("experts=4 out=6", "sel T,2; a T,8"),
        ("experts=4 out=6", "a T,8"),
        ("experts=4 out=6", "a T,8; ids T"),
        ("experts=4 out=6", "a T,2,3,4; sel T,2"),
    ] {
        no("linear_id", a, i);
    }
}

fn sel(ids: Vec<u32>, k: usize) -> HostVal {
    let w = rnd(ids.len(), 9);
    HostVal::Sel { k, ids, w }
}

#[test]
fn linear_id_eval_matches_reference() {
    let (t, k, i, o, n) = (3, 2, 8, 6, 4);
    let bank = Wt::f32(&[4, 6, 8], &rnd(n * o * i, 7));
    let b = bank.vals();
    let ids = vec![0u32, 3, 2, 2, 1, 0];
    let dot = |e: usize, x: &[f32]| {
        let wt: Vec<f32> = (0..i)
            .flat_map(|c| (0..o).map(move |r| (e, r, c)))
            .map(|(e, r, c)| b[(e * o + r) * i + c])
            .collect();
        konyok_ops::host::matmul(x, 1, i, &wt, o).unwrap()
    };
    let x = rnd(t * i, 8);
    let out = run(
        "linear_id",
        "experts=4 out=6",
        &[fv(&[t, i], x.clone()), sel(ids.clone(), k)],
        &[Some(&bank)],
    );
    let want: Vec<f32> = (0..t * k)
        .flat_map(|p| dot(ids[p] as usize, &x[(p / k) * i..(p / k + 1) * i]))
        .collect();
    let (shape, y) = f32_of(&out[0]);
    assert_eq!(shape, [t, k, o]);
    close(y, &want, 1e-5);
    let x = rnd(t * k * i, 10);
    let out = run(
        "linear_id",
        "experts=4 out=6",
        &[fv(&[t, k, i], x.clone()), sel(ids.clone(), k)],
        &[Some(&bank)],
    );
    let want: Vec<f32> = (0..t * k)
        .flat_map(|p| dot(ids[p] as usize, &x[p * i..(p + 1) * i]))
        .collect();
    close(f32_of(&out[0]).1, &want, 1e-5);
    let bad = sel(vec![0, 4, 1, 1, 2, 2], k);
    assert!(fails(
        "linear_id",
        "experts=4 out=6",
        &[fv(&[t, i], rnd(t * i, 1)), bad],
        &[Some(&bank)]
    ));
}
