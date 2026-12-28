// SPDX-License-Identifier: Apache-2.0

//! `wave_embed`: attrs, refusals and the known row values.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn infer_accepts() {
    ok("wave_embed", "at=0 dim=4 | a T,8 | a T,4 | ");
    ok("wave_embed", "at=0.5 dim=6 scale=100 | a T,8 | a T,6 | ");
}

#[test]
fn infer_rejects() {
    no("wave_embed", "at=0 dim=5", "a T,8");
    no("wave_embed", "dim=4", "a T,8");
    no("wave_embed", "at=0 dim=4 extra=1", "a T,8");
    no("wave_embed", "at=0 dim=4", "ids T");
}

#[test]
fn known_values() {
    let out = run("wave_embed", "at=0 dim=4", &[fv(&[3, 8], rnd(24, 5))], &[]);
    let (shape, data) = f32_of(&out[0]);
    assert_eq!(shape, [3usize, 4]);
    let zero_wave = [1.0f32, 1.0, 0.0, 0.0];
    for row in data.chunks(4) {
        assert_eq!(row, zero_wave);
    }
    let out = run(
        "wave_embed",
        "at=0.5 dim=4",
        &[fv(&[3, 8], rnd(24, 5))],
        &[],
    );
    let (_, data) = f32_of(&out[0]);
    let want = [0.964966f32, 0.2836622, -0.2623749, -0.9589243];
    for row in data.chunks(4) {
        close(row, &want, 1e-6);
    }
}
