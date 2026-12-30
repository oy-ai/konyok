// SPDX-License-Identifier: Apache-2.0

//! V02–V04: planned grids equal mtmd's on the four images.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation
)]
use crate::golden;

fn check(config: &str) {
    let g = golden::goldens();
    let p = golden::preprocess(&g, config);
    for (image, c) in golden::cases(&g, config) {
        let im = &g["images"][image];
        let (w, h) = (
            im["w"].as_u64().unwrap() as u32,
            im["h"].as_u64().unwrap() as u32,
        );
        let got = konyok_media::plan(&p, w, h).unwrap_or_else(|e| panic!("{config} {image}: {e}"));
        assert_eq!(got, golden::grid(c), "{config} {image}");
    }
}

#[test]
fn pad_grid_deepseek41v() {
    check("deepseek41v");
}

#[test]
fn smart_resize_qwen35v() {
    check("qwen35v");
}

#[test]
fn smart_resize_gemma4v() {
    check("gemma4v");
}

#[test]
fn fixed() {
    check("fixed");
}

#[test]
fn tiles() {
    check("tiles");
}
