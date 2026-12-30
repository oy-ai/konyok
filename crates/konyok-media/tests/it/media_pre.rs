// SPDX-License-Identifier: Apache-2.0

//! V05, V06: preprocessed tensors bit-identical to mtmd's on the four images.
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
        let rgb = konyok_media::decode(&golden::image_bytes(&g, image)).unwrap();
        let pre =
            konyok_media::preprocess(&rgb, &p).unwrap_or_else(|e| panic!("{config} {image}: {e}"));
        let want = golden::grid(c);
        let got: Vec<[u32; 2]> = pre.entries.iter().map(|e| [e.w, e.h]).collect();
        assert_eq!(got, want.entries, "{config} {image}: entries");
        assert_eq!(pre.tiles, want.tiles, "{config} {image}: tiles");
        for (i, (e, sha)) in pre
            .entries
            .iter()
            .zip(c["entry_sha256"].as_array().unwrap())
            .enumerate()
        {
            assert_eq!(e.data.len(), (e.w * e.h * 3) as usize);
            assert_eq!(
                golden::sha_f32(&e.data),
                sha.as_str().unwrap(),
                "{config} {image}: entry {i}"
            );
        }
        assert_eq!(
            pre.overview
                .as_ref()
                .map(|o| golden::sha_f32(&o.data))
                .as_deref(),
            c["overview_sha256"].as_str(),
            "{config} {image}: overview"
        );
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
