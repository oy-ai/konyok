// SPDX-License-Identifier: Apache-2.0

//! B15 `sample`: reference `konyok_decode::sampler::Sampler` (llama.cpp's chain) with the attrs as
//! `SamplingParams`, one sampler per call, rows in order.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_decode::sampler::{Sampler, SamplingParams};

#[test]
fn sample_infer_accepts() {
    ok("sample", " | a T,50 | ids T | ");
    ok(
        "sample",
        "temperature=0.7 top_k=40 top_p=0.9 seed=42 | a T,50 | ids T | ",
    );
    ok("sample", "temperature=0 | a T,50 | ids T | ");
}

#[test]
fn sample_infer_rejects() {
    for (a, i) in [
        ("temperature=-1", "a T,50"),
        ("top_k=-1", "a T,50"),
        ("top_p=0", "a T,50"),
        ("top_p=1.5", "a T,50"),
        ("seed=-1", "a T,50"),
        ("seed=4294967296", "a T,50"),
        ("min_p=0.1", "a T,50"),
        ("", "a T,2,25"),
        ("", "ids T"),
    ] {
        no("sample", a, i);
    }
}

#[test]
fn sample_eval_matches_reference() {
    let x: Vec<f32> = rnd(6 * 50, 61).iter().map(|v| v * 4.0).collect();
    for (a, temperature, top_k, top_p, seed) in [
        (
            "temperature=0.7 top_k=40 top_p=0.9 seed=42",
            0.7,
            40,
            0.9,
            42,
        ),
        ("seed=7", 1.0, 0, 1.0, 7),
        ("temperature=0", 0.0, 0, 1.0, 0),
    ] {
        let p = SamplingParams {
            temperature,
            top_k,
            top_p,
            seed: Some(seed),
            ..SamplingParams::default()
        };
        let mut sm = Sampler::new(p, &[]).unwrap();
        let want: Vec<u32> = x
            .chunks(50)
            .map(|r| sm.sample(r, None).unwrap().id)
            .collect();
        let out = run("sample", a, &[fv(&[6, 50], x.clone())], &[]);
        assert_eq!(out, vec![uv(&[6], want)], "{a}");
    }
}
