// SPDX-License-Identifier: Apache-2.0

//! W2-03: `lock::text`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::TBucket;
use konyok_plan::lock::text;

fn fused() -> Vec<konyok_plan::Step> {
    vec![
        step(&K_EMBED, &[0]),
        step(&K_NORM, &[1]),
        step(&K_FFN, &[5, 4, 2, 3]),
        step(&K_NORM_LEAD, &[7, 6]),
    ]
}

#[test]
fn one_line_per_step_kernel_then_root() {
    let t = text(&plan(fused(), TBucket::One), &ffn());
    let heads: Vec<(&str, &str)> = t
        .lines()
        .map(|l| {
            let mut w = l.split_whitespace();
            (w.next().unwrap(), w.next().unwrap())
        })
        .collect();
    assert_eq!(
        heads,
        vec![
            ("k_embed", "tok"),
            ("k_norm", "norm"),
            ("k_ffn", "down"),
            ("k_norm_lead", "norm2"),
        ]
    );
    assert!(t.ends_with('\n'));
}

#[test]
fn class_is_in_the_text() {
    let g = ffn();
    assert_ne!(
        text(&plan(fused(), TBucket::One), &g),
        text(&plan(fused(), TBucket::Many), &g)
    );
}

#[test]
fn deterministic_and_empty() {
    let g = ffn();
    assert_eq!(
        text(&plan(fused(), TBucket::Few), &g),
        text(&plan(fused(), TBucket::Few), &g)
    );
    assert_eq!(text(&plan(vec![], TBucket::One), &g), "");
}
