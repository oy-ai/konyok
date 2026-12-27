// SPDX-License-Identifier: Apache-2.0

//! P02: `trace::text`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::{MNode, Match};
use konyok_plan::Step;
use konyok_plan::trace::text;

fn step(k: &'static TK, ids: &[u32]) -> Step {
    Step {
        kernel: k,
        m: Match {
            root: ids[0],
            nodes: ids
                .iter()
                .map(|&id| MNode {
                    bind: "n",
                    id,
                    export: false,
                })
                .collect(),
            vals: vec![],
        },
    }
}

#[test]
fn doc_example() {
    let g = ffn();
    assert_eq!(
        text(&[step(&K_FFN, &[5, 4, 2, 3])], &g),
        "k_ffn n5:down,n4:glu,n2:gate,n3:up\n"
    );
}

#[test]
fn one_line_per_step() {
    let g = ffn();
    let steps = [
        step(&K_EMBED, &[0]),
        step(&K_NORM, &[1]),
        step(&K_NORM_LEAD, &[7, 6]),
    ];
    assert_eq!(
        text(&steps, &g),
        "k_embed n0:tok\nk_norm n1:norm\nk_norm_lead n7:norm2,n6:res\n"
    );
}

#[test]
fn empty() {
    assert_eq!(text(&[], &ffn()), "");
}
