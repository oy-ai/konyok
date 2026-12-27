// SPDX-License-Identifier: Apache-2.0

//! W2-04: `lock::check` (uses `lock::text`, W2-03).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::TBucket;
use konyok_plan::lock::{check, text};

#[test]
fn own_text_passes() {
    let (g, p) = (ffn(), plan(ffn_singles(), TBucket::One));
    check(&text(&p, &g), &p, &g).unwrap();
}

#[test]
fn first_differing_step_is_named() {
    let (g, p) = (ffn(), plan(ffn_singles(), TBucket::One));
    let mut other = ffn_singles();
    other[2] = step(&K_LINEAR_B, &[2]);
    other[5] = step(&K_LINEAR_B, &[5]);
    let lock = text(&plan(other, TBucket::One), &g);
    let e = err_text(check(&lock, &p, &g));
    assert!(e.contains("step 2"), "{e}");
    assert!(!e.contains("not implemented"), "{e}");
}

#[test]
fn other_class_fails() {
    let g = ffn();
    let lock = text(&plan(ffn_singles(), TBucket::Many), &g);
    let e = err_text(check(&lock, &plan(ffn_singles(), TBucket::One), &g));
    assert!(e.contains("step 0"), "{e}");
}

#[test]
fn missing_step_fails() {
    let (g, p) = (ffn(), plan(ffn_singles(), TBucket::One));
    let mut short = ffn_singles();
    short.pop();
    let lock = text(&plan(short, TBucket::One), &g);
    let e = err_text(check(&lock, &p, &g));
    assert!(e.contains("step 7"), "{e}");
}
