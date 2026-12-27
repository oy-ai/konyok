// SPDX-License-Identifier: Apache-2.0

//! 5E03 (konyok-m5m6 §2.3): kernel `k_adapt` = `Brick::eval` of `adapt` (pad, slice, lanes) on
//! the Case harness; the lanes collapse is bit-equal under `ggml_cpu` (a host loop in the brick's
//! order). Written by 5T1; accept `cargo test -p konyok-exec --test k_adapt`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::NumericsProfile;

fn adapt(kind: &str, to: i64, input: u32) -> N {
    n("adapt", a(&[("kind", w(kind)), ("to", i(to))]), &[input])
}

fn with(c: Case, p: NumericsProfile) -> Case {
    Case { profile: p, ..c }
}

#[test]
fn the_kernel_is_registered_for_adapt() {
    assert_eq!(single("adapt", 1).id(), "k_adapt");
}

#[test]
fn pad_and_slice_are_exact() {
    check(
        &Case::new(vec![act(&[3, 8], 1)], vec![adapt("pad", 12, 1)]),
        0.0,
    );
    check(
        &Case::new(vec![act(&[3, 12], 2)], vec![adapt("slice", 8, 1)]),
        0.0,
    );
    check(
        &Case::new(
            vec![act(&[4, 8], 3)],
            vec![adapt("pad", 16, 1), adapt("slice", 8, 2)],
        ),
        0.0,
    );
}

#[test]
fn pad_and_slice_on_lanes() {
    check(
        &Case::new(vec![act(&[2, 4, 8], 4)], vec![adapt("pad", 10, 1)]),
        0.0,
    );
    check(
        &Case::new(vec![act(&[2, 4, 8], 5)], vec![adapt("slice", 3, 1)]),
        0.0,
    );
}

#[test]
fn lanes_expand_copies() {
    check(
        &Case::new(vec![act(&[3, 8], 6)], vec![adapt("lanes", 4, 1)]),
        0.0,
    );
}

#[test]
fn lanes_collapse_is_bit_equal_under_ggml_cpu() {
    for (l, seed) in [(3usize, 7u64), (4, 8), (16, 9)] {
        check(
            &with(
                Case::new(vec![act(&[5, l, 32], seed)], vec![adapt("lanes", 1, 1)]),
                NumericsProfile::GgmlCpu,
            ),
            0.0,
        );
    }
}

#[test]
fn lanes_collapse_on_f32_within_rounding() {
    check(
        &Case::new(vec![act(&[5, 3, 32], 10)], vec![adapt("lanes", 1, 1)]),
        1e-6,
    );
}

#[test]
fn a_single_row_decode_step() {
    check(
        &Case::new(
            vec![act(&[1, 8], 11)],
            vec![
                adapt("lanes", 4, 1),
                adapt("lanes", 1, 2),
                adapt("pad", 12, 3),
            ],
        ),
        1e-6,
    );
}
