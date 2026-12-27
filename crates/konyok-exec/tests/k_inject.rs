// SPDX-License-Identifier: Apache-2.0

//! V12-05: `k_inject` = `Brick::eval` of `inject` (rows / grid_newline, sequential / mrope, lanes,
//! `shift`, and the V14-06 `lim` output with `span`), the positions `ids[T,4]` typed through
//! `Case::tys`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::ty::{HostVal, SeqRows};
use konyok_ir::{Dim, VKind, VTy};

/// Encoder rows of images `(gh, gw)` back to back, and their grid positions.
fn images(grids: &[(usize, usize)], width: usize, seed: u64) -> (HostVal, HostVal) {
    let m: usize = grids.iter().map(|(h, w)| h * w).sum();
    let mut p = Vec::with_capacity(m * 4);
    for &(gh, gw) in grids {
        for n in 0..gh * gw {
            p.extend([0, (n / gw) as u32, (n % gw) as u32, 0]);
        }
    }
    (
        act(&[m, width], seed),
        HostVal::U32 {
            shape: vec![m, 4],
            data: p,
        },
    )
}

/// inject(ids, x, e, epos) with `attrs`; x is `[T, E]` or `[T, lanes, E]`.
fn case(
    toks: &[u32],
    x_shape: &[usize],
    grids: &[(usize, usize)],
    attrs: Vec<(String, konyok_mdf::resolved::AttrVal)>,
) -> Case {
    let width = *x_shape.last().unwrap();
    let (e, epos) = images(grids, width, 21);
    let mut c = Case::new(
        vec![ids(toks), act(x_shape, 20), e, epos],
        vec![n("inject", attrs, &[1, 2, 3, 4])],
    );
    c.tys[3] = Some(VTy::new(VKind::Ids, &[Dim::T, Dim::C(4)]));
    c
}

fn seq(rows: std::ops::Range<usize>, pos0: usize, slot: usize, shift: usize) -> SeqRows {
    SeqRows {
        rows,
        pos0,
        slot,
        shift,
    }
}

#[test]
fn rows_sequential_and_mrope() {
    let toks = [1, 9, 9, 9, 9, 9, 9, 2];
    for pos in ["sequential", "mrope"] {
        let mut c = case(
            &toks,
            &[8, 4],
            &[(2, 3)],
            a(&[("token", i(9)), ("pos", w(pos))]),
        );
        c.seqs = vec![seq(0..8, 10, 0, 2)];
        check(&c, 0.0);
    }
}

#[test]
fn grid_newline_markers_and_lanes() {
    let toks = [1, 9, 9, 9, 9, 9, 9, 9, 9, 3];
    for x in [vec![10, 4], vec![10, 2, 4]] {
        let mut c = case(
            &toks,
            &x,
            &[(2, 2)],
            a(&[("token", i(9)), ("layout", w("grid_newline"))]),
        );
        c.nodes[0].w = vec![
            ("start", vec![4], seeded(4, 22, 1.0)),
            ("end", vec![4], seeded(4, 23, 1.0)),
            ("newline", vec![4], seeded(4, 24, 1.0)),
        ];
        check(&c, 0.0);
    }
}

#[test]
fn two_sequences_two_images() {
    let toks = [9, 9, 5, 9, 9, 9, 9];
    let mut c = case(
        &toks,
        &[7, 4],
        &[(1, 2), (2, 2)],
        a(&[("token", i(9)), ("pos", w("mrope"))]),
    );
    c.seqs = vec![seq(0..3, 0, 0, 0), seq(3..7, 6, 1, 1)];
    check(&c, 0.0);
}

#[test]
fn span_lim_matches_the_brick() {
    let toks = [1, 9, 9, 9, 9, 2, 3, 9, 9];
    for span in ["bidir", "causal"] {
        let mut c = case(
            &toks,
            &[9, 4],
            &[(2, 2), (1, 2)],
            a(&[("token", i(9)), ("span", w(span))]),
        );
        c.seqs = vec![seq(0..6, 10, 0, 2), seq(6..9, 0, 1, 0)];
        check(&c, 0.0);
    }
}

/// No run in the call: x passes through, positions from pos0 − shift.
#[test]
fn text_only_passes_through() {
    let mut c = case(
        &[1, 2, 3],
        &[3, 4],
        &[],
        a(&[("token", i(9)), ("span", w("bidir"))]),
    );
    c.seqs = vec![seq(0..3, 19, 0, 3)];
    check(&c, 0.0);
}
