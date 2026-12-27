// SPDX-License-Identifier: Apache-2.0

//! W2-06: `tracecmp::same`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ir::BufId::{self, Val, W};
use konyok_plan::tracecmp::same;

const fn v(i: u32) -> BufId {
    Val(i, 0)
}

/// w0 -> %1 -> %2 -> %3 -> %4; the recorded engine ping-pongs %1/%3 and %2/%4.
fn planned() -> Vec<konyok_ir::Launch> {
    vec![
        launch("a", &[(W(0), 0, false), (v(1), 0, true)], &[1], [1, 1, 1]),
        launch("b", &[(v(1), 0, false), (v(2), 0, true)], &[2], [2, 1, 1]),
        launch("c", &[(v(2), 0, false), (v(3), 0, true)], &[3], [3, 1, 1]),
        launch("d", &[(v(3), 0, false), (v(4), 0, true)], &[4], [4, 1, 1]),
    ]
}

fn recorded() -> Vec<konyok_plan::tracecmp::Rec> {
    vec![
        recd("a", &[0, 1], &[1], [1, 1, 1]),
        recd("b", &[1, 2], &[2], [2, 1, 1]),
        recd("c", &[2, 1], &[3], [3, 1, 1]),
        recd("d", &[1, 2], &[4], [4, 1, 1]),
    ]
}

fn fails(p: &[konyok_ir::Launch], r: &[konyok_plan::tracecmp::Rec], what: &str) {
    let e = err_text(same(p, r));
    assert!(e.contains(what), "{what}: {e}");
}

#[test]
fn equal_up_to_renaming() {
    same(&planned(), &recorded()).unwrap();
    same(&[], &[]).unwrap();
}

#[test]
fn offsets_are_distinct_references() {
    let p = [
        launch("a", &[(v(1), 0, true), (v(1), 64, true)], &[], [1, 1, 1]),
        launch("b", &[(v(1), 64, false), (v(1), 0, false)], &[], [1, 1, 1]),
    ];
    let r = [
        recd("a", &[0, 1], &[], [1, 1, 1]),
        recd("b", &[1, 0], &[], [1, 1, 1]),
    ];
    same(&p, &r).unwrap();
}

#[test]
fn length() {
    fails(&planned()[..3], &recorded(), "len");
}

#[test]
fn fields_name_first_line() {
    let mut r = recorded();
    r[1].grid = [9, 1, 1];
    r[2].grid = [9, 1, 1];
    fails(&planned(), &r, "launch 1: grid");
    let mut r = recorded();
    r[2].name = "x".into();
    fails(&planned(), &r, "launch 2: name");
    let mut r = recorded();
    r[3].threads = 64;
    fails(&planned(), &r, "launch 3: threads");
    let mut r = recorded();
    r[0].params = vec![];
    fails(&planned(), &r, "launch 0: params");
    let mut r = recorded();
    r[1].bufs.push(3);
    fails(&planned(), &r, "launch 1: arity");
}

#[test]
fn reference_maps_to_one_recorded_id() {
    let mut r = recorded();
    r[1].bufs = vec![2, 1];
    fails(&planned(), &r, "launch 1: buf");
}

#[test]
fn read_must_see_its_last_write() {
    let mut p = planned();
    p[3] = launch("d", &[(v(1), 0, false), (v(4), 0, true)], &[4], [4, 1, 1]);
    fails(&p, &recorded(), "launch 3: read");
}
