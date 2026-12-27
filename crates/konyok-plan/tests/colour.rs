// SPDX-License-Identifier: Apache-2.0

//! W2-02: `arena::colour`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_plan::arena::colour;

fn slots(key: &[u64], bytes: &[u64], live: &[(u32, u32)]) -> (Vec<u32>, Vec<u64>) {
    let a = colour(key, bytes, live);
    (a.slot.iter().map(|s| s[0]).collect(), a.bytes)
}

#[test]
fn reuses_lowest_free_slot_of_same_key() {
    assert_eq!(
        slots(
            &[1, 1, 1, 2],
            &[10, 20, 30, 40],
            &[(0, 1), (2, 3), (1, 2), (0, 3)]
        ),
        (vec![0, 0, 1, 2], vec![20, 30, 40])
    );
}

#[test]
fn touching_ranges_overlap() {
    assert_eq!(
        slots(&[7, 7], &[8, 8], &[(0, 2), (2, 3)]),
        (vec![0, 1], vec![8, 8])
    );
}

#[test]
fn lowest_slot_wins() {
    assert_eq!(
        slots(&[1, 1, 1], &[4, 4, 4], &[(0, 0), (0, 1), (2, 2)]),
        (vec![0, 1, 0], vec![4, 4])
    );
}

#[test]
fn part_one_is_none() {
    let a = colour(&[1], &[4], &[(0, 0)]);
    assert_eq!(a.slot, vec![[0, u32::MAX]]);
}

#[test]
fn empty() {
    assert_eq!(slots(&[], &[], &[]), (vec![], vec![]));
}
