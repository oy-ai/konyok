// SPDX-License-Identifier: Apache-2.0

//! `arena::colour_tied`: in-place writers share their input's slot.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_plan::arena::{colour, colour_tied};

fn slots(key: &[u64], bytes: &[u64], live: &[(u32, u32)], tie: &[Option<usize>]) -> Vec<u32> {
    colour_tied(key, bytes, live, tie)
        .slot
        .iter()
        .map(|s| s[0])
        .collect()
}

#[test]
fn no_ties_is_colour() {
    let (k, b, l) = (
        [1, 1, 1, 2],
        [10, 20, 30, 40],
        [(0, 1), (2, 3), (1, 2), (0, 3)],
    );
    assert_eq!(colour_tied(&k, &b, &l, &[]), colour(&k, &b, &l));
    assert_eq!(colour_tied(&k, &b, &l, &[None; 4]), colour(&k, &b, &l));
}

#[test]
fn in_place_output_takes_the_input_slot() {
    assert_eq!(slots(&[7, 7], &[8, 8], &[(0, 1), (1, 2)], &[]), [0, 1]);
    let a = colour_tied(&[7, 7], &[8, 16], &[(0, 1), (1, 2)], &[None, Some(0)]);
    assert_eq!(a.slot, [[0, u32::MAX], [0, u32::MAX]]);
    assert_eq!(a.bytes, [16]);
}

#[test]
fn group_range_blocks_reuse() {
    assert_eq!(
        slots(
            &[1, 1, 1, 1],
            &[4, 4, 4, 4],
            &[(0, 1), (1, 3), (2, 2), (4, 4)],
            &[None, Some(0), None, None]
        ),
        [0, 0, 1, 0]
    );
}

#[test]
fn chains_and_out_of_range() {
    assert_eq!(
        slots(
            &[1, 1, 1, 1],
            &[4, 4, 4, 4],
            &[(0, 1), (1, 2), (2, 3), (3, 3)],
            &[None, Some(0), Some(1), Some(9)]
        ),
        [0, 0, 0, 1]
    );
}
