// SPDX-License-Identifier: Apache-2.0

//! BAT-02: `dstep::plan`, the step policy of a device with several sequences
//! ( §5).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_cache::dstep::{Phase, SlotView, Step, plan};

fn dec(slot: usize, want: usize) -> SlotView {
    SlotView {
        slot,
        phase: Phase::Decode,
        want,
    }
}

fn pre(slot: usize, left: usize) -> SlotView {
    SlotView {
        slot,
        phase: Phase::Prefill { left },
        want: 0,
    }
}

fn idle(slot: usize) -> SlotView {
    SlotView {
        slot,
        phase: Phase::Idle,
        want: 0,
    }
}

#[test]
fn nothing_to_do() {
    assert_eq!(plan(&[], 8, None).unwrap(), Step::default());
    assert_eq!(plan(&[idle(0), idle(1)], 8, None).unwrap(), Step::default());
}

#[test]
fn one_slot_keeps_its_drafts() {
    let s = plan(&[dec(0, 3)], 8, None).unwrap();
    assert_eq!(s.calls, [vec![(0, 3)]]);
    assert_eq!(plan(&[dec(0, 20)], 8, None).unwrap().calls, [vec![(0, 7)]]);
}

#[test]
fn drafts_shrink_as_slots_join() {
    let two = plan(&[dec(1, 5), dec(0, 2)], 8, None).unwrap();
    assert_eq!(two.calls, [vec![(0, 2), (1, 3)]]);
    let four: Vec<_> = (0..4).map(|i| dec(i, 3)).collect();
    assert_eq!(
        plan(&four, 8, None).unwrap().calls,
        [vec![(0, 1), (1, 1), (2, 1), (3, 1)]]
    );
    let six: Vec<_> = (0..6).map(|i| dec(i, 3)).collect();
    assert_eq!(
        plan(&six, 8, None).unwrap().calls,
        [(0..6).map(|i| (i, 0)).collect::<Vec<_>>()]
    );
}

#[test]
fn more_slots_than_rows_split_evenly() {
    let ten: Vec<_> = (0..10).map(|i| dec(i, 2)).collect();
    let s = plan(&ten, 8, None).unwrap();
    assert_eq!(s.calls.len(), 2);
    assert_eq!(s.calls[0], (0..5).map(|i| (i, 0)).collect::<Vec<_>>());
    assert_eq!(s.calls[1], (5..10).map(|i| (i, 0)).collect::<Vec<_>>());
    let nine: Vec<_> = (0..9).map(|i| dec(i, 0)).collect();
    let s = plan(&nine, 4, None).unwrap();
    assert_eq!(s.calls.iter().map(Vec::len).collect::<Vec<_>>(), [3, 3, 3]);
    let ten_slots: Vec<_> = (0..10).map(|i| dec(i, 0)).collect();
    let s = plan(&ten_slots, 4, None).unwrap();
    assert_eq!(s.calls.iter().map(Vec::len).collect::<Vec<_>>(), [4, 3, 3]);
}

/// A device that takes wide calls gets every slot in one, with drafts only where a call of eight
/// rows has room for them.
#[test]
fn wide_calls_hold_every_slot() {
    let slots = |count| -> Vec<_> { (0..count).map(|i| dec(i, 5)).collect() };
    for (count, drafts) in [(2, 3), (4, 1), (8, 0), (16, 0), (32, 0)] {
        let want: Vec<_> = (0..count).map(|i| (i, drafts)).collect();
        assert_eq!(plan(&slots(count), 32, None).unwrap().calls, [want]);
    }
    let split = plan(&slots(33), 32, None).unwrap();
    assert_eq!(
        split.calls.iter().map(Vec::len).collect::<Vec<_>>(),
        [17, 16]
    );
}

#[test]
fn prefill_takes_turns() {
    let v = [pre(0, 900), dec(1, 0), pre(3, 10), idle(2), pre(5, 4000)];
    let s = plan(&v, 8, None).unwrap();
    assert_eq!(s.calls, [vec![(1, 0)]]);
    assert_eq!(s.prefill, Some(0));
    assert_eq!(plan(&v, 8, Some(0)).unwrap().prefill, Some(3));
    assert_eq!(plan(&v, 8, Some(3)).unwrap().prefill, Some(5));
    assert_eq!(plan(&v, 8, Some(5)).unwrap().prefill, Some(0));
    assert_eq!(plan(&v, 8, Some(4)).unwrap().prefill, Some(5));
}

#[test]
fn rows_are_bounded() {
    for n in 1..=12 {
        for rows in 1..=9 {
            let v: Vec<_> = (0..n).map(|i| dec(i, i % 5)).collect();
            let s = plan(&v, rows, None).unwrap();
            let mut seen: Vec<usize> = s.calls.iter().flatten().map(|&(slot, _)| slot).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..n).collect::<Vec<_>>(), "every decoding slot once");
            for c in &s.calls {
                assert!(!c.is_empty());
                assert!(
                    c.iter().map(|&(_, d)| 1 + d).sum::<usize>() <= rows,
                    "{c:?} > {rows}"
                );
                assert!(c.windows(2).all(|w| w[0].0 < w[1].0));
            }
        }
    }
}

#[test]
fn bad_input() {
    assert!(plan(&[dec(0, 0)], 0, None).is_err());
    assert!(plan(&[dec(0, 0), pre(0, 3)], 8, None).is_err());
}
