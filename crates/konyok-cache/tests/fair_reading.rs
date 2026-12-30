// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Prompts and answers get the same time while both want the device.

use konyok_cache::fair_reading::FairReading;
use std::time::Duration;

const fn milliseconds(count: u64) -> Duration {
    Duration::from_millis(count)
}

#[test]
fn a_long_chunk_is_followed_by_as_much_writing() {
    let mut fair = FairReading::default();
    assert!(fair.may_read(Some(milliseconds(20))));
    fair.read(milliseconds(100));
    let waited = (0..)
        .take_while(|_| !fair.may_read(Some(milliseconds(20))))
        .count();
    assert_eq!(waited, 4);
}

#[test]
fn a_short_chunk_runs_in_every_step() {
    let mut fair = FairReading::default();
    for _ in 0..10 {
        assert!(fair.may_read(Some(milliseconds(1))));
        fair.read(milliseconds(99));
    }
}

#[test]
fn without_answers_prompts_do_not_wait() {
    let mut fair = FairReading::default();
    fair.read(milliseconds(5_000));
    assert!(fair.may_read(None));
    assert!(fair.may_read(Some(milliseconds(1))));
}

#[test]
fn an_answer_alone_pays_with_its_own_rounds() {
    let mut fair = FairReading::default();
    fair.read(milliseconds(100));
    for _ in 0..5 {
        assert!(!fair.may_read(Some(Duration::ZERO)));
        fair.wrote(milliseconds(20));
    }
    assert!(fair.may_read(Some(Duration::ZERO)));
}
