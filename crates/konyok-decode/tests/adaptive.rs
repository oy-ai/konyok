// SPDX-License-Identifier: Apache-2.0

//! konyok-modeldef S01: `konyok_decode::adaptive::Adaptive`, the one adaptive draft length (the cost
//! model of `stream.rs`'s `Adapt` + qwen4exp's `AdaptiveK`). `s01a_*`: the module's behaviour
//! (numbers from the code it moves, priors 17 ms + 5 ms per extra verify token, 3 ms draft,
//! acceptance 0.6); `s01b_*`: `Stream` uses it instead of its private copy.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_decode::adaptive::{Adaptive, Record};
use konyok_mdf::resolved::Spec;
use konyok_mdf::schema::SpecMode;

fn spec(adaptive: bool, n_min: u32, n_max: u32, p_min: f64) -> Spec {
    Spec {
        mode: SpecMode::Drafter,
        n_max,
        n_min,
        adaptive,
        p_min,
    }
}

fn miss(a: &mut Adaptive) {
    a.record(&Record {
        full: &[1, 2, 3],
        target: &[9, 9, 9, 9],
        drafted: 3,
        accepted: 0,
        verify_s: 0.03,
        ngram: false,
    });
}

#[test]
fn s01a_bad_spec_is_clamped() {
    let mut a = Adaptive::new(&spec(false, 1, 0, 0.0));
    assert_eq!(
        (a.spec().n_min, a.spec().n_max),
        (1, 1),
        "S01a: n_max at least 1"
    );
    assert_eq!(a.want(7), 1);
    let b = Adaptive::new(&spec(true, 5, 4, 0.0));
    assert_eq!(
        (b.spec().n_min, b.spec().n_max),
        (4, 4),
        "S01a: n_min at most n_max"
    );
    assert_eq!(b.k(), 4);
}

#[test]
fn s01a_want_from_the_priors() {
    let mut a = Adaptive::new(&spec(true, 1, 4, 0.0));
    assert_eq!(a.want(7), 2, "S01a: Adapt::want_draft on the priors");
    assert_eq!(a.skip, 0);
    let mut b = Adaptive::new(&spec(false, 1, 4, 0.0));
    assert_eq!(b.want(7), 4);
    assert_eq!(b.want(3), 3);
}

#[test]
fn s01a_draft_len_cuts_and_picks() {
    let a = Adaptive::new(&spec(false, 1, 4, 0.5));
    assert_eq!(a.draft_len(&[0.9, 0.4, 0.9]), 1);
    assert_eq!(a.draft_len(&[0.9, f32::NAN, 0.9]), 1);
    assert_eq!(a.draft_len(&[0.9, 0.8]), 2);
    let a = Adaptive::new(&spec(false, 1, 4, 0.0));
    assert_eq!(a.draft_len(&[0.1, f32::NAN, 0.0]), 3, "no p_min: no cut");
    let a = Adaptive::new(&spec(true, 1, 4, 0.0));
    assert_eq!(a.draft_len(&[1.0; 4]), 3);
    assert_eq!(a.draft_len(&[1.0, 1.0]), 2);
    assert_eq!(a.draft_len(&[]), 0);
    assert_eq!(a.draft_len(&[1.0, f32::NAN]), 2);
}

#[test]
fn s01a_misses_back_off() {
    let mut a = Adaptive::new(&spec(true, 1, 4, 0.0));
    for _ in 0..10 {
        miss(&mut a);
    }
    assert_eq!(a.want(4), 0);
    assert_eq!(a.skip, 2);
    assert_eq!(a.want(4), 0);
    assert_eq!(a.want(4), 0);
    assert_eq!(a.skip, 0);
    assert_eq!(a.want(4), 0);
    assert_eq!(a.skip, 4);
}

#[test]
fn a_timed_plain_step_does_not_shut_out_untimed_drafts() {
    let mut a = Adaptive::new(&spec(true, 1, 3, 0.0));
    for (rows, seconds, next) in [(1, 0.005, 1), (2, 0.006, 2), (3, 0.007, 3), (4, 0.008, 1)] {
        for _ in 0..2 {
            a.note_draft(rows - 1, 0.0005 * (rows - 1) as f64);
            a.note_verify(rows, seconds);
        }
        assert_eq!(a.want(3), next, "after {rows} rows");
    }
    for _ in 0..10 {
        a.note_draft(3, 0.0015);
    }
    assert!(a.want(3) > 0);
}

/// The first call of a kind may also have built its kernels: it alone decides nothing.
#[test]
fn one_slow_call_is_no_time_yet() {
    let mut a = Adaptive::new(&spec(true, 1, 1, 0.0));
    a.note_verify(1, 0.007);
    assert!(!a.timed(1));
    a.note_verify(1, 0.007);
    assert!(a.timed(1));
    assert_eq!(a.want(1), 1);
    a.note_draft(1, 0.4);
    assert_eq!(a.draft_len(&[0.9]), 1);
    a.note_verify(2, 0.5);
    assert_eq!(a.want(1), 1);
    a.note_draft(1, 0.001);
    a.note_verify(2, 0.0082);
    assert_eq!(a.want(1), 1);
}

#[test]
fn s01a_verify_times_steer_the_length() {
    let mut a = Adaptive::new(&spec(true, 1, 7, 0.0));
    a.note_verify(1, 0.020);
    a.note_verify(2, 0.020);
    a.note_verify(3, 0.080);
    a.note_draft(1, 0.001);
    assert_eq!(a.want(7), 1);
}

/// Two drafts take twice the time of one: at the same chances the shorter length can be the better one,
/// whichever was made last.
#[test]
fn every_draft_length_has_its_own_time() {
    let mut a = Adaptive::new(&spec(true, 1, 3, 0.0));
    for (rows, seconds) in [(1, 0.007), (2, 0.0082), (3, 0.0098), (4, 0.0117)] {
        a.note_verify(rows, seconds);
    }
    a.note_draft(1, 0.001);
    assert_eq!(a.want(3), 1);
    for _ in 0..20 {
        a.note_draft(3, 0.0029);
    }
    assert_eq!(a.want(3), 1);
    a.note_draft(2, 0.0002);
    assert_eq!(a.want(3), 2);
}

#[test]
fn s01a_ngram_k_follows_adaptive_k() {
    let mut a = Adaptive::new(&spec(true, 1, 4, 0.0));
    assert_eq!(a.k(), 2);
    let ng = |a: &mut Adaptive, d: usize, acc: usize| {
        a.record(&Record {
            full: &[],
            target: &[],
            drafted: d,
            accepted: acc,
            verify_s: 0.02,
            ngram: true,
        });
    };
    ng(&mut a, 2, 2);
    assert_eq!(a.k(), 3);
    ng(&mut a, 3, 3);
    ng(&mut a, 4, 4);
    assert_eq!(a.k(), 4, "capped at n_max");
    ng(&mut a, 4, 0);
    assert_eq!(a.k(), 1, "accepted + 1, at least n_min");
    ng(&mut a, 0, 0);
    assert_eq!(a.k(), 1, "no draft: unchanged");
    let b = Adaptive::new(&spec(true, 3, 9, 0.0));
    assert_eq!(b.k(), 3, "kmax.min(kmin.max(2)), kmax = n_max.min(7)");
}

#[test]
fn s01b_stream_uses_adaptive() {
    let src = include_str!("../src/stream.rs");
    assert!(
        !src.contains("struct Adapt {"),
        "S01b: stream.rs still has its private Adapt; use konyok_decode::adaptive::Adaptive"
    );
    assert!(
        src.contains("Adaptive"),
        "S01b: stream.rs does not use Adaptive"
    );
}
