// SPDX-License-Identifier: Apache-2.0

//! How the rows of a shared call go to drafts (`draft_share`), with times made up by the test.

#![allow(clippy::unwrap_used)]

use konyok_cache::draft_share::{
    Ask, DraftShare, DraftShares, LEARN_EVERY, LEARN_SELDOM, RowTimes,
};

fn ask(chances: &[f64]) -> Ask {
    Ask {
        most: chances.len(),
        chances: Some(chances.to_vec()),
    }
}

/// A share that knows calls of `start + each * rows` seconds and free drafts.
fn timed(start: f64, each: f64) -> DraftShare {
    let mut share = DraftShare::default();
    for rows in 1..=64 {
        share.calls.record(rows, start + each * rows as f64);
    }
    share
}

/// The likeliest drafts of all requests come first, a request's own in order.
#[test]
fn rows_go_to_the_drafts_most_likely_kept() {
    let asks = [ask(&[0.9, 0.8, 0.7]), ask(&[0.3, 0.1]), ask(&[0.75])];
    let mut share = timed(1.0, 0.0);
    assert_eq!(share.grant(&asks, 3), [0, 0, 0]);
    assert_eq!(share.grant(&asks, 4), [1, 0, 0]);
    assert_eq!(share.grant(&asks, 6), [2, 0, 1]);
    assert_eq!(share.grant(&asks, 64), [3, 2, 1]);
}

/// The dearer a row, the fewer drafts: only those that raise the tokens per second.
#[test]
fn a_draft_must_pay_for_its_row() {
    let asks = [ask(&[0.9, 0.5, 0.2]), ask(&[0.6, 0.1])];
    assert_eq!(timed(1.0, 0.0).grant(&asks, 64), [3, 2]);
    assert_eq!(timed(1.0, 1.0).grant(&asks, 64), [1, 0]);
    assert_eq!(timed(0.0, 1.0).grant(&asks, 64), [0, 0]);
}

/// The time the draft source takes counts too.
#[test]
fn slow_passes_stop_drafts() {
    let asks = [ask(&[0.6]), ask(&[0.6])];
    let mut share = timed(1.0, 0.0);
    assert_eq!(share.grant(&asks, 8), [1, 1]);
    share.passes.record(1, 2.0);
    share.passes.record(2, 2.0);
    assert_eq!(share.grant(&asks, 8), [0, 0]);
}

/// Times that change change the answer: the last few count.
#[test]
fn new_times_replace_old_ones() {
    let asks = [ask(&[0.6])];
    let mut share = timed(0.0, 1.0);
    assert_eq!(share.grant(&asks, 8), [0]);
    for _ in 0..5 {
        share.calls.record(1, 1.0);
        share.calls.record(2, 1.0);
    }
    assert_eq!(share.grant(&asks, 8), [1]);
}

/// A request that does not say its chances drafts while there are rows, before the others.
#[test]
fn a_fixed_number_of_drafts_is_not_weighed() {
    let fixed = Ask {
        most: 3,
        chances: None,
    };
    let mut share = timed(0.0, 1.0);
    assert_eq!(share.grant(&[ask(&[0.9]), fixed.clone()], 64), [0, 3]);
    assert_eq!(share.grant(&[ask(&[0.9]), fixed], 4), [0, 2]);
}

/// With nothing timed a plain call comes first, then one draft each; both make times.
#[test]
fn unknown_times_are_learned() {
    let asks = [ask(&[0.9, 0.8]), ask(&[0.9, 0.8])];
    let mut share = DraftShare::default();
    assert_eq!(share.grant(&asks, 8), [0, 0]);
    share.calls.record(2, 1.0);
    assert_eq!(share.grant(&asks, 8), [1, 1]);
    share.calls.record(4, 1.0);
    assert_eq!(share.grant(&asks, 8), [2, 2]);
}

/// The calls out of `calls` that got drafts.
fn drafting(share: &mut DraftShare, asks: &[Ask], calls: usize) -> Vec<usize> {
    let drafts = |share: &mut DraftShare| share.grant(asks, 8).iter().sum::<usize>() > 0;
    (0..calls).filter(|_| drafts(share)).collect()
}

/// Requests whose drafts do not pay still try some now and then, or they could never pay again: more
/// and more seldom, and as often as at first once they paid.
#[test]
fn drafts_that_stopped_are_tried_again() {
    let asks = [ask(&[0.5]), ask(&[0.4])];
    let mut share = timed(0.0, 1.0);
    let tried = drafting(&mut share, &asks, 8 * LEARN_SELDOM);
    let waits: Vec<usize> = tried.windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert_eq!(tried[0] + 1, LEARN_EVERY);
    assert!(
        waits.is_sorted() && waits.contains(&LEARN_SELDOM),
        "{waits:?}"
    );
    for rows in 1..=8 {
        for _ in 0..5 {
            share.calls.record(rows, 1.0);
        }
    }
    assert_eq!(drafting(&mut share, &asks, 4).len(), 4);
    for rows in 1..=8 {
        for _ in 0..5 {
            share.calls.record(rows, rows as f64);
        }
    }
    assert!(drafting(&mut share, &asks, LEARN_EVERY).len() == 1);
}

/// Chances the drafts do not live up to count for less, and for as much as they are kept.
#[test]
fn promises_are_held_against_what_was_kept() {
    let asks = [ask(&[0.8]), ask(&[0.8])];
    let mut share = timed(1.0, 0.2);
    assert_eq!(share.grant(&asks, 8), [1, 1]);
    for _ in 0..200 {
        share.judge(1.6, 0);
    }
    assert_eq!(share.grant(&asks, 8), [0, 0]);
    for _ in 0..200 {
        share.judge(1.6, 2);
    }
    assert_eq!(share.grant(&asks, 8), [1, 1]);
    share.judge(f64::NAN, 1);
    share.judge(0.0, 0);
    assert_eq!(share.grant(&asks, 8), [1, 1]);
}

/// No call is wider than its rows and no request gets more than it asked, whatever the chances.
#[test]
fn grants_stay_in_bounds() {
    let odd = [f64::NAN, -1.0, 2.0, f64::INFINITY];
    for requests in 1..20 {
        for rows in 1..40 {
            let asks: Vec<Ask> = (0..requests)
                .map(|request| ask(&odd[..request % 5]))
                .collect();
            let given = timed(1.0, 0.01).grant(&asks, rows);
            assert!(given.iter().sum::<usize>() <= rows.saturating_sub(requests));
            assert!(
                given
                    .iter()
                    .zip(&asks)
                    .all(|(count, ask)| *count <= ask.most)
            );
        }
    }
}

/// Between two timed numbers of rows the time lies on the line; one slow call does not count.
#[test]
fn times_are_medians_on_a_line() {
    let mut times = RowTimes::default();
    times.record(4, 1.0);
    assert_eq!(times.seconds(8), None);
    for seconds in [3.0, 90.0, 3.0] {
        times.record(8, seconds);
    }
    times.record(8, f64::NAN);
    assert_eq!(times.seconds(8), Some(3.0));
    assert_eq!(times.seconds(6), Some(2.0));
    assert_eq!(times.seconds(10), Some(4.0));
    assert!(times.seconds(1).unwrap() >= 0.0);
}

/// `share` with drafts of confidence 0.9 and 0.2 in turn, kept as often as they say, made in `pass`
/// seconds for eight requests.
fn rated(mut share: DraftShare, pass: f64) -> DraftShare {
    for round in 0..200 {
        share.sureness.record(0.9, round % 10 != 0);
        share.sureness.record(0.2, round % 5 == 0);
    }
    share.passes.record(8, pass);
    share
}

/// Confidences are worth what the drafts behind them were.
#[test]
fn a_confidence_counts_for_what_was_kept() {
    let mut share = DraftShare::default();
    assert!((share.sureness.chance(0.8) - 0.8).abs() < 1e-6);
    for _ in 0..300 {
        share.sureness.record(0.8, false);
        share.sureness.record(f32::NAN, true);
    }
    assert!(share.sureness.chance(0.8) < 0.1);
    assert!((share.sureness.chance(0.3) - 0.3).abs() < 1e-6);
    assert_eq!(share.sureness.chance(f32::NAN), 0.0);
}

/// Of the drafts made only those worth their row are checked, the surest ones where rows are few.
#[test]
fn only_sure_drafts_are_checked() {
    let share = rated(timed(1.0, 0.1), 0.0);
    let made = [Ok(vec![0.9]), Ok(vec![0.2]), Ok(vec![]), Ok(vec![0.9, 0.2])];
    assert_eq!(share.choose(&made, 64), [1, 0, 0, 1]);
    assert_eq!(share.choose(&made, 5), [1, 0, 0, 0]);
    assert_eq!(share.choose(&made, 4), [0; 4]);
    assert_eq!(timed(0.0, 1.0).choose(&made, 64), [0; 4]);
}

/// A source without confidences, and a request with a fixed number of drafts, are not cut but by the
/// rows; neither is a call whose time nobody knows.
#[test]
fn drafts_that_say_nothing_are_checked() {
    let share = rated(timed(0.0, 1.0), 0.0);
    assert_eq!(share.choose(&[Err(2), Ok(vec![0.9])], 64), [2, 0]);
    assert_eq!(share.choose(&[Err(2), Ok(vec![0.9])], 3), [1, 0]);
    let unknown = DraftShare::default();
    assert_eq!(unknown.choose(&[Ok(vec![0.1]), Ok(vec![0.1])], 64), [1, 1]);
}

/// Every request drafts when the sure half of the drafts pays for making them all, though all of them
/// together would not; a pass that costs more than they bring stops them.
#[test]
fn a_pass_is_made_for_its_sure_drafts() {
    let asks: Vec<Ask> = (0..8).map(|_| ask(&[0.4])).collect();
    let mut blind = timed(1.0, 0.1);
    blind.passes.record(8, 0.1);
    assert_eq!(blind.grant(&asks, 64), [0; 8]);
    assert_eq!(rated(timed(1.0, 0.1), 0.1).grant(&asks, 64), [1; 8]);
    assert_eq!(rated(timed(1.0, 0.1), 0.1).grant(&asks, 10), [1; 8]);
    assert_eq!(rated(timed(1.0, 0.1), 0.5).grant(&asks, 64), [0; 8]);
}

/// The call that learns checks what it made, and after some that brought nothing the share rests.
#[test]
fn a_learning_call_checks_its_drafts() {
    let mut share = rated(timed(0.0, 1.0), 1.0);
    let asks = [ask(&[0.2]), ask(&[0.2])];
    let made = [Ok(vec![0.2]), Ok(vec![0.2])];
    let mut learned = 0;
    assert!(!share.rests());
    for _ in 0..8 * LEARN_EVERY {
        if share.grant(&asks, 8).iter().sum::<usize>() > 0 {
            learned += 1;
            assert!(share.choose(&made, 8).iter().sum::<usize>() > 0);
        }
    }
    assert!(learned > 1 && share.rests());
}

/// How many of 200 calls for 32 requests drafted, once both kinds of call have run in turn: drafts
/// win in calls of the kind `winner` and lose in the others.
fn drafted_calls(winner: bool, kind: bool) -> usize {
    const REQUESTS: usize = 32;
    let asks: Vec<Ask> = (0..REQUESTS).map(|_| ask(&[0.6])).collect();
    let mut shares = DraftShares::default();
    let mut drafted = 0;
    for wave in 0..4 {
        let rounded = (wave % 2 == 0) == kind;
        let share = shares.of(rounded);
        drafted = 0;
        for _ in 0..200 {
            let drafts = share.grant(&asks, 64).iter().sum::<usize>() > 0;
            let seconds = match (drafts, rounded == winner) {
                (false, _) => 0.040,
                (true, true) => 0.045,
                (true, false) => 0.080,
            };
            let tokens = if drafts { 51 } else { REQUESTS };
            share.outcomes.record(REQUESTS, drafts, tokens, seconds);
            drafted += usize::from(drafts);
        }
    }
    drafted
}

/// Drafts that lose in exact calls stay on in rounded ones, and the other way round.
#[test]
fn exact_and_rounded_calls_keep_their_own_records() {
    for winner in [true, false] {
        assert!(drafted_calls(winner, !winner) > 180);
        assert!(drafted_calls(winner, winner) < 20);
    }
}
