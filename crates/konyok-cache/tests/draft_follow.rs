// SPDX-License-Identifier: Apache-2.0

//! A number of requests that never compared calls with and without drafts follows the nearest one that
//! did, so the end of a wave does not draft where its beginning found drafts too slow.

use konyok_cache::draft_outcome::{Outcomes, Turn};

/// Requests of a wave at its beginning.
const WIDE: usize = 32;
/// Calls at each number of requests while a wave ends.
const EACH: usize = 3;

/// A call in exact mode: a drafted one takes twice as long and keeps six drafts of ten.
fn call(outcomes: &mut Outcomes, requests: usize, drafts: bool) {
    let (tokens, milliseconds) = if drafts {
        (requests + requests * 6 / 10, 3.2 * requests as f64)
    } else {
        (requests, 1.6 * requests as f64)
    };
    outcomes.record(requests, drafts, tokens, milliseconds / 1e3);
}

fn turns(outcomes: &mut Outcomes, requests: usize, count: usize) -> Vec<Turn> {
    (0..count)
        .filter_map(|_| {
            let turn = outcomes.next(requests)?;
            call(outcomes, requests, turn.drafts);
            Some(turn)
        })
        .collect()
}

/// The end of a wave: how many of its calls drafted without being a try.
fn ending(outcomes: &mut Outcomes) -> usize {
    (1..WIDE)
        .rev()
        .flat_map(|requests| turns(outcomes, requests, EACH))
        .filter(|turn| turn.drafts && !turn.tried)
        .count()
}

/// A server whose first wave drafted all the time, then found plain calls better at [`WIDE`].
fn after_a_drafted_wave() -> Outcomes {
    let mut outcomes = Outcomes::default();
    for requests in (1..=WIDE).rev() {
        call(&mut outcomes, requests, true);
    }
    turns(&mut outcomes, WIDE, 80);
    let last = turns(&mut outcomes, WIDE, 20);
    assert!(last.iter().all(|turn| !turn.drafts || turn.tried));
    outcomes
}

#[test]
fn the_end_of_a_wave_follows_its_beginning() {
    let mut outcomes = after_a_drafted_wave();
    assert_eq!(ending(&mut outcomes), 0);
}

/// The second wave after that one does not draft at its end either.
#[test]
fn a_later_wave_does_not_go_back() {
    let mut outcomes = after_a_drafted_wave();
    ending(&mut outcomes);
    turns(&mut outcomes, WIDE, 60);
    assert_eq!(ending(&mut outcomes), 0);
}

/// Where both sides were compared, the own result counts and not the neighbour's.
#[test]
fn a_compared_number_keeps_its_own_side() {
    let mut outcomes = after_a_drafted_wave();
    for _ in 0..8 {
        outcomes.record(16, true, 26, 0.020);
        outcomes.record(16, false, 16, 0.026);
    }
    let turns: Vec<Turn> = (0..8).filter_map(|_| outcomes.next(16)).collect();
    assert!(
        turns.iter().any(|turn| turn.drafts && !turn.tried),
        "{turns:?}"
    );
}

/// Milliseconds of the first drafted calls at [`WIDE`] on a Mac, where a call that needs a new kernel
/// waits until it is built.
const COLD: [f64; 5] = [2066.0, 917.0, 566.0, 74.0, 50.0];

/// `count` calls at [`WIDE`] where drafts win by 16 %, the first `cold` drafted ones as slow as in
/// [`COLD`]: how many of them drafted.
fn winning(outcomes: &mut Outcomes, count: usize, cold: usize) -> usize {
    let mut slow = COLD.into_iter().take(cold);
    let mut drafted = 0;
    for _ in 0..count {
        let drafts = outcomes.next(WIDE).is_some_and(|turn| turn.drafts);
        let (tokens, milliseconds) = if drafts {
            (WIDE + 16, slow.next().unwrap_or(49.0))
        } else {
            (WIDE, 38.0)
        };
        outcomes.record(WIDE, drafts, tokens, milliseconds / 1e3);
        drafted += usize::from(drafts);
    }
    drafted
}

/// A server that drafts for 16 requests, and then gets a wave of 32.
fn after_a_smaller_wave() -> Outcomes {
    let mut outcomes = Outcomes::default();
    for _ in 0..40 {
        outcomes.record(16, true, 26, 0.030);
        outcomes.record(16, false, 16, 0.027);
    }
    outcomes
}

/// Calls that waited for a kernel switch drafts off for a moment and not for the waves to come.
#[test]
fn slow_first_calls_do_not_end_drafts() {
    for cold in 0..=COLD.len() {
        let mut outcomes = after_a_smaller_wave();
        winning(&mut outcomes, 100, cold);
        let drafted = winning(&mut outcomes, 100, 0);
        assert!(drafted >= 90, "{cold} slow calls: {drafted} of 100 drafted");
    }
}

/// Where drafts lose, the second look costs one try and is not repeated.
#[test]
fn a_loss_is_checked_once() {
    let mut outcomes = after_a_drafted_wave();
    let tried = turns(&mut outcomes, WIDE, 400);
    let drafted = tried.iter().filter(|turn| turn.drafts).count();
    assert!(drafted <= 16, "{drafted} of 400 drafted");
}
