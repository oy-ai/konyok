// SPDX-License-Identifier: Apache-2.0

//! The choice between shared calls with drafts and without, replayed with the times and the kept
//! drafts measured on a Mac.

#![allow(clippy::unwrap_used, clippy::panic)]

use konyok_cache::draft_outcome::Outcomes;
use konyok_cache::draft_share::{Ask, DraftShare};

/// Measured milliseconds of calls by their rows.
const CALLS: [(usize, f64); 12] = [
    (2, 7.8),
    (4, 10.0),
    (8, 15.7),
    (12, 22.0),
    (16, 27.4),
    (23, 38.9),
    (32, 39.9),
    (46, 45.0),
    (64, 49.5),
    (80, 58.0),
    (104, 67.8),
    (120, 70.5),
];

fn between(points: &[(usize, f64)], rows: usize) -> f64 {
    let after = points.iter().position(|point| point.0 >= rows).unwrap();
    let ((low, start), (high, end)) = (points[after.saturating_sub(1)], points[after]);
    let part = (rows - low.min(rows)) as f64 / (high - low).max(1) as f64;
    start + (end - start) * part
}

/// A Mac that decodes for some requests: the times it takes, and the drafts it keeps of those checked.
#[derive(Clone)]
struct Mac {
    share: DraftShare,
    /// Requests, milliseconds of a call that drafts for all of them, the part of its drafts kept.
    drafted: Vec<(usize, f64, f64)>,
    calls: usize,
}

const MEASURED: [(usize, f64, f64); 5] = [
    (8, 25.2, 0.42),
    (16, 39.8, 0.28),
    (23, 38.3, 0.21),
    (32, 50.6, 0.60),
    (64, 72.5, 0.64),
];

impl Mac {
    fn new() -> Mac {
        Mac {
            share: DraftShare::default(),
            drafted: MEASURED.to_vec(),
            calls: 0,
        }
    }

    /// Tokens and seconds of a call for `requests` with `made` drafts, apart from what differs from
    /// call to call.
    fn mean(&self, requests: usize, made: usize) -> (f64, f64) {
        let plain = between(&CALLS, requests);
        if made == 0 {
            return (requests as f64, plain / 1e3);
        }
        let near = self.drafted.iter();
        let (of, full, part) = *near.min_by_key(|one| one.0.abs_diff(requests)).unwrap();
        let share = made as f64 / requests as f64;
        let extra = (full - between(&CALLS, of)) * share;
        let kept = part * made.min(120 - requests) as f64;
        (requests as f64 + kept, (plain + extra) / 1e3)
    }

    /// One call as the scheduler makes it: whether it drafted, its tokens and its seconds.
    fn call(&mut self, requests: usize) -> (bool, f64, f64) {
        let chance = self.mean(requests, requests).0 / requests as f64 - 1.0;
        let ask = Ask {
            most: 1,
            chances: Some(vec![chance]),
        };
        let made: usize = self.share.grant(&vec![ask; requests], 120).iter().sum();
        self.calls += 1;
        let (tokens, seconds) = self.mean(requests, made);
        let swing = [0.0, 0.6, -0.4, 0.3, -0.6, 0.5, -0.3, -0.1][self.calls * 5 % 8];
        let kept = ((tokens - requests as f64) * (1.0 + swing)).round();
        let slow = if self.calls % 41 == 40 { 6.0 } else { 1.0 };
        self.ran(requests, made, requests + kept as usize, seconds * slow);
        (made > 0, tokens, seconds)
    }

    fn ran(&mut self, requests: usize, made: usize, tokens: usize, seconds: f64) {
        self.share.calls.record((requests + made).min(120), seconds);
        self.share
            .outcomes
            .record(requests, made > 0, tokens, seconds);
    }

    /// How many of `count` calls drafted, and their tokens per second.
    fn run(&mut self, requests: usize, count: usize) -> (usize, f64) {
        let calls: Vec<(bool, f64, f64)> = (0..count).map(|_| self.call(requests)).collect();
        let tokens: f64 = calls.iter().map(|call| call.1).sum();
        let seconds: f64 = calls.iter().map(|call| call.2).sum();
        (calls.iter().filter(|call| call.0).count(), tokens / seconds)
    }

    fn rate(&self, requests: usize, drafts: bool) -> f64 {
        let (tokens, seconds) = self.mean(requests, if drafts { requests } else { 0 });
        tokens / seconds
    }

    fn best(&self, requests: usize) -> f64 {
        self.rate(requests, false).max(self.rate(requests, true))
    }
}

/// The starts of the measured servers. In one the first plain call for 8 and for 16 requests was slow
/// and drafts ran from then on; in one no call was wider than 64 rows, and drafts never ran for 64.
fn starts() -> [Mac; 3] {
    let mut slow = Mac::new();
    for requests in 2..8 {
        slow.ran(requests, 0, requests, between(&CALLS, requests) / 1e3);
    }
    slow.ran(8, 0, 8, 0.1456);
    slow.ran(16, 0, 16, 0.5679);
    slow.ran(8, 8, 11, 0.0252);
    slow.ran(16, 16, 20, 0.0398);
    let mut narrow = Mac::new();
    for requests in 2..=64 {
        narrow.ran(requests, 0, requests, between(&CALLS, requests) / 1e3);
    }
    [Mac::new(), slow, narrow]
}

/// From every start plain calls run for 8 and 16 requests and drafts for 23, 32 and 64, and with all
/// tries the server is at most 1 % slower than the better side.
#[test]
fn the_better_side_runs_from_every_start() {
    for (place, start) in starts().iter().enumerate() {
        for (requests, drafts) in [(8, false), (16, false), (23, true), (32, true), (64, true)] {
            let mut mac = start.clone();
            mac.run(requests, 40);
            let (drafted, rate) = mac.run(requests, 600);
            let wrong = if drafts { 600 - drafted } else { drafted };
            let best = mac.best(requests);
            assert!(
                wrong < 60 && rate > 0.99 * best,
                "start {place}, {requests} requests: {drafted} of 600 drafted, {rate} of {best}"
            );
        }
    }
}

/// The measured waves one after the other on one server.
#[test]
fn waves_of_other_sizes_do_not_mislead() {
    let mut mac = Mac::new();
    for round in 0..3 {
        for requests in [8, 16, 23, 32, 64, 16, 64, 8] {
            mac.run(requests, 40);
            let (drafted, rate) = mac.run(requests, 200);
            let best = mac.best(requests);
            assert!(
                rate > 0.98 * best,
                "round {round}, {requests} requests: {drafted} of 200 drafted, {rate} of {best}"
            );
        }
    }
}

/// While the number of requests changes with every call the sides do not take turns: at each number
/// the losing side gets tries of a few calls and never stays, and all that costs less than 1 %.
#[test]
fn a_changing_number_of_requests_does_not_flip_the_side() {
    let around = |call: usize, middle: usize| middle - 3 + call * 5 % 7;
    for (middle, wins) in [(12, false), (60, true)] {
        let mut mac = Mac::new();
        for call in 0..400 {
            mac.call(around(call, middle));
        }
        let mut runs = std::collections::BTreeMap::new();
        let (mut longest, mut tokens, mut best) = (0, 0.0, 0.0);
        for call in 0..1400 {
            let requests = around(call, middle);
            let (drafted, got, seconds) = mac.call(requests);
            let run = runs.entry(requests).or_insert(0);
            *run = if drafted == wins { 0 } else { *run + 1 };
            longest = longest.max(*run);
            tokens += got;
            best += mac.best(requests) * seconds;
        }
        assert!(
            longest <= 8,
            "about {middle}: {longest} calls of the losing side"
        );
        assert!(tokens > 0.99 * best, "about {middle}: {tokens} of {best}");
    }
}

/// A side that got better takes over, however long it lost.
#[test]
fn a_change_is_noticed() {
    let mut mac = Mac::new();
    mac.run(16, 4000);
    assert!(mac.share.rests());
    mac.drafted = vec![(16, 28.0, 0.28)];
    mac.run(16, 4000);
    let (drafted, _) = mac.run(16, 400);
    assert!(drafted > 360 && !mac.share.rests(), "{drafted} of 400");
}

/// Times that are none change nothing.
#[test]
fn a_call_without_a_time_does_not_count() {
    let mut outcomes = Outcomes::default();
    for seconds in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        outcomes.record(8, true, 9, seconds);
    }
    assert_eq!(outcomes.next(8), None);
}
