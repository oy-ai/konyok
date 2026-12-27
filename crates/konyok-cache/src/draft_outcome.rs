// SPDX-License-Identifier: Apache-2.0

//! Whether shared calls are better with drafts or without, by what the calls gave.
//!
//! [`crate::draft_share`] estimates how many drafts pay from times and chances. An estimate can stay
//! wrong, since the side it turns down does not run and is not timed again. Here the tokens per second
//! of both sides are measured at each number of requests. The better side runs; the other one is tried
//! as often as a small share of the tokens pays for.

use std::collections::{BTreeMap, VecDeque};

/// The last calls of a side that count, and those that are left of it when it is tried again.
const WINDOW: usize = 32;
const OLD: usize = 8;
/// Calls after which a side is known: one that also built a kernel does not decide.
const ENOUGH: usize = 4;
/// Calls of a try. How many drafts are kept differs from call to call, so drafts are tried longer.
const DRAFTED_TRY: usize = 8;
const PLAIN_TRY: usize = 4;
/// Calls between two tries, however little they cost.
const PAUSE: usize = 32;
/// The share of all tokens that repeated tries may cost.
const PRICE: f64 = 0.003;
/// How much better the other side must be to take over, beyond the spread of its calls: equal sides do
/// not take turns, and a few lucky drafts do not decide.
const MARGIN: f64 = 1.01;
/// Plain calls in a row after which the requests need not keep a draft source's state.
const REST: usize = 64;

/// What the last calls of one side gave: tokens and seconds.
#[derive(Debug, Clone, Default)]
struct Side {
    calls: VecDeque<(f64, f64)>,
}

impl Side {
    fn record(&mut self, tokens: usize, seconds: f64) {
        if self.calls.len() == WINDOW {
            self.calls.pop_front();
        }
        self.calls.push_back((tokens as f64, seconds));
    }

    fn forget(&mut self) {
        let old = self.calls.len().saturating_sub(OLD);
        self.calls.drain(..old);
    }

    /// Tokens per second once it is known: the mean tokens in the median time, which ignores a call
    /// that waited for another program.
    fn rate(&self) -> Option<f64> {
        if self.calls.len() < ENOUGH {
            return None;
        }
        let mut seconds: Vec<f64> = self.calls.iter().map(|call| call.1).collect();
        seconds.sort_by(f64::total_cmp);
        let tokens: f64 = self.calls.iter().map(|call| call.0).sum();
        Some(tokens / self.calls.len() as f64 / seconds[seconds.len() / 2])
    }

    /// The standard error of the mean tokens of a call, as a part of them.
    fn spread(&self) -> f64 {
        let count = self.calls.len() as f64;
        let mean = self.calls.iter().map(|call| call.0).sum::<f64>() / count;
        let squares: f64 = self.calls.iter().map(|call| (call.0 - mean).powi(2)).sum();
        (squares / (count - 1.0) / count).sqrt() / mean
    }
}

/// Both sides at one number of requests.
#[derive(Debug, Clone, Default)]
struct Contest {
    plain: Side,
    drafted: Side,
    /// The side that runs is the one with drafts.
    drafts: bool,
    /// Calls left of a try of the other side, and calls since the last one.
    trying: usize,
    waited: usize,
    /// The last change of sides rests on calls that may have waited for a kernel: the side that lost
    /// is tried once more, by new calls alone and whatever the old ones say it costs.
    unsure: bool,
}

impl Contest {
    fn starting(drafts: bool) -> Contest {
        Contest {
            drafts,
            ..Contest::default()
        }
    }

    fn side(&mut self, drafts: bool) -> &mut Side {
        if drafts {
            &mut self.drafted
        } else {
            &mut self.plain
        }
    }

    /// The other side's tokens per second as a part of the running one's.
    fn compared(&self) -> Option<f64> {
        let (plain, drafted) = (self.plain.rate()?, self.drafted.rate()?);
        Some(if self.drafts {
            plain / drafted
        } else {
            drafted / plain
        })
    }

    /// Whether the other side is surely the better one.
    fn lost(&self) -> bool {
        let spread = self.plain.spread() + self.drafted.spread();
        self.compared().is_some_and(|other| other > MARGIN + spread)
    }

    fn try_calls(&self) -> usize {
        if self.drafts { PLAIN_TRY } else { DRAFTED_TRY }
    }
}

/// What the next call does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Turn {
    /// It makes drafts.
    pub drafts: bool,
    /// It is a try of the side that does not run.
    pub tried: bool,
}

/// What calls with and without drafts gave, by their number of requests.
#[derive(Debug, Clone, Default)]
pub struct Outcomes {
    contests: BTreeMap<usize, Contest>,
    /// Tokens of all calls, and those that repeated tries cost.
    tokens: f64,
    spent: f64,
    /// Calls in a row at numbers of requests where drafts are known to lose.
    plain: usize,
}

impl Outcomes {
    /// A call for `requests` requests gave `tokens` in `seconds`, the making of its drafts included.
    pub fn record(&mut self, requests: usize, drafted: bool, tokens: usize, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        self.tokens += tokens as f64;
        self.contests
            .entry(requests)
            .or_insert_with(|| Contest::starting(drafted))
            .side(drafted)
            .record(tokens, seconds);
    }

    /// The contest nearest to `requests` that `allowed` takes.
    fn nearest(&self, requests: usize, allowed: impl Fn(&Contest) -> bool) -> Option<usize> {
        let found = self.contests.iter().filter(|one| allowed(one.1));
        found
            .map(|one| *one.0)
            .min_by_key(|other| other.abs_diff(requests))
    }

    /// What the next call for `requests` requests does. A number of requests that never ran starts with
    /// the side of the nearest one. `None`: no call ran yet.
    pub fn next(&mut self, requests: usize) -> Option<Turn> {
        let like = self.nearest(requests, |_| true)?;
        let drafts = self.contests.get(&like)?.drafts;
        let known = self
            .nearest(requests, |other| other.compared().is_some())
            .filter(|other| 8 * other.abs_diff(requests) <= requests)
            .and_then(|other| self.contests.get(&other)?.compared());
        let follow = self
            .nearest(requests, |other| other.compared().is_some())
            .and_then(|other| Some(self.contests.get(&other)?.drafts));
        let contest = self
            .contests
            .entry(requests)
            .or_insert_with(|| Contest::starting(drafts));
        if contest.trying == 0 && contest.compared().is_none() {
            contest.drafts = follow.unwrap_or(contest.drafts);
        }
        if contest.trying == 0 && contest.lost() {
            contest.drafts = !contest.drafts;
            contest.waited = 0;
            contest.unsure = true;
        }
        let compared = contest.compared().or(known);
        let settled = compared.is_some() && !contest.drafts;
        self.plain = if settled { self.plain + 1 } else { 0 };
        if contest.trying > 0 {
            contest.trying -= 1;
            return Some(Turn {
                drafts: !contest.drafts,
                tried: true,
            });
        }
        contest.waited += 1;
        let calls = contest.try_calls();
        let cost = compared.map_or(0.0, |other| {
            (1.0 - other).max(0.0) * (calls * requests) as f64
        });
        let due = match compared {
            None => contest.waited > ENOUGH,
            Some(_) => {
                contest.waited > PAUSE
                    && (contest.unsure || self.spent + cost <= PRICE * self.tokens)
            }
        };
        if due {
            contest.waited = 0;
            contest.trying = calls - 1;
            let other = !contest.drafts;
            if contest.unsure {
                contest.unsure = false;
                contest.side(other).calls.clear();
            } else {
                self.spent += cost;
                contest.side(other).forget();
            }
        }
        Some(Turn {
            drafts: contest.drafts != due,
            tried: due,
        })
    }

    /// Whether drafts lost for so long that the requests need not keep a draft source's state.
    pub fn rests(&self) -> bool {
        self.plain > REST
    }
}
