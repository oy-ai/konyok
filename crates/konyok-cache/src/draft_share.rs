// SPDX-License-Identifier: Apache-2.0

//! Which requests of a shared decode call draft, and how many tokens each: every draft is a row of
//! the call, the rows are few, and a call of more rows takes longer.
//!
//! Each request says how likely each of its drafts is kept ([`Ask::chances`], from what its own
//! drafts did so far). The rows go to the likeliest drafts of all requests, and as many are given as
//! make the most tokens per second by the measured times of the calls so far ([`RowTimes`]): there is
//! no table of costs, a device or a kernel that gets faster changes the answer by itself. No plain row
//! waits for a draft.
//!
//! A draft source that says how sure it is of each draft ([`Sureness`]) is asked for the first draft of
//! every request at once, and only the drafts worth their row are checked ([`DraftShare::choose`]).

use crate::draft_outcome::{Outcomes, Turn};
use std::collections::{BTreeMap, VecDeque};

/// Every how many calls that could draft one is spent on learning: on a number of rows that was never
/// timed, or on drafts although none paid lately, since both the times and the requests' texts change.
/// While no draft pays, each such call doubles the wait for the next, up to [`LEARN_SELDOM`].
pub const LEARN_EVERY: usize = 32;
/// The longest wait for the next call spent on learning.
pub const LEARN_SELDOM: usize = 1024;

/// How much of the balance of promised and kept drafts a call leaves to the next.
const MEMORY: f64 = 0.95;
/// Kept drafts the balance starts with, as if promised: a few calls do not turn it.
const FAITH: f64 = 8.0;

/// The last times of one number of rows that count: their median ignores a call that also built a
/// plan or waited for another program.
const KEPT: usize = 5;

/// What a request asks of a call.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ask {
    /// Drafts it takes at most (0: a plain row).
    pub most: usize,
    /// Per draft the chance that it and all before it are kept. `None`: the request does not say, and
    /// gets its drafts before the others while there are rows, whatever they cost.
    pub chances: Option<Vec<f64>>,
}

/// The levels of confidence that are told apart.
const LEVELS: usize = 16;
/// Drafts of a level the source's own word counts for.
const WORD: f64 = 8.0;
/// How much of a level's counts the next draft of it leaves.
const FADE: f64 = 0.998;
/// The last confidences that say what the next drafts will be like, and the fewest that do.
const RECENT: usize = 512;
const ENOUGH: usize = 64;

/// How often the drafts of each confidence were kept: what a source's confidence is worth.
#[derive(Debug, Clone, Default)]
pub struct Sureness {
    kept: [f64; LEVELS],
    made: [f64; LEVELS],
    recent: VecDeque<f32>,
}

impl Sureness {
    fn level(confidence: f32) -> usize {
        ((confidence.clamp(0.0, 1.0) * LEVELS as f32) as usize).min(LEVELS - 1)
    }

    /// A draft of this `confidence`, behind kept ones only, was `kept` or not.
    pub fn record(&mut self, confidence: f32, kept: bool) {
        if !confidence.is_finite() {
            return;
        }
        let level = Sureness::level(confidence);
        self.kept[level] = FADE * self.kept[level] + f64::from(u8::from(kept));
        self.made[level] = FADE * self.made[level] + 1.0;
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(confidence);
    }

    /// The chance that a draft of this `confidence` is kept.
    pub fn chance(&self, confidence: f32) -> f64 {
        if !confidence.is_finite() {
            return 0.0;
        }
        let level = Sureness::level(confidence);
        let word = WORD * f64::from(confidence.clamp(0.0, 1.0));
        (self.kept[level] + word) / (self.made[level] + WORD)
    }

    /// The chances of the next `count` drafts if they are like the last ones, the best first. `None`:
    /// too few were made.
    fn expected(&self, count: usize) -> Option<Vec<f64>> {
        if self.recent.len() < ENOUGH {
            return None;
        }
        let mut chances: Vec<f64> = self.recent.iter().map(|&one| self.chance(one)).collect();
        chances.sort_by(|one, other| other.total_cmp(one));
        let place = |draft: usize| (2 * draft + 1) * chances.len() / (2 * count);
        Some((0..count).map(|draft| chances[place(draft)]).collect())
    }
}

/// Seconds of calls by their number of rows, as measured.
#[derive(Debug, Clone, Default)]
pub struct RowTimes {
    recent: BTreeMap<usize, Vec<f64>>,
}

impl RowTimes {
    /// A call of `rows` rows took `seconds`.
    pub fn record(&mut self, rows: usize, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        let kept = self.recent.entry(rows).or_default();
        if kept.len() == KEPT {
            kept.remove(0);
        }
        kept.push(seconds);
    }

    /// Whether so many calls of `rows` rows were timed that a slow first one does not count.
    fn settled(&self, rows: usize) -> bool {
        self.recent
            .get(&rows)
            .is_some_and(|kept| kept.len() > KEPT / 2)
    }

    /// Whether a call of `rows` rows was timed.
    pub fn timed(&self, rows: usize) -> bool {
        self.recent.contains_key(&rows)
    }

    /// The time of a call of `rows` rows: measured, or on the line through measured ones (the two
    /// around it, else the smallest and the largest). `None` before two numbers of rows were timed.
    pub fn seconds(&self, rows: usize) -> Option<f64> {
        if let Some(kept) = self.recent.get(&rows) {
            return median(kept);
        }
        let below = self.recent.range(..rows).next_back();
        let above = self.recent.range(rows..).next();
        let (low, high) = match (below, above) {
            (Some(low), Some(high)) => (low, high),
            _ => (
                self.recent.first_key_value()?,
                self.recent.last_key_value()?,
            ),
        };
        if low.0 == high.0 {
            return None;
        }
        let (start, end) = (median(low.1)?, median(high.1)?);
        let slope = ((end - start) / (*high.0 as f64 - *low.0 as f64)).max(0.0);
        let least = if rows > *low.0 { start } else { 0.0 };
        Some((start + slope * (rows as f64 - *low.0 as f64)).max(least))
    }

    /// [`RowTimes::seconds`], or the time of the only number of rows timed so far.
    fn about(&self, rows: usize) -> Option<f64> {
        self.seconds(rows)
            .or_else(|| median(self.recent.first_key_value()?.1))
    }
}

fn median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied()
}

/// One draft that could be given: its request, its place among the request's drafts, its chance.
#[derive(Debug, Clone, Copy)]
struct Draft {
    request: usize,
    depth: usize,
    chance: f64,
    /// Its request does not say its chances.
    firm: bool,
}

/// Gives the spare rows of shared calls to drafts, by what the calls before measured.
#[derive(Debug, Clone)]
pub struct DraftShare {
    /// Calls of the model by their rows.
    pub calls: RowTimes,
    /// Passes of the draft source by the requests they draft for.
    pub passes: RowTimes,
    /// What the draft source's confidences are worth.
    pub sureness: Sureness,
    /// What calls with drafts and without gave: it overrules the estimates.
    pub outcomes: Outcomes,
    /// The drafts granted last are to be checked whatever they promise: the call is for learning.
    learning: bool,
    /// Calls that could draft since the last one spent on learning, and how many it waits for.
    waited: usize,
    wait: usize,
    /// Drafts the given ones promised to keep, and how many were kept, the last calls foremost.
    promised: f64,
    kept: f64,
}

impl Default for DraftShare {
    fn default() -> DraftShare {
        DraftShare {
            calls: RowTimes::default(),
            passes: RowTimes::default(),
            sureness: Sureness::default(),
            outcomes: Outcomes::default(),
            learning: false,
            waited: 0,
            wait: LEARN_EVERY,
            promised: FAITH,
            kept: FAITH,
        }
    }
}

/// One [`DraftShare`] for calls that may round their products and one for exact calls: a kind of call
/// takes its own time, so what one gave says nothing about the other.
#[derive(Debug, Clone, Default)]
pub struct DraftShares {
    rounded: DraftShare,
    exact: DraftShare,
}

impl DraftShares {
    /// The share of a call. `rounded`: every request in it takes rounded products.
    pub fn of(&mut self, rounded: bool) -> &mut DraftShare {
        if rounded {
            &mut self.rounded
        } else {
            &mut self.exact
        }
    }
}

impl DraftShare {
    /// The drafts of a call, which promised to keep `promised` of them by the requests' chances, kept
    /// `kept`. The likeliest drafts are given, so the chances that were set too high are given most
    /// often: what was kept corrects them.
    pub fn judge(&mut self, promised: f64, kept: usize) {
        if promised > 0.0 && promised.is_finite() {
            self.promised = MEMORY * self.promised + promised;
            self.kept = MEMORY * self.kept + kept as f64;
        }
    }

    /// Kept drafts per promised one.
    fn trust(&self) -> f64 {
        self.kept / self.promised
    }

    /// Whether drafts did not pay for so long that the requests need not keep a draft source's state.
    pub fn rests(&self) -> bool {
        self.outcomes.rests() || self.wait > 2 * LEARN_EVERY
    }

    /// Drafts per request to make for a call of at most `rows` rows, one of them each request's own.
    /// They may be more than the call has rows for: [`DraftShare::choose`] says which are checked.
    pub fn grant(&mut self, asks: &[Ask], rows: usize) -> Vec<usize> {
        let spare = rows.saturating_sub(asks.len());
        self.learning = false;
        let mut drafts = candidates(asks);
        drafts.truncate(spare);
        let firm = drafts.iter().filter(|draft| draft.firm).count();
        if drafts.len() == firm {
            return granted(asks.len(), &drafts);
        }
        let turn = if firm == 0 {
            self.outcomes.next(asks.len())
        } else {
            None
        };
        match turn {
            Some(Turn { drafts: false, .. }) => vec![0; asks.len()],
            Some(Turn { tried, .. }) => {
                let first: Vec<usize> = asks.iter().map(|ask| ask.most.min(1)).collect();
                let made: usize = first.iter().sum();
                if !tried {
                    let given = self.estimate(asks, spare, &drafts, firm);
                    if given.iter().sum::<usize>() >= made {
                        return given;
                    }
                }
                self.learning = !self.calls.settled(asks.len() + made.min(spare));
                first
            }
            None => self.estimate(asks, spare, &drafts, firm),
        }
    }

    /// The drafts that pay by the times of calls and passes and the requests' chances: the first `firm`
    /// of `drafts` in any case, and as many of the others as give the most tokens per second.
    fn estimate(
        &mut self,
        asks: &[Ask],
        spare: usize,
        drafts: &[Draft],
        firm: usize,
    ) -> Vec<usize> {
        self.waited += 1;
        let learn = self.waited >= self.wait;
        let own = asks.len();
        let rates: Option<Vec<f64>> = (firm..=drafts.len())
            .map(|count| self.rate(own, &drafts[..count]))
            .collect();
        let pays = rates
            .as_ref()
            .map(|rates| best(rates, |_| true).unwrap_or(0));
        let rate = |more: usize| rates.as_ref().map_or(0.0, |rates| rates[more]);
        if firm == 0
            && let Some(more) = pays
            && self
                .choice_rate(asks, spare)
                .is_some_and(|all| all > rate(more))
        {
            (self.wait, self.waited) = (LEARN_EVERY, 0);
            return asks.iter().map(|ask| ask.most.min(1)).collect();
        }
        if pays.is_some_and(|more| more > 0) {
            self.wait = LEARN_EVERY;
        } else if learn {
            self.wait = (2 * self.wait).min(LEARN_SELDOM);
        }
        self.learning = learn || rates.is_none();
        let count = match rates {
            Some(_) if !learn => firm + pays.unwrap_or(0),
            Some(rates) => {
                let untimed = |more: usize| more > 0 && !self.calls.timed(own + firm + more);
                let more = best(&rates, untimed).or_else(|| best(&rates, |more| more > 0));
                firm + more.unwrap_or(0)
            }
            None if self.calls.timed(own + firm) => {
                let first = drafts.iter().filter(|draft| draft.depth == 0).count();
                first.max(firm + 1).min(drafts.len())
            }
            None => firm,
        };
        if learn {
            self.waited = 0;
        }
        granted(own, &drafts[..count])
    }

    /// Expected tokens per second when every request gets a first draft and the best of them are
    /// checked, by the confidences of the last ones.
    fn choice_rate(&self, asks: &[Ask], spare: usize) -> Option<f64> {
        let made = asks.iter().filter(|ask| ask.most > 0).count();
        let pass = self.passes.about(made)?;
        let chances = self.sureness.expected(made)?;
        let mut tokens = asks.len() as f64;
        let mut found: Option<f64> = None;
        for (place, chance) in chances.iter().take(spare).enumerate() {
            tokens += chance;
            let rate = tokens / (self.calls.seconds(asks.len() + place + 1)? + pass);
            found = Some(found.map_or(rate, |before| before.max(rate)));
        }
        found
    }

    /// How many of its drafts each request checks in a call of at most `rows` rows. `made`: per
    /// request the confidences of its drafts, or how many there are without. The time to make them is
    /// spent; a draft is checked where that gives more tokens per second.
    pub fn choose(&self, made: &[Result<Vec<f32>, usize>], rows: usize) -> Vec<usize> {
        let asks: Vec<Ask> = made
            .iter()
            .map(|drafts| match drafts {
                Ok(sure) => {
                    let mut all = 1.0;
                    let chances = sure.iter().map(|&one| {
                        all *= self.sureness.chance(one);
                        all
                    });
                    Ask {
                        most: sure.len(),
                        chances: Some(chances.collect()),
                    }
                }
                Err(count) => Ask {
                    most: *count,
                    chances: None,
                },
            })
            .collect();
        let own = asks.len();
        let mut drafts = candidates(&asks);
        drafts.truncate(rows.saturating_sub(own));
        if self.learning {
            return granted(own, &drafts);
        }
        let firm = drafts.iter().filter(|draft| draft.firm).count();
        let mut tokens = (own + firm) as f64;
        let rates: Option<Vec<f64>> = (firm..=drafts.len())
            .map(|count| {
                if count > firm {
                    tokens += drafts[count - 1].chance;
                }
                self.calls.seconds(own + count).map(|time| tokens / time)
            })
            .collect();
        let count = rates.map_or(drafts.len(), |rates| {
            firm + best(&rates, |_| true).unwrap_or(0)
        });
        granted(own, &drafts[..count])
    }

    /// Expected tokens per second of a call with `own` plain rows and `drafts`.
    fn rate(&self, own: usize, drafts: &[Draft]) -> Option<f64> {
        let kept = self.trust() * drafts.iter().map(|draft| draft.chance).sum::<f64>();
        let mut seconds = self.calls.seconds(own + drafts.len())?;
        let deepest = drafts.iter().map(|draft| draft.depth + 1).max();
        for depth in 0..deepest.unwrap_or(0) {
            let width = drafts.iter().filter(|draft| draft.depth == depth).count();
            seconds += self.passes.about(width).unwrap_or(0.0);
        }
        Some((own as f64 + kept) / seconds)
    }

    /// The draft source made `granted` drafts per request in `seconds`.
    pub fn drafted(&mut self, granted: &[usize], seconds: f64) {
        let passes = granted.iter().copied().max().unwrap_or(0);
        let made: usize = granted.iter().sum();
        if passes > 0 {
            let width = made.div_ceil(passes);
            self.passes.record(width, seconds / passes as f64);
        }
    }
}

/// The place of the largest of `rates` that `allowed` takes, the first of equal ones.
fn best(rates: &[f64], allowed: impl Fn(usize) -> bool) -> Option<usize> {
    let mut found: Option<usize> = None;
    for (place, rate) in rates.iter().enumerate().filter(|one| allowed(one.0)) {
        if found.is_none_or(|before| *rate > rates[before]) {
            found = Some(place);
        }
    }
    found
}

/// Every draft the requests ask for, the ones to give first in front: those of requests that do not
/// say their chances, then by falling chance; a request's drafts stay in order, equal ones go round.
fn candidates(asks: &[Ask]) -> Vec<Draft> {
    let mut drafts = Vec::new();
    for (request, ask) in asks.iter().enumerate() {
        let mut least = 1.0f64;
        for depth in 0..ask.most {
            if let Some(chances) = &ask.chances {
                let chance = chances.get(depth).copied().unwrap_or(0.0);
                least = least.min(if chance.is_nan() {
                    0.0
                } else {
                    chance.max(0.0)
                });
            }
            drafts.push(Draft {
                request,
                depth,
                chance: least,
                firm: ask.chances.is_none(),
            });
        }
    }
    drafts.sort_by(|one, other| {
        let firm = other.firm.cmp(&one.firm);
        firm.then(other.chance.total_cmp(&one.chance))
            .then(one.depth.cmp(&other.depth))
    });
    drafts
}

fn granted(requests: usize, drafts: &[Draft]) -> Vec<usize> {
    let mut counts = vec![0; requests];
    for draft in drafts {
        counts[draft.request] += 1;
    }
    counts
}
