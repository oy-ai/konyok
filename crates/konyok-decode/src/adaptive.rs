// SPDX-License-Identifier: Apache-2.0

//! The adaptive draft length of speculative decoding (konyok-modeldef S01): one [`Adaptive`] per
//! request, created from the effective [`Spec`]. It merges the two copies that exist today:
//!
//! * the cost model `Adapt` (measured verify time per token count, draft time, per-depth
//!   acceptance, back-off) — `crates/konyok-decode/src/stream.rs:19–138` at `810d2b01` (itself a copy of
//!   deepseek41 `metal/spec.rs:168–286`);
//! * the n-gram length rule `AdaptiveK` — `plugins/konyok-model-qwen4exp/src/spec.rs:46–72` at
//!   `810d2b01` (grow by one after a fully accepted draft, else shrink to accepted + 1).
//!
//! The plugins keep their copies until M3/M4 deletes them (decision 2026-12-11).

use konyok_mdf::resolved::Spec;
use konyok_tokenizer::TokenId;
use std::collections::VecDeque;

/// One verify's outcome, fed to [`Adaptive::record`].
#[derive(Debug, Clone, Copy)]
pub struct Record<'a> {
    /// The full draft before any cut (`p_min`, [`Adaptive::draft_len`]); empty for an n-gram draft
    /// or a plain step.
    pub full: &'a [TokenId],
    /// The verified target tokens (row `i` = the target's token after `last` and drafts `..i`).
    pub target: &'a [TokenId],
    /// Drafts verified (after the cuts) and how many of them were accepted.
    pub drafted: usize,
    pub accepted: usize,
    /// Wall time of the verify (s).
    pub verify_s: f64,
    /// The drafts came from the n-gram drafter (no gain update: its cost is not the model's).
    pub ngram: bool,
}

/// Plain steps between two tries while no draft pays, at most.
const LONGEST_WAIT: usize = 32;

/// The last times of one kind of call that count.
const KEPT: usize = 5;
/// Calls after which a time is known: the first one may also have built a kernel.
const ENOUGH: usize = 2;

/// Seconds of the last calls of one kind.
#[derive(Debug, Clone, Default)]
struct Times {
    last: VecDeque<f64>,
}

impl Times {
    fn record(&mut self, seconds: f64) {
        if self.last.len() == KEPT {
            self.last.pop_front();
        }
        self.last.push_back(seconds);
    }

    fn known(&self) -> bool {
        self.last.len() >= ENOUGH
    }

    /// The median, of two calls the shorter one. `None`: no call was timed.
    fn seconds(&self) -> Option<f64> {
        let mut sorted: Vec<f64> = self.last.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        sorted.get(sorted.len().checked_sub(1)? / 2).copied()
    }
}

/// How much of a depth's counts its next draft leaves.
const FADE: f64 = 0.9;
/// The chance that a draft is kept before one was checked. It counts as one draft.
const HOPE: f64 = 0.6;

/// Drafts of one depth that were checked and kept, the last ones foremost.
#[derive(Debug, Clone, Copy, Default)]
struct Hits {
    checked: f64,
    kept: f64,
}

impl Hits {
    fn record(&mut self, kept: bool) {
        self.checked = FADE * self.checked + 1.0;
        self.kept = FADE * self.kept + f64::from(u8::from(kept));
    }

    /// The chance that the next one is kept, when `before` was expected without any.
    fn chance(&self, before: f64) -> f64 {
        (self.kept + before) / (self.checked + 1.0)
    }
}

/// Tokens a verify of `length` drafts is expected to give, by the chance `chances[i]` that draft `i` is
/// kept behind kept ones.
fn expected(chances: &[f64], length: usize) -> f64 {
    let mut all = 1.0;
    let kept = chances.iter().take(length).map(|chance| {
        all *= chance;
        all
    });
    1.0 + kept.sum::<f64>()
}

/// Adaptive draft length: cost model + per-depth acceptance + back-off, and the n-gram length.
#[derive(Debug, Clone)]
pub struct Adaptive {
    spec: Spec,
    /// Verifies by token count 1..=8.
    verifies: [Times; 9],
    /// Makings of 1..=7 drafts.
    makings: [Times; 8],
    /// Drafts by depth 1..=7, of those behind kept ones only.
    hits: [Hits; 8],
    /// Drafts to verify whatever they promise, since the time of that verify is not known yet.
    learning: usize,
    /// P(draft i accepted | drafts < i accepted), i = 1..=7, EMA (prior 0.6), for shared calls
    acc: [f64; 8],
    /// realised gain over plain decode, EMA (prior 1.0)
    gain: f64,
    /// plain decode steps left before the next probe draft
    pub skip: usize,
    /// prior 2, doubles up to 32
    backoff: usize,
    /// the n-gram draft length (`AdaptiveK::k`; initial `kmax.min(kmin.max(2))`)
    k: usize,
}

impl Adaptive {
    /// The priors of `Adapt::new` (`stream.rs:38–53`) and `AdaptiveK::new(n_min, n_max.min(7))`
    /// (`qwen4exp spec.rs:55–61`) on the clamped spec: `n_max` at least 1, `n_min` at most
    /// `n_max` (kept in `self.spec`, so `spec()` returns the clamped values). Infallible: `Stream::new`
    /// cannot fail.
    pub fn new(spec: &Spec) -> Adaptive {
        let mut spec = *spec;
        if spec.n_max < 1 {
            spec.n_max = 1;
        }
        if spec.n_min > spec.n_max {
            spec.n_min = spec.n_max;
        }
        Adaptive {
            spec,
            verifies: Default::default(),
            makings: Default::default(),
            hits: [Hits::default(); 8],
            learning: 0,
            acc: [0.6; 8],
            gain: 1.0,
            skip: 0,
            backoff: 2,
            k: (spec.n_max as usize)
                .min(7)
                .min((spec.n_min as usize).max(2)),
        }
    }

    /// Whether the time of a verify (or plain step, `m = 1`) of `m` rows is known.
    pub fn timed(&self, m: usize) -> bool {
        self.verifies.get(m).is_some_and(Times::known)
    }

    /// Seconds of a verify of `m` tokens: as measured, else as the nearest smaller one that was and
    /// 5 ms per token more (prior 17 ms for one).
    fn seconds_to_verify(&self, m: usize) -> f64 {
        let below = (1..=m).rev();
        let mut measured = below.filter_map(|less| Some((less, self.verifies[less].seconds()?)));
        let (less, seconds) = measured.next().unwrap_or((1, 0.017));
        seconds + 0.005 * (m - less) as f64
    }

    /// Per depth up to `limit` the chance that the draft there is kept behind kept ones. A depth that
    /// was not checked yet is expected to be like the one before it.
    fn depth_chances(&self, limit: usize) -> Vec<f64> {
        let mut before = HOPE;
        let depths = self.hits[1..].iter().take(limit);
        depths
            .map(|hits| {
                before = hits.chance(before);
                before
            })
            .collect()
    }

    /// The effective policy this was made from.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// The n-gram draft length (`AdaptiveK::k`).
    pub fn k(&self) -> usize {
        self.k
    }

    /// Drafts to request this step (0: a plain step). `kmax` is capped at `spec.n_max`; without
    /// `spec.adaptive` the answer is that cap; with it, `Adapt::want_draft` (`stream.rs:93–122`,
    /// counting down `skip`, backing off when no length beats a plain step).
    pub fn want(&mut self, kmax: usize) -> usize {
        let kmax = kmax.min(self.spec.n_max as usize);
        if !self.spec.adaptive {
            return kmax;
        }
        self.want_draft(kmax)
    }

    /// How many of a drafter's tokens to verify, given its per-slot confidences `conf` (one per
    /// draft): first the `p_min` cut (`stream.rs:270–276`: the first `c < p_min` or NaN ends the
    /// draft; no cut when `p_min <= 0`), then with `spec.adaptive` the best length by the mean of each
    /// confidence and what the drafts of its depth did so far (the latter alone for a non-finite
    /// confidence). A length that [`Adaptive::want`] asked for to learn its time is not cut again: the
    /// time that would cut it is the one in doubt. Never more than `conf.len()`.
    pub fn draft_len(&self, conf: &[f32]) -> usize {
        let mut cut = conf.len();
        if self.spec.p_min > 0.0 {
            cut = conf
                .iter()
                .position(|&c| f64::from(c) < self.spec.p_min || c.is_nan())
                .unwrap_or(conf.len());
        }
        if self.spec.adaptive && cut > 0 {
            let cut = cut.min(7);
            let p: Vec<f64> = self
                .depth_chances(cut)
                .into_iter()
                .zip(conf)
                .map(|(chance, &sure)| {
                    if sure.is_finite() {
                        0.5 * f64::from(sure) + 0.5 * chance
                    } else {
                        chance
                    }
                })
                .collect();
            return self.best_k(&p, cut).max(self.learning.min(cut));
        }
        cut
    }

    /// A verify of `m` tokens took `secs`.
    pub fn note_verify(&mut self, m: usize, secs: f64) {
        self.verifies[m].record(secs);
    }

    /// Making `count` drafts took `seconds`.
    pub fn note_draft(&mut self, count: usize, seconds: f64) {
        if let Some(held) = self.makings.get_mut(count).filter(|_| count > 0) {
            held.record(seconds);
        }
    }

    /// Seconds to make `count` drafts: as measured, else in proportion to the nearest number that
    /// was made (prior 3 ms).
    fn seconds_to_draft(&self, count: usize) -> f64 {
        let measured = (1..self.makings.len())
            .filter_map(|other| Some((other, self.makings[other].seconds()?)));
        let nearest = measured.min_by_key(|(other, _)| other.abs_diff(count));
        nearest.map_or(0.003, |(other, seconds)| {
            seconds * count as f64 / other as f64
        })
    }

    pub fn record(&mut self, r: &Record<'_>) {
        if !r.full.is_empty() {
            self.note_slots(r.full, r.target);
        }
        if r.drafted > 0 {
            let kmax = (self.spec.n_max as usize).min(7);
            self.k = if r.accepted == r.drafted {
                (self.k + 1).min(kmax)
            } else {
                (r.accepted + 1).clamp(self.spec.n_min as usize, kmax)
            };
            if !r.ngram {
                let drafted = self.seconds_to_draft(r.full.len().max(r.drafted));
                let g =
                    (1 + r.accepted) as f64 / (r.verify_s + drafted) * self.seconds_to_verify(1);
                self.note_gain(g);
            }
        }
    }

    /// Expected tokens per second of drafting `k` tokens with per-depth acceptance `p`
    /// (`p[i]`: P(draft i accepted | the earlier ones were)), the draft cost `td` sunk or not
    /// (`Adapt::rate`, `stream.rs:71–81`).
    fn rate(&self, p: &[f64], k: usize, td: f64) -> f64 {
        expected(p, k) / (td + self.seconds_to_verify((k + 1).min(8)))
    }

    /// Best draft length for per-depth acceptances `p` once the draft exists (0: plain step)
    /// (`Adapt::best_k`, `stream.rs:82–92`).
    fn best_k(&self, p: &[f64], kmax: usize) -> usize {
        let mut best = (0usize, self.rate(p, 0, 0.0));
        for k in 1..=kmax.min(p.len()) {
            let r = self.rate(p, k, 0.0);
            if r > best.1 * 1.0001 {
                best = (k, r);
            }
        }
        best.0
    }

    /// Whether to draft this step: drafting pays when its expected rate (draft cost included,
    /// the history's acceptance) beats a plain step; after losing cycles back off (probing again
    /// after `backoff` plain steps, doubling up to 32) (`Adapt::want_draft`, `stream.rs:93–120`). The
    /// times of drafted calls are forgotten then, so that the next try takes them again: a few calls that
    /// also built kernels do not end the drafts of a request.
    fn want_draft(&mut self, kmax: usize) -> usize {
        if self.skip > 0 {
            self.skip -= 1;
            return 0;
        }
        let planned = self.planned(kmax);
        if planned == 0 {
            self.verifies[2..].fill(Times::default());
            self.makings.fill(Times::default());
            self.skip = self.backoff;
            self.backoff = (self.backoff * 2).min(LONGEST_WAIT);
            for a in &mut self.acc {
                *a = 0.8 * *a + 0.2 * 0.6;
            }
            for hits in &mut self.hits {
                hits.checked *= 0.8;
                hits.kept *= 0.8;
            }
            return 0;
        }
        planned
    }

    /// Per depth up to `limit` the chance that the draft there and all before it are accepted.
    pub fn chances(&self, limit: usize) -> Vec<f64> {
        let mut all = 1.0;
        let depths = self.acc[1..].iter().take(limit);
        depths
            .map(|&accepted| {
                all *= accepted;
                all
            })
            .collect()
    }

    /// The length whose expected rate beats a plain step the most (0: none does). Before that a length
    /// whose time is not known, the shortest first, when it would be the best one if its last draft
    /// cost nothing.
    fn planned(&mut self, limit: usize) -> usize {
        let limit = limit.min(7);
        let chances = self.depth_chances(limit);
        self.learning = 0;
        let plain = self.timed(1);
        let mut best = (0usize, 1.0 / self.seconds_to_verify(1));
        for length in 1..=limit {
            if plain && !self.timed(length + 1) {
                let kept = expected(&chances, length);
                let cheapest = self.seconds_to_verify(length) + self.known_making(length - 1);
                if kept / cheapest > best.1 {
                    self.learning = length;
                    return length;
                }
                break;
            }
            let rate = self.rate(&chances, length, self.seconds_to_draft(length));
            if rate > best.1 {
                best = (length, rate);
            }
        }
        best.0
    }

    /// Seconds to make `count` drafts, 0 while they are not known.
    fn known_making(&self, count: usize) -> f64 {
        let known = self.makings.get(count).is_some_and(Times::known);
        if known {
            self.seconds_to_draft(count)
        } else {
            0.0
        }
    }

    /// Per-depth outcomes of a full draft against the verified target rows: depth i+1 is
    /// observed when drafts 0..i matched and row i exists (`Adapt::note_slots`, `stream.rs:121–131`).
    fn note_slots(&mut self, full: &[TokenId], tgt: &[TokenId]) {
        for (i, (&d, &t)) in full.iter().zip(tgt).enumerate().take(7) {
            let hit = d == t;
            self.hits[i + 1].record(hit);
            self.acc[i + 1] = 0.85 * self.acc[i + 1] + 0.15 * if hit { 1.0 } else { 0.0 };
            if !hit {
                break;
            }
        }
    }

    /// EMA of the realised gain over plain decode; a winning cycle resets the back-off
    /// (`Adapt::note_gain`, `stream.rs:132–137`).
    fn note_gain(&mut self, g: f64) {
        self.gain = 0.8 * self.gain + 0.2 * g;
        if g > 1.0 {
            self.backoff = 2;
        }
    }
}
