// SPDX-License-Identifier: Apache-2.0

//! Incremental speculative decode on a [`DeviceDecode`] model: the draft source (MTP, a drafter
//! model, n-gram lookup or none) from the effective [`Spec`], the adaptive draft length and the
//! statistics live across calls; tokens are chosen on the device (greedy acceptance, or
//! speculative sampling against the one-hot draft), so the stream has the distribution of plain
//! decode. Contract of M3 W5-07 (`ds:metal/spec.rs` `Stream`); stub until it lands.

use crate::adaptive::{Adaptive, Record};
use crate::speculative::{Drafter, NgramConfig, NgramDrafter, greedy_accept};
use konyok_cache::DeviceStream;
use konyok_core::{Error, Result};
use konyok_graph::{DeviceDecode, DraftSrc};
use konyok_mdf::resolved::Spec;
use konyok_mdf::schema::SpecMode;
use konyok_tokenizer::TokenId;

/// Every how many rounds of the adaptive length one draft more than planned is made, whose outcome
/// teaches the acceptance of the next depth.
const PROBE_EVERY: usize = 8;

/// Counters of a [`Stream`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamStats {
    pub verifies: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Tokens from pipelined stretches (no draft).
    pub stretch_tokens: usize,
    /// Rounds whose drafts the device could not make (they ran as plain steps).
    pub draft_missed: usize,
    pub draft_s: f64,
    pub verify_s: f64,
}

/// One request's speculative decode.
#[derive(Debug)]
pub struct Stream {
    pub spec: Spec,
    /// Sampling temperature (0: greedy).
    pub temp: f32,
    pub stats: StreamStats,
    /// The first error of a draft the device could not make.
    pub first_miss: Option<String>,
    ad: Adaptive,
    ng: NgramDrafter,
    hist: Vec<TokenId>,
    /// Pipelined stretches for plain steps (`KONYOK_DS41_SPEC_GRAPH=0`: per-token forwards).
    graph: bool,
    /// Drafts in shared decode rows (`decode.spec.rows`).
    pub rows: bool,
    /// Requests at once up to which this one drafts (`decode.spec.requests`).
    pub requests: usize,
    /// Rounds that asked the draft source.
    asked: usize,
}

impl Stream {
    /// `history`: every token before the first `next`'s `last` (the prompt).
    pub fn new(spec: Spec, temp: f32, history: &[TokenId]) -> Stream {
        let ad = Adaptive::new(&spec);
        Stream {
            spec,
            temp,
            stats: StreamStats::default(),
            first_miss: None,
            ad,
            ng: NgramDrafter::new(NgramConfig {
                min_match: 3,
                long_match: 6,
                short_draft: 2,
                max_draft: (spec.n_max as usize).min(7),
                adaptive: true,
            }),
            hist: history.to_vec(),
            graph: crate::knobs::spec::get().graph,
            rows: crate::knobs::spec::get().rows,
            requests: crate::knobs::spec::get().requests,
            asked: 0,
        }
    }
}

impl Stream {
    /// `n` plain steps as one pipelined stretch (the yardstick drafts must beat is timed here).
    fn plain(
        &mut self,
        dev: &mut dyn DeviceDecode,
        last: TokenId,
        n: usize,
        sampled: bool,
        uniform: &mut dyn FnMut() -> f32,
    ) -> Result<Vec<TokenId>> {
        let u: Vec<f32> = if sampled {
            (0..n).flat_map(|_| [uniform(), 0.0]).collect()
        } else {
            Vec::new()
        };
        let start = dev.clock();
        let v = dev.stretch(last, n, &u)?;
        self.ad.note_verify(
            1,
            dev.clock().duration_since(start).as_secs_f64() / v.len().max(1) as f64,
        );
        self.hist.extend_from_slice(&v);
        self.stats.stretch_tokens += v.len();
        Ok(v)
    }
}

/// The drafts of one round of [`Stream::next`].
#[derive(Debug, Default)]
struct Round {
    drafts: Vec<TokenId>,
    from_ngram: bool,
    /// Every token the model draft source made, before the adaptive cut.
    full: Vec<TokenId>,
}

impl Stream {
    /// The length of a stretch of plain steps run as the pipelined decode: no drafter, or the
    /// adaptive length backed off; chunks of at most 32 so a stop string or EOS ends a run
    /// promptly. 0: draft this round.
    fn stretch_len(&self, use_draft_source: bool, use_ngram: bool, room: usize) -> usize {
        let adaptive = self.spec.adaptive;
        if !use_draft_source && !use_ngram {
            room.min(32)
        } else if use_draft_source && adaptive && !self.ad.timed(1) {
            room.min(4)
        } else if use_draft_source && adaptive && self.ad.skip >= 2 {
            self.ad.skip.min(room).min(32)
        } else {
            0
        }
    }

    /// The drafts of one round: n-gram lookup first, else the model draft source.
    fn draft(
        &mut self,
        dev: &mut dyn DeviceDecode,
        src: Option<DraftSrc>,
        last: TokenId,
        room: usize,
        use_draft_source: bool,
        use_ngram: bool,
    ) -> Result<Round> {
        let mut round = Round::default();
        let block = self.spec.n_max as usize;
        let limit = block.min(7).min(room - 1);
        if use_ngram {
            let proposed = self.ng.propose(&self.hist, limit)?;
            if !proposed.is_empty() && (!use_draft_source || self.ng.match_len() >= 6) {
                round.drafts = proposed;
                round.from_ngram = true;
            }
        }
        let plan = if round.drafts.is_empty() && use_draft_source {
            if self.spec.adaptive {
                self.ad.want(limit)
            } else {
                block.min(limit)
            }
        } else {
            0
        };
        if let Some(src) = src
            && plan > 0
        {
            self.model_draft(dev, src, last, plan, limit, &mut round);
        }
        Ok(round)
    }

    /// Up to `plan` drafts from the model draft source; a failure counts as a missed draft.
    fn model_draft(
        &mut self,
        dev: &mut dyn DeviceDecode,
        src: DraftSrc,
        last: TokenId,
        plan: usize,
        limit: usize,
        round: &mut Round,
    ) {
        let block = self.spec.n_max as usize;
        let start = dev.clock();
        let count = if self.spec.adaptive {
            let probe = usize::from(self.asked.is_multiple_of(PROBE_EVERY));
            (plan + probe).min(block).min(limit)
        } else {
            block.min(limit)
        };
        self.asked += 1;
        match dev.draft(src, last, count) {
            Ok((toks, confidence)) => {
                let seconds = dev.clock().duration_since(start).as_secs_f64();
                self.ad.note_draft(toks.len(), seconds);
                self.stats.draft_s += seconds;
                round.full = toks.clone();
                round.drafts = toks;
                let keep = if confidence.is_empty() {
                    plan
                } else {
                    self.ad.draft_len(&confidence)
                };
                round.drafts.truncate(keep);
            }
            Err(e) => {
                self.stats.draft_missed += 1;
                self.first_miss.get_or_insert_with(|| e.to_string());
            }
        }
    }

    /// Verifies `last` and the round's drafts in one call (one plain step without drafts) and
    /// keeps the accepted prefix plus the target's next token.
    fn verify(
        &mut self,
        dev: &mut dyn DeviceDecode,
        last: TokenId,
        round: Round,
        sampled: bool,
        uniform: &mut dyn FnMut() -> f32,
    ) -> Result<Vec<TokenId>> {
        let Round {
            mut drafts,
            from_ngram,
            full,
        } = round;
        let m = dev.verify_cap(1 + drafts.len());
        drafts.truncate(m - 1);
        let p0 = dev.pos();
        let mut chunk = Vec::with_capacity(m);
        chunk.push(last);
        chunk.extend_from_slice(&drafts);
        let u: Vec<f32> = if sampled {
            (0..m).flat_map(|_| [uniform(), uniform()]).collect()
        } else {
            Vec::new()
        };
        let start = dev.clock();
        let ver = dev.verify(&chunk, sampled && !drafts.is_empty(), &u)?;
        let tgt = ver.chosen;
        let dt = dev.clock().duration_since(start).as_secs_f64();
        self.stats.verify_s += dt;
        self.ad.note_verify(m, dt);
        let a = if sampled {
            ver.kept
                .iter()
                .take(drafts.len())
                .take_while(|&&k| k)
                .count()
        } else {
            greedy_accept(&tgt, &drafts).0
        };
        let next = *tgt
            .get(a)
            .ok_or_else(|| Error::Internal("verify rows short".into()))?;
        self.ad.record(&Record {
            full: &full,
            target: &tgt,
            drafted: drafts.len(),
            accepted: a,
            verify_s: dt,
            ngram: from_ngram,
        });
        if !drafts.is_empty() {
            self.stats.verifies += 1;
            self.stats.drafted += drafts.len();
            self.stats.accepted += a;
            if from_ngram {
                self.ng.accepted(a);
            }
        }
        dev.truncate(p0 + 1 + a);
        let mut out: Vec<TokenId> = drafts[..a].to_vec();
        out.push(next);
        self.hist.extend_from_slice(&out);
        Ok(out)
    }
}

impl DeviceStream for Stream {
    /// The tokens after `last` (the newest token, at `dev.pos()`, not run yet): 1..=`room` of
    /// them. Afterwards the device has run `last` and every returned token but the final one; a
    /// caller that keeps fewer rewinds with `DeviceDecode::truncate`.
    fn next(
        &mut self,
        dev: &mut dyn DeviceDecode,
        last: TokenId,
        room: usize,
        uniform: &mut dyn FnMut() -> f32,
    ) -> Result<Vec<TokenId>> {
        let room = room.max(1);
        let sampled = self.temp > 0.0;
        let src = match self.spec.mode {
            SpecMode::Mtp => Some(DraftSrc::Mtp),
            SpecMode::Drafter => Some(DraftSrc::Drafter),
            SpecMode::Off | SpecMode::Ngram | SpecMode::Auto => None,
        };
        let use_draft_source = src.is_some() && self.first_miss.is_none();
        let use_ngram = matches!(self.spec.mode, SpecMode::Ngram | SpecMode::Auto);
        let stretch = self.stretch_len(use_draft_source, use_ngram, room);
        if self.graph && stretch >= 2 {
            if use_draft_source || use_ngram {
                self.ad.skip -= stretch.min(self.ad.skip);
            }
            return self.plain(dev, last, stretch, sampled, uniform);
        }
        let mut round = Round::default();
        if room > 1 && (use_draft_source || use_ngram) {
            round = self.draft(dev, src, last, room, use_draft_source, use_ngram)?;
        }
        let nv = dev.n_vocab();
        if let Some(bad) = round.drafts.iter().position(|&t| t as usize >= nv) {
            round.drafts.truncate(bad);
        }
        if round.drafts.is_empty() && self.graph && room >= 2 {
            return self.plain(dev, last, room.min(8), sampled, uniform);
        }
        self.verify(dev, last, round, sampled, uniform)
    }
    fn counts(&self) -> [usize; 3] {
        [self.stats.verifies, self.stats.drafted, self.stats.accepted]
    }

    fn missed(&self) -> Option<&str> {
        self.first_miss.as_deref()
    }

    /// The drafting part of [`Stream::next`] for a shared row: a model draft source only (the
    /// n-gram drafter stays with the request's own rounds). How many of the drafts it gets is up to
    /// the call, whose rows cost what they cost with all its requests ([`Stream::row_chances`]).
    fn row_plan(&mut self, room: usize) -> Option<(DraftSrc, usize)> {
        if !self.rows || self.first_miss.is_some() {
            return None;
        }
        let src = match self.spec.mode {
            SpecMode::Mtp => DraftSrc::Mtp,
            SpecMode::Drafter => DraftSrc::Drafter,
            SpecMode::Off | SpecMode::Ngram | SpecMode::Auto => return None,
        };
        let max_drafts = (self.spec.n_max as usize)
            .min(7)
            .min(room.saturating_sub(1));
        if max_drafts == 0 {
            return None;
        }
        Some((src, max_drafts))
    }

    fn drafts_among(&self, active: usize) -> bool {
        active <= self.requests
    }

    /// With an adaptive length what this request's drafts did so far; a fixed one is not weighed.
    fn row_chances(&self, most: usize) -> Option<Vec<f64>> {
        self.spec.adaptive.then(|| self.ad.chances(most))
    }

    fn row_done(
        &mut self,
        full: &[TokenId],
        drafts: &[TokenId],
        target: &[TokenId],
        accepted: usize,
        verify_seconds: f64,
        out: &[TokenId],
    ) {
        if !full.is_empty() {
            self.ad.record(&Record {
                full,
                target,
                drafted: drafts.len(),
                accepted,
                verify_s: verify_seconds,
                ngram: false,
            });
        }
        if !drafts.is_empty() {
            self.stats.verifies += 1;
            self.stats.drafted += drafts.len();
            self.stats.accepted += accepted;
        }
        self.hist.extend_from_slice(out);
    }
}
