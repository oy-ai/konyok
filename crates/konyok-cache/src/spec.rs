// SPDX-License-Identifier: Apache-2.0

//! Speculative decoding in the scheduler: the [`Drafter`] hook (implemented by `konyok-decode`'s
//! n-gram / suffix drafter; dependency inversion as for [`TokenSelector`](crate::TokenSelector)),
//! the per-model [`SpecConfig`] and the per-request [`SpecGate`] that switches drafting off when
//! it does not pay.
//!
//! How a speculative step runs (see [`Scheduler::step`](crate::Scheduler::step)): when the step's
//! plan is ONE decode token of a slot that has a drafter, the drafter proposes up to
//! [`SpecConfig::max_draft`] tokens from the request's history; the model runs
//! `CausalLm::forward_verify` over the pending token + the drafts (one pass over the weights,
//! each position bit-identical to a one-token decode step); the slot's own selector then picks a
//! token from row 0, 1, ... and the scheduler keeps going while the picked token equals the draft.
//! The selector sees exactly the rows plain decode would have shown it, in the same order, one
//! call per emitted token, so the output is the plain decode's — greedy and seeded sampling alike
//! (for a one-hot draft, "sample and compare" is speculative sampling's acceptance rule). The
//! cache is rewound to the kept positions (`konyok_graph::rewind_verify`).
//!
//! A verify of `m` tokens costs about `1 + 0.42·(m − 1)` decode steps on bonsai-27B / Metal
//! (13 ms + 5.5 ms per extra token), so drafts that are mostly rejected make decode slower. The
//! [`SpecGate`] keeps the acceptance of the last [`SpecConfig::window`] drafted tokens; below
//! [`SpecConfig::min_accept`] drafting is off for [`SpecConfig::retry_after`] generated tokens,
//! then it probes again (a reply can move from prose into code).

use konyok_core::Result;
use konyok_graph::{DeviceDecode, DraftSrc};
use konyok_tokenizer::TokenId;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Proposes draft tokens for one sequence.
pub trait Drafter: Send {
    /// Up to `max` draft tokens continuing `history`.
    fn propose(&mut self, history: &[TokenId], max: usize) -> Result<Vec<TokenId>>;

    /// Feedback after verification (how many drafts were accepted).
    fn accepted(&mut self, n_accepted: usize);
}

/// Speculative decoding settings of a model entry (`[server.scheduler]` `speculative*` keys).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpecConfig {
    /// Draft + verify when a request runs alone (n-gram drafter; models without a verify path
    /// fall back to plain decode by themselves).
    pub enabled: bool,
    /// Draft tokens per verify at most (≤ 7: the verify GEMVs take up to 8 tokens).
    pub max_draft: usize,
    /// Accepted / drafted over the window below which drafting pauses.
    pub min_accept: f32,
    /// Drafted tokens the acceptance is measured over (and the least before judging).
    pub window: usize,
    /// Generated tokens drafting stays off after the gate closes (0: off for the request).
    pub retry_after: usize,
}

impl Default for SpecConfig {
    fn default() -> Self {
        SpecConfig {
            enabled: true,
            max_draft: 3,
            min_accept: 0.45,
            window: 12,
            retry_after: 96,
        }
    }
}

impl SpecConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_draft == 0 || self.max_draft > 7 || !(0.0..=1.0).contains(&self.min_accept) {
            return Err(konyok_core::Error::InvalidInput(format!(
                "speculative: max_draft {} must be 1..=7, min_accept {} in 0..=1",
                self.max_draft, self.min_accept
            )));
        }
        Ok(())
    }
}

/// Per-request switch: drafting on while the recent acceptance pays for the verifies.
#[derive(Debug, Clone)]
pub struct SpecGate {
    cfg: SpecConfig,
    /// (drafted, accepted) per verify, newest last, ≤ `window` drafted tokens in all.
    recent: VecDeque<(usize, usize)>,
    /// Drafting is off until this many tokens are generated.
    off_until: Option<usize>,
    /// Lifetime counters.
    pub verifies: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub pauses: usize,
}

impl SpecGate {
    pub fn new(cfg: SpecConfig) -> SpecGate {
        SpecGate {
            cfg,
            recent: VecDeque::new(),
            off_until: None,
            verifies: 0,
            drafted: 0,
            accepted: 0,
            pauses: 0,
        }
    }

    pub fn config(&self) -> &SpecConfig {
        &self.cfg
    }

    /// Whether to draft now, `generated` tokens into the reply.
    pub fn open(&mut self, generated: usize) -> bool {
        match self.off_until {
            Some(u) if generated < u => false,
            Some(_) => {
                self.off_until = None;
                true
            }
            None => true,
        }
    }

    /// Record a verify of `drafted` tokens of which `accepted` matched.
    pub fn record(&mut self, generated: usize, drafted: usize, accepted: usize) {
        self.verifies += 1;
        self.drafted += drafted;
        self.accepted += accepted;
        self.recent.push_back((drafted, accepted));
        let mut d: usize = self.recent.iter().map(|r| r.0).sum();
        while d > self.cfg.window && self.recent.len() > 1 {
            if let Some((x, _)) = self.recent.pop_front() {
                d -= x;
            }
        }
        if d < self.cfg.window {
            return;
        }
        let a: usize = self.recent.iter().map(|r| r.1).sum();
        if (a as f32) < self.cfg.min_accept * d as f32 {
            self.pauses += 1;
            self.recent.clear();
            self.off_until = Some(if self.cfg.retry_after == 0 {
                usize::MAX
            } else {
                generated + self.cfg.retry_after
            });
        }
    }
}

/// Speculation on a [`DeviceDecode`] model: drafts and verifies run on the device, tokens are
/// chosen there (implemented by `konyok-decode`'s `Stream`; created with the prompt as history).
pub trait DeviceStream: Send {
    /// The tokens after `last` (the newest token, at `dev.pos()`, not run yet): 1..=`room` of them.
    /// Afterwards `dev` has run `last` and every returned token but the final one; a caller that
    /// keeps fewer truncates `dev`.
    fn next(
        &mut self,
        dev: &mut dyn DeviceDecode,
        last: TokenId,
        room: usize,
        uniform: &mut dyn FnMut() -> f32,
    ) -> Result<Vec<TokenId>>;
    /// Verifies run, draft tokens proposed and accepted so far.
    fn counts(&self) -> [usize; 3] {
        [0; 3]
    }
    /// Why the device could not draft, the first time it could not (diagnostics).
    fn missed(&self) -> Option<&str> {
        None
    }
    /// A round as one row of a call shared with other sequences: the source and the most drafts
    /// (`< room`) the request's next row takes; `None`: a plain row. The call decides how many of them
    /// it has rows for ([`DeviceStream::row_chances`]).
    fn row_plan(&mut self, room: usize) -> Option<(DraftSrc, usize)> {
        let _ = room;
        None
    }
    /// Whether the request drafts while `active` requests, itself among them, are on the device. While
    /// it does not, it decodes plainly and nothing is prepared for drafts. Default: always.
    fn drafts_among(&self, active: usize) -> bool {
        let _ = active;
        true
    }
    /// Per draft of the next row, at most `most`, the chance that it and all before it are kept, as
    /// the request's drafts went so far. Default: the request does not say, and drafts while the call
    /// has rows.
    fn row_chances(&self, most: usize) -> Option<Vec<f64>> {
        let _ = most;
        None
    }
    /// That row ran: `full` drafted (before a cut), `drafts` verified, `target` the device's
    /// choices after `last` and each draft, `accepted` drafts kept, the verify's share of the
    /// call `verify_seconds`; `out` the tokens it gives (the kept drafts and the next).
    fn row_done(
        &mut self,
        full: &[TokenId],
        drafts: &[TokenId],
        target: &[TokenId],
        accepted: usize,
        verify_seconds: f64,
        out: &[TokenId],
    ) {
        let _ = (full, drafts, target, accepted, verify_seconds, out);
    }
}

/// A request's speculative state in the scheduler.
pub struct SpecSlot {
    pub drafter: Box<dyn Drafter>,
    pub gate: SpecGate,
    /// Speculation on a device model's own sequence (`konyok_cache::device::run`).
    pub device: Option<Box<dyn DeviceStream>>,
}

impl std::fmt::Debug for SpecSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpecSlot")
            .field("gate", &self.gate)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_closes_on_low_acceptance_and_reopens() {
        let cfg = SpecConfig {
            window: 4,
            retry_after: 10,
            min_accept: 0.5,
            ..SpecConfig::default()
        };
        let mut g = SpecGate::new(cfg);
        assert!(g.open(0));
        g.record(1, 3, 3);
        g.record(5, 3, 3);
        assert!(g.open(9), "high acceptance keeps it open");
        g.record(9, 1, 0);
        g.record(10, 1, 0);
        g.record(11, 1, 0);
        g.record(12, 1, 0);
        assert!(
            !g.open(13),
            "4 drafted tokens over the window, 3/... rejected"
        );
        assert!(!g.open(21));
        assert!(g.open(22));
        assert_eq!(g.pauses, 1);
    }

    #[test]
    fn gate_never_judges_before_the_window() {
        let mut g = SpecGate::new(SpecConfig {
            window: 8,
            ..SpecConfig::default()
        });
        for i in 0..7 {
            g.record(i, 1, 0);
        }
        assert!(g.open(8));
        g.record(8, 1, 0);
        assert!(!g.open(9));
    }

    #[test]
    fn validate() {
        assert!(SpecConfig::default().validate().is_ok());
        assert!(
            SpecConfig {
                max_draft: 8,
                ..SpecConfig::default()
            }
            .validate()
            .is_err()
        );
    }
}
