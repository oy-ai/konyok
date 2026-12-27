// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Requests of every kind in one decode call: plain ones, whose tokens the device chooses, beside
//! ones that need their logits (scores, penalties, a grammar from the first token on or from some
//! token on), each with sampler values and a seed of its own. They join and leave at different steps.
//! Each gives the tokens and scores it gives alone, and none of them leaves the call.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/agents.rs"]
mod agents;
#[path = "common/m3.rs"]
mod m3;
#[path = "common/twin.rs"]
mod twin;

use agents::{DeviceLm, message, request, scheduler};
use konyok_cache::{Event, SeqRequest};
use konyok_core::{Error, Result};
use konyok_decode::constraint::{ConstraintState, TokenMask};
use konyok_decode::{Sampler, SamplerChain, SamplingParams};
use konyok_exec::plan::run::PlanModel;
use std::collections::BTreeMap;

const CHUNK: usize = 64;
const CONTEXT: usize = 1024;
const REPLY: usize = 24;
const VOCAB_STEP: u32 = 5;

/// Allows every fifth token, another set at each position, once it has seen `quiet` tokens.
struct EveryFifth {
    vocab: usize,
    quiet: usize,
    seen: usize,
}

impl ConstraintState for EveryFifth {
    fn mask(&mut self) -> Result<Option<TokenMask>> {
        if !self.is_active() {
            return Ok(None);
        }
        let mut mask = TokenMask::deny_all(self.vocab);
        let first = self.seen as u32 % VOCAB_STEP;
        (first..self.vocab as u32)
            .step_by(VOCAB_STEP as usize)
            .for_each(|token| mask.allow(token));
        Ok(Some(mask))
    }
    fn advance(&mut self, id: u32) -> Result<()> {
        if self.is_active() && id % VOCAB_STEP != self.seen as u32 % VOCAB_STEP {
            return Err(Error::Internal(format!("token {id} breaks the grammar")));
        }
        self.seen += 1;
        Ok(())
    }
    fn is_done(&self) -> bool {
        false
    }
    fn is_active(&self) -> bool {
        self.seen >= self.quiet
    }
}

/// The requests: sampler settings, and the token a grammar starts at.
fn kinds() -> Vec<(SamplingParams, Option<usize>)> {
    let drawn = SamplingParams {
        seed: Some(17),
        ..SamplingParams::default()
    };
    let with = |change: &dyn Fn(&mut SamplingParams)| {
        let mut params = drawn.clone();
        change(&mut params);
        params
    };
    let scores = SamplingParams {
        logprobs: true,
        top_logprobs: 3,
        ..drawn.clone()
    };
    let penalties = SamplingParams {
        repeat_penalty: 1.3,
        presence_penalty: 0.5,
        ..drawn.clone()
    };
    vec![
        (SamplingParams::greedy(), None),
        (drawn.clone(), None),
        (scores, None),
        (penalties, None),
        (drawn.clone(), Some(0)),
        (drawn.clone(), Some(6)),
        (SamplingParams::greedy(), Some(9)),
        (with(&|p| p.seed = Some(18)), None),
        (with(&|p| p.temperature = 0.3), None),
        (with(&|p| p.temperature = 1.4), None),
        (with(&|p| p.top_k = 7), None),
        (with(&|p| p.top_p = 0.5), None),
        (with(&|p| p.min_p = 0.2), None),
        (with(&|p| p.ban = vec![3, 11]), None),
    ]
}

fn ask(kind: usize, vocab: usize) -> SeqRequest {
    let (params, quiet) = kinds().swap_remove(kind);
    let prompt = message(kind as u32 + 1, 40 + kind);
    let mut chain = SamplerChain::new(Sampler::new(params, &prompt).unwrap(), Vec::new());
    if let Some(quiet) = quiet {
        let seen = 0;
        chain = chain.with_constraint(Box::new(EveryFifth { vocab, quiet, seen }));
    }
    SeqRequest {
        selector: Box::new(chain),
        max_tokens: reply_len(kind),
        ..request(kind as u64, prompt)
    }
}

/// Requests end at different steps.
fn reply_len(kind: usize) -> usize {
    REPLY + 3 * (kind % 5)
}

/// The step a request joins at.
fn joins_at(kind: usize) -> usize {
    4 * (kind % 4)
}

/// Tokens and scores per request.
type Replies = BTreeMap<u64, Vec<(u32, Option<u32>)>>;

/// The replies of `asked` on a model of `slots` slots; a step's decode rows are in as few
/// calls as hold them.
fn replies(slots: usize, asked: &[usize]) -> Replies {
    let row = m3::row("q4-t8");
    let mut model = PlanModel::header(row.r.clone(), row.src.clone(), CHUNK, CONTEXT).unwrap();
    if slots > 1 {
        model.with_slots(slots, slots * CONTEXT, 16).unwrap();
    }
    let vocab = konyok_graph::DeviceDecode::n_vocab(&model);
    let most = konyok_graph::DeviceDecode::call_rows(&model);
    let control = twin::Shared::default();
    let lm = DeviceLm::new(twin::on_twin(model, &control));
    let mut scheduler = scheduler(&lm);
    let mut out = Replies::new();
    let last = asked.iter().copied().map(joins_at).max().unwrap();
    for step in 0.. {
        for &kind in asked.iter().filter(|&&kind| joins_at(kind) == step) {
            scheduler.submit(ask(kind, vocab)).unwrap();
        }
        if step > last && scheduler.is_idle() {
            break;
        }
        let before = control.lock().unwrap().shared.len();
        let report = scheduler.step(&lm).unwrap();
        let planned = report.planned.iter().filter(|p| !p.is_prefill).count();
        let mut rows = planned;
        for event in report.events {
            match event {
                Event::Token {
                    request,
                    id,
                    logprob,
                    ..
                } => {
                    let reply = out.entry(request).or_default();
                    reply.push((id, logprob.map(f32::to_bits)));
                }
                Event::Finished { .. } => rows -= 1,
                Event::Failed { request, error, .. } => panic!("request {request}: {error}"),
            }
        }
        if slots > 1 && rows > 1 {
            let shared = &control.lock().unwrap().shared[before..];
            let calls = shared.len();
            assert_eq!(calls, planned.div_ceil(most), "{planned} rows: {shared:?}");
            assert_eq!(shared.iter().sum::<usize>(), rows, "every row in a call");
        }
    }
    out
}

#[test]
fn every_kind_of_request_shares_the_call_and_replies_as_alone() {
    let all: Vec<usize> = (0..kinds().len()).collect();
    let together = replies(all.len(), &all);
    for &kind in &all {
        let reply = &together[&(kind as u64)];
        assert_eq!(reply.len(), reply_len(kind), "request {kind}");
        for slots in [1, all.len()] {
            let alone = &replies(slots, &[kind])[&(kind as u64)];
            assert_eq!(reply, alone, "request {kind}, alone on {slots} slots");
        }
        assert_eq!(reply[0].1.is_some(), kind == 2, "scores of request {kind}");
    }
}
