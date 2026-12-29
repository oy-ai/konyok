// SPDX-License-Identifier: Apache-2.0

//! The grouped decode rows of a scheduler step: greedy rows chosen together, other rows read back
//! together, mixed requests keeping their own tokens, one failing choice ending one request only.
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use burn::tensor::Tensor;
use common::*;
use konyok_cache::{
    Event, FinishReason, PromptCacheConfig, Scheduler, SchedulerConfig, SelectOutcome, SeqRequest,
    SeqStats, SlotConfig, SlotId, StepReport, TokenSelector, Unlimited,
};
use konyok_core::{Error, Result};
use konyok_graph::LayerSchedule;
use konyok_tokenizer::TokenId;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

fn cfg(slots: usize, step: usize, chunk: usize, page: usize, ctx_len: usize) -> SchedulerConfig {
    SchedulerConfig {
        slots: SlotConfig {
            n_slots: slots,
            step_tokens: step,
            prefill_chunk: chunk,
        },
        n_ctx: ctx_len,
        page_tokens: page,
        kv_pages: None,
        prompt_cache_pages: 0,
        max_queue: 8,
        prompt_cache: PromptCacheConfig {
            enabled: false,
            ..PromptCacheConfig::default()
        },
        owner: "fake".into(),
        speculative: Default::default(),
    }
}

fn req_with(id: u64, p: Vec<u32>, n: usize, selector: Box<dyn TokenSelector>) -> SeqRequest {
    SeqRequest {
        id,
        prompt: p,
        max_tokens: n,
        selector,
        adapter: None,
        lease: None,
        use_prompt_cache: true,
        fast: false,
        drafter: None,
        stream: None,
        media: Vec::new(),
    }
}

fn scheduler(lm: &FakeLm, schedule: &'static dyn LayerSchedule, slots: usize) -> Scheduler {
    let sc = Scheduler::new(
        lm,
        schedule,
        cfg(slots, 24, 8, 4, 64),
        &dev(),
        Arc::new(Unlimited),
    );
    sc.unwrap()
}

#[derive(Debug, Default)]
struct Outcome {
    tokens: Vec<u32>,
    finished: Option<(FinishReason, SeqStats)>,
    failed: Option<konyok_core::Error>,
}

fn collect(reports: &[StepReport]) -> BTreeMap<u64, Outcome> {
    let mut out: BTreeMap<u64, Outcome> = BTreeMap::new();
    for r in reports {
        for e in &r.events {
            let o = out.entry(e.request()).or_default();
            match e {
                Event::Token { id, .. } => o.tokens.push(*id),
                Event::Finished { reason, stats, .. } => {
                    o.finished = Some((*reason, stats.clone()))
                }
                Event::Failed { error, .. } => {
                    o.failed = Some(konyok_core::Error::Internal(error.to_string()))
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Select,
    SelectHost,
    AcceptChosen,
}

#[derive(Debug, Default, Clone)]
struct Counters {
    calls: Vec<(Kind, SlotId)>,
}

/// A selector that records which slot every call came from; `whole` picks the first maximum over
/// every token, otherwise over every token but the last ([`common::argmax`]).
struct Counting {
    counters: Arc<Mutex<Counters>>,
    whole: bool,
    picks: bool,
    host: bool,
    fail_at: Option<usize>,
    accepted: usize,
}

impl Counting {
    fn new(counters: &Arc<Mutex<Counters>>, whole: bool, picks: bool, host: bool) -> Self {
        Counting {
            counters: counters.clone(),
            whole,
            picks,
            host,
            fail_at: None,
            accepted: 0,
        }
    }

    fn record(&self, kind: Kind, slot: SlotId) {
        self.counters.lock().unwrap().calls.push((kind, slot));
    }
}

impl TokenSelector for Counting {
    fn select(&mut self, slot: SlotId, logits: Tensor<2>) -> Result<SelectOutcome> {
        let scores = logits.into_data().try_to_vec::<f32>().unwrap();
        let pick: fn(&[f32]) -> TokenId = if self.whole { first_max } else { argmax };
        let id = pick(&scores);
        self.record(Kind::Select, slot);
        Ok(SelectOutcome::Token { id, logprob: None })
    }

    fn select_host(&mut self, slot: SlotId, scores: &[f32]) -> Option<Result<SelectOutcome>> {
        if !self.host {
            return None;
        }
        let pick: fn(&[f32]) -> TokenId = if self.whole { first_max } else { argmax };
        let id = pick(scores);
        self.record(Kind::SelectHost, slot);
        Some(Ok(SelectOutcome::Token { id, logprob: None }))
    }

    fn picks_argmax(&self) -> bool {
        self.picks
    }

    fn accept_chosen(&mut self, slot: SlotId, id: TokenId) -> Result<SelectOutcome> {
        self.accepted += 1;
        self.record(Kind::AcceptChosen, slot);
        if self.fail_at == Some(self.accepted) {
            return Err(Error::Internal("grouped pick refused".into()));
        }
        Ok(SelectOutcome::Token { id, logprob: None })
    }
}

fn first_max(scores: &[f32]) -> TokenId {
    let mut best = 0;
    for (index, &score) in scores.iter().enumerate() {
        if score > scores[best] {
            best = index;
        }
    }
    best as TokenId
}

fn trio(counters: &Arc<Mutex<Counters>>) -> Vec<Box<dyn TokenSelector>> {
    vec![
        Box::new(Counting::new(counters, true, true, false)),
        Box::new(Counting::new(counters, false, false, true)),
        Box::new(Greedy::new().0),
    ]
}

/// Runs the scheduler to idle; every step that decodes two or more rows together must make no
/// `select` call and exactly one `busy` call per decoding row.
fn run_grouped(
    sc: &mut Scheduler,
    lm: &FakeLm,
    counters: &Arc<Mutex<Counters>>,
    busy: Kind,
) -> Vec<StepReport> {
    let mut reports = Vec::new();
    while !sc.is_idle() {
        assert!(reports.len() < 100, "scheduler not idle");
        let before = counters.lock().unwrap().calls.len();
        let report = sc.step(lm).unwrap();
        let calls = &counters.lock().unwrap().calls[before..];
        let decoding = report.planned.iter().filter(|p| !p.is_prefill).count();
        if decoding >= 2 {
            let busy_calls = calls.iter().filter(|(kind, _)| *kind == busy).count();
            let selects = calls
                .iter()
                .filter(|(kind, _)| *kind == Kind::Select)
                .count();
            assert_eq!(selects, 0, "{selects} Select calls");
            assert_eq!(busy_calls, decoding, "{busy_calls}/{decoding}");
        }
        reports.push(report);
    }
    reports
}

fn checked(outcomes: &BTreeMap<u64, Outcome>, id: u64, count: usize) {
    let outcome = &outcomes[&id];
    assert_eq!(outcome.tokens.len(), count, "request {id}");
    assert!(outcome.failed.is_none(), "{id}: {:?}", outcome.failed);
    assert!(!outcome.tokens.contains(&POISON), "{id} chose POISON");
    assert!(matches!(outcome.finished, Some((FinishReason::Length, _))));
}

fn alone(lm: &FakeLm, p: &[TokenId], selector: Box<dyn TokenSelector>) -> Vec<TokenId> {
    let mut sc = scheduler(lm, looped(), 1);
    sc.submit(req_with(0, p.to_vec(), 9, selector)).unwrap();
    let reports = sc.run_until_idle(lm, 100).unwrap();
    collect(&reports)[&0].tokens.clone()
}

#[test]
fn greedy_rows_are_chosen_together() {
    let lm = FakeLm::hybrid();
    let counters = Arc::new(Mutex::new(Counters::default()));
    let mut sc = scheduler(&lm, looped(), 3);
    let prompts = [prompt(1, 8), prompt(2, 8), prompt(3, 8)];
    for (index, p) in prompts.iter().enumerate() {
        let selector = Counting::new(&counters, true, true, false);
        sc.submit(req_with(index as u64, p.clone(), 9, Box::new(selector)))
            .unwrap();
    }
    let outcomes = collect(&run_grouped(&mut sc, &lm, &counters, Kind::AcceptChosen));
    for id in 0..3u64 {
        checked(&outcomes, id, 9);
    }
}

#[test]
fn other_rows_are_read_together() {
    let lm = FakeLm::hybrid();
    let counters = Arc::new(Mutex::new(Counters::default()));
    let mut sc = scheduler(&lm, looped(), 3);
    let prompts = [prompt(1, 8), prompt(2, 8), prompt(3, 8)];
    for (index, p) in prompts.iter().enumerate() {
        let selector = Counting::new(&counters, false, false, true);
        sc.submit(req_with(index as u64, p.clone(), 9, Box::new(selector)))
            .unwrap();
    }
    let outcomes = collect(&run_grouped(&mut sc, &lm, &counters, Kind::SelectHost));
    for id in 0..3u64 {
        checked(&outcomes, id, 9);
    }
}

#[test]
fn mixed_requests_get_their_own_tokens() {
    let lm = FakeLm::hybrid();
    let counters = Arc::new(Mutex::new(Counters::default()));
    let prompts = [prompt(1, 8), prompt(2, 8), prompt(3, 8)];
    let mut sc = scheduler(&lm, looped(), 3);
    for (id, selector) in trio(&counters).into_iter().enumerate() {
        sc.submit(req_with(id as u64, prompts[id].clone(), 9, selector))
            .unwrap();
    }
    let mixed = collect(&sc.run_until_idle(&lm, 100).unwrap());
    for (id, selector) in trio(&counters).into_iter().enumerate() {
        let tokens = alone(&lm, &prompts[id], selector);
        assert_eq!(mixed[&(id as u64)].tokens, tokens, "request {id}");
        checked(&mixed, id as u64, 9);
    }
}

#[test]
fn one_failing_choice_ends_one_request() {
    let lm = FakeLm::hybrid();
    let counters = Arc::new(Mutex::new(Counters::default()));
    let prompts = [prompt(1, 8), prompt(2, 8), prompt(3, 8)];
    let mut sc = scheduler(&lm, looped(), 3);
    let mut failing = Counting::new(&counters, true, true, false);
    failing.fail_at = Some(3);
    sc.submit(req_with(0, prompts[0].clone(), 9, Box::new(failing)))
        .unwrap();
    for id in 1..3u64 {
        let selector: Box<dyn TokenSelector> =
            Box::new(Counting::new(&counters, true, true, false));
        sc.submit(req_with(id, prompts[id as usize].clone(), 9, selector))
            .unwrap();
    }
    let outcomes = collect(&sc.run_until_idle(&lm, 100).unwrap());
    assert!(outcomes[&0].failed.is_some(), "the failing request failed");
    assert_eq!(outcomes[&0].tokens.len(), 3);
    for id in 1..3u64 {
        checked(&outcomes, id, 9);
    }
}
