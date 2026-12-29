// SPDX-License-Identifier: Apache-2.0

//! The exact mode keeps the bit-identity rule above 8 requests: unless every request allows rounded
//! products, the decoding rows of a step run in calls of at most 8 (`EXACT_ROWS`), and every request
//! gets the tokens of a run alone.
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use common::*;
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{
    Event, FinishReason, PromptCacheConfig, Scheduler, SchedulerConfig, SeqRequest, SeqStats,
    SlotConfig, StepReport, Unlimited,
};
use konyok_graph::{CausalLm, LayerSchedule};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn cfg(slots: usize, step: usize, chunk: usize, page: usize, ctx: usize) -> SchedulerConfig {
    SchedulerConfig {
        slots: SlotConfig {
            n_slots: slots,
            step_tokens: step,
            prefill_chunk: chunk,
        },
        n_ctx: ctx,
        page_tokens: page,
        kv_pages: None,
        prompt_cache_pages: 0,
        max_queue: 10,
        prompt_cache: PromptCacheConfig {
            enabled: false,
            ..PromptCacheConfig::default()
        },
        owner: "fake".into(),
        speculative: Default::default(),
    }
}

fn req_with(id: u64, p: Vec<u32>, n: usize, g: Greedy, fast: bool) -> SeqRequest {
    SeqRequest {
        id,
        prompt: p,
        max_tokens: n,
        selector: Box::new(g),
        adapter: None,
        lease: None,
        use_prompt_cache: true,
        fast,
        drafter: None,
        stream: None,
        media: Vec::new(),
    }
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

fn cold(lm: &FakeLm, s: &'static dyn LayerSchedule, p: &[u32], n: usize) -> Vec<u32> {
    let mut c = ContiguousSequenceCache::new(&lm.cache_layout(s).unwrap(), 9000);
    direct(lm, s, &mut c, p, p.len(), n).0
}

/// Ten slots, ten requests of 12 tokens each, all submitted at once: every request decodes beside
/// the other nine from step 2 on.
fn ten(fast: impl Fn(usize) -> bool) -> (FakeLm, Scheduler, Vec<Vec<u32>>) {
    let lm = FakeLm::hybrid();
    let s = looped();
    let mut sc =
        Scheduler::new(&lm, s, cfg(10, 16, 4, 4, 64), &dev(), Arc::new(Unlimited)).unwrap();
    let prompts: Vec<Vec<u32>> = (0..10).map(|i| prompt(i, 2)).collect();
    for (i, p) in prompts.iter().enumerate() {
        sc.submit(req_with(i as u64, p.clone(), 12, Greedy::new().0, fast(i)))
            .unwrap();
    }
    (lm, sc, prompts)
}

/// All ten requests exact: the decoding rows run in calls of eight, and every request keeps the
/// tokens of a run alone.
#[test]
fn exact_requests_run_in_calls_of_eight() {
    let (lm, mut sc, prompts) = ten(|_| false);
    let s = looped();
    let reports = sc.run_until_idle(&lm, 200).unwrap();
    assert_eq!(lm.max_batch.load(Ordering::Relaxed), 8);
    let out = collect(&reports);
    for (i, p) in prompts.iter().enumerate() {
        let o = &out[&(i as u64)];
        assert_eq!(o.tokens, cold(&lm, s, p, 12), "request {i}");
        assert_eq!(o.finished.as_ref().unwrap().0, FinishReason::Length);
    }
}

/// All ten requests allow rounded products: the decoding rows stay in one call of ten.
#[test]
fn fast_requests_share_one_call() {
    let (lm, mut sc, _prompts) = ten(|_| true);
    let reports = sc.run_until_idle(&lm, 200).unwrap();
    assert_eq!(lm.max_batch.load(Ordering::Relaxed), 10);
    assert!(!reports.is_empty());
}

/// One exact request among nine fast ones: the call still holds at most eight decoding rows.
#[test]
fn one_exact_request_limits_the_call() {
    let (lm, mut sc, _prompts) = ten(|i| i != 0);
    let reports = sc.run_until_idle(&lm, 200).unwrap();
    assert_eq!(lm.max_batch.load(Ordering::Relaxed), 8);
    assert!(!reports.is_empty());
}
