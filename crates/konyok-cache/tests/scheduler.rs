// SPDX-License-Identifier: Apache-2.0

//! The continuous-batching scheduler over the fake hybrid model: interleaving of 3 slots (decode
//! first, then prefill chunks), an 8k-token prompt in bounded steps, KV exhaustion -> `length`,
//! panic isolation per slot, leases held while active.
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use common::*;
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{
    Budget, Event, FinishReason, PromptCacheConfig, Scheduler, SchedulerConfig, SeqRequest,
    SeqStats, SlotConfig, SlotState, StepReport, Unlimited,
};
use konyok_core::{Bytes, ErrorKind};
use konyok_graph::{CausalLm, LayerSchedule};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn cfg(n_slots: usize, step: usize, chunk: usize, page: usize, n_ctx: usize) -> SchedulerConfig {
    SchedulerConfig {
        slots: SlotConfig {
            n_slots,
            step_tokens: step,
            prefill_chunk: chunk,
        },
        n_ctx,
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

fn req(id: u64, p: Vec<u32>, n: usize) -> SeqRequest {
    req_with(id, p, n, Greedy::new().0)
}

fn req_with(id: u64, p: Vec<u32>, n: usize, g: Greedy) -> SeqRequest {
    SeqRequest {
        id,
        prompt: p,
        max_tokens: n,
        selector: Box::new(g),
        adapter: None,
        lease: None,
        use_prompt_cache: true,
        fast: false,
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

#[test]
fn three_slots_interleave_decode_first_then_prefill_chunks() {
    let lm = FakeLm::hybrid();
    let s = looped();
    let mut sc = Scheduler::new(&lm, s, cfg(3, 16, 6, 4, 64), &dev(), Arc::new(Unlimited)).unwrap();
    let prompts = [prompt(1, 13), prompt(2, 25), prompt(3, 2)];
    for (i, p) in prompts.iter().enumerate() {
        sc.submit(req(i as u64, p.clone(), 9)).unwrap();
    }
    let reports = sc.run_until_idle(&lm, 100).unwrap();
    let mut mixed = 0;
    for r in &reports {
        let total: usize = r.planned.iter().map(|p| p.n_tokens).sum();
        assert!(total <= 16, "step {} has {total} tokens", r.step);
        let first_prefill = r.planned.iter().position(|p| p.is_prefill);
        if let Some(f) = first_prefill {
            assert!(
                r.planned[f..].iter().all(|p| p.is_prefill),
                "{:?}",
                r.planned
            );
            assert!(r.planned[f..].iter().all(|p| p.n_tokens <= 6));
            if f > 0 {
                mixed += 1;
            }
        }
        assert!(r.planned.iter().all(|p| p.is_prefill || p.n_tokens == 1));
        assert!(!r.isolated);
    }
    assert!(mixed > 0, "no step mixed decode and prefill");
    assert_eq!(lm.max_batch.load(Ordering::Relaxed), 3);
    assert_eq!(lm.mixed.load(Ordering::Relaxed), 0);
    let out = collect(&reports);
    for (i, p) in prompts.iter().enumerate() {
        let o = &out[&(i as u64)];
        assert_eq!(o.tokens, cold(&lm, s, p, 9), "request {i}");
        assert_eq!(o.finished.as_ref().unwrap().0, FinishReason::Length);
    }
    let slot1: Vec<usize> = reports
        .iter()
        .flat_map(|r| r.planned.iter().filter(|p| p.slot.0 == 1 && p.is_prefill))
        .map(|p| p.n_tokens)
        .collect();
    assert_eq!(slot1, vec![6, 6, 6, 6, 1]);
    assert!(sc.is_idle());
    assert_eq!(sc.store().min_free_pages(), sc.store().n_pages());
}

#[test]
fn an_8k_prompt_runs_in_bounded_steps() {
    let lm = FakeLm::hybrid();
    let s = sequential();
    let mut sc = Scheduler::new(
        &lm,
        s,
        cfg(2, 512, 512, 64, 8300),
        &dev(),
        Arc::new(Unlimited),
    )
    .unwrap();
    let p = prompt(8, 8192);
    sc.submit(req(1, p.clone(), 3)).unwrap();
    let reports = sc.run_until_idle(&lm, 100).unwrap();
    assert_eq!(reports.len(), 18);
    for (i, r) in reports.iter().enumerate() {
        assert_eq!(r.planned.len(), 1);
        let want = if i < 16 { 512 } else { 1 };
        assert_eq!(r.planned[0].n_tokens, want, "step {i}");
    }
    let out = collect(&reports);
    assert_eq!(out[&1].tokens, cold(&lm, s, &p, 3));
}

#[test]
fn page_exhaustion_finishes_with_length_and_never_over_allocates() {
    let lm = FakeLm::hybrid();
    let s = looped();
    let mut c = cfg(2, 64, 8, 4, 64);
    c.kv_pages = Some(8);
    c.prompt_cache.enabled = true;
    let probe = Scheduler::new(&lm, s, c.clone(), &dev(), Arc::new(Unlimited)).unwrap();
    let pool = probe.store().bytes();
    drop(probe);
    let budget = Budget::new(pool.saturating_add(Bytes::mib(1)));
    let mut sc = Scheduler::new(&lm, s, c, &dev(), Arc::new(budget.clone())).unwrap();
    let (a, b) = (prompt(1, 12), prompt(2, 12));
    sc.submit(req(1, a.clone(), 30)).unwrap();
    sc.submit(req(2, b.clone(), 30)).unwrap();
    let reports = sc.run_until_idle(&lm, 200).unwrap();
    let out = collect(&reports);
    let mut exhausted = 0;
    for (id, p) in [(1u64, &a), (2, &b)] {
        let o = &out[&id];
        assert!(o.failed.is_none());
        let (reason, st) = o.finished.clone().unwrap();
        assert_eq!(reason, FinishReason::Length);
        exhausted += usize::from(st.kv_exhausted);
        let n = o.tokens.len();
        assert!(n < 30);
        assert_eq!(o.tokens, cold(&lm, s, p, n), "request {id}");
    }
    assert!(exhausted >= 1);
    sc.submit(req(3, prompt(3, 40), 5)).unwrap();
    let out = collect(&sc.run_until_idle(&lm, 50).unwrap());
    let (reason, st) = out[&3].finished.clone().unwrap();
    assert_eq!(
        (reason, st.generated, st.kv_exhausted),
        (FinishReason::Length, 0, true)
    );
    assert!(budget.used() <= budget.budget());
    sc.store().check_invariants().unwrap();
    sc.prompt_cache_mut().clear();
    assert_eq!(sc.store().min_free_pages(), 8);
    assert!(
        Scheduler::new(
            &lm,
            s,
            cfg(2, 64, 8, 4, 64),
            &dev(),
            Arc::new(Budget::new(Bytes(10)))
        )
        .is_err_and(|e| e.kind() == ErrorKind::OutOfMemory)
    );
}

#[test]
fn lost_device_work_fails_every_slot_and_empties_the_prompt_cache() {
    let lm = FakeLm::kv_only();
    let s = looped();
    let mut settings = cfg(2, 32, 16, 4, 64);
    settings.prompt_cache.enabled = true;
    settings.prompt_cache_pages = 8;
    let mut sc = Scheduler::new(&lm, s, settings, &dev(), Arc::new(Unlimited)).unwrap();
    sc.submit(req(1, prompt(1, 12), 2)).unwrap();
    sc.run_until_idle(&lm, 50).unwrap();
    assert!(!sc.prompt_cache().is_empty());

    for id in 2..5 {
        sc.submit(req(id, prompt(id as u32, 10), 6)).unwrap();
    }
    sc.step(&lm).unwrap();
    lm.lost.fetch_add(1, Ordering::Relaxed);
    let out = collect(&[sc.step(&lm).unwrap()]);
    for id in [2, 3] {
        assert!(out[&id].tokens.is_empty() && out[&id].finished.is_none());
        assert!(out[&id].failed.is_some(), "request {id}");
    }
    assert!(!out.contains_key(&4), "the queued request starts afresh");
    assert!(sc.prompt_cache().is_empty());
    let out = collect(&sc.run_until_idle(&lm, 50).unwrap());
    assert_eq!(out[&4].tokens, cold(&lm, s, &prompt(4, 10), 6));
    sc.store().check_invariants().unwrap();
}

#[test]
fn a_panicking_step_fails_only_its_slot() {
    let lm = FakeLm::hybrid();
    let s = looped();
    let mut sc = Scheduler::new(&lm, s, cfg(4, 32, 8, 4, 64), &dev(), Arc::new(Unlimited)).unwrap();
    let good = [prompt(1, 10), prompt(2, 20)];
    let mut bad = prompt(3, 10);
    bad[4] = POISON;
    sc.submit(req(1, good[0].clone(), 4)).unwrap();
    sc.submit(req(2, bad, 4)).unwrap();
    sc.submit(req(3, good[1].clone(), 4)).unwrap();
    let (mut g, _) = Greedy::new();
    g.panic_at = Some(1);
    sc.submit(req_with(4, prompt(4, 6), 4, g)).unwrap();
    let reports = sc.run_until_idle(&lm, 100).unwrap();
    let out = collect(&reports);
    assert!(
        out[&2]
            .failed
            .as_ref()
            .unwrap()
            .to_string()
            .contains("poisoned")
    );
    assert!(
        out[&4]
            .failed
            .as_ref()
            .unwrap()
            .to_string()
            .contains("selector failure")
    );
    assert_eq!(out[&4].tokens.len(), 1);
    for (id, p) in [(1u64, &good[0]), (3, &good[1])] {
        assert!(out[&id].failed.is_none());
        assert_eq!(out[&id].tokens, cold(&lm, s, p, 4), "request {id}");
    }
    sc.store().check_invariants().unwrap();
    assert_eq!(sc.store().min_free_pages(), sc.store().n_pages());
}

#[test]
fn a_panicking_decode_row_fails_only_its_slot() {
    let lm = FakeLm::hybrid();
    let s = looped();
    let mut sc = Scheduler::new(&lm, s, cfg(3, 32, 8, 4, 64), &dev(), Arc::new(Unlimited)).unwrap();
    let good = [prompt(1, 6), prompt(2, 7)];
    let (mut g, _) = Greedy::new();
    g.poison_at = Some(2);
    sc.submit(req(1, good[0].clone(), 6)).unwrap();
    sc.submit(req_with(2, prompt(3, 5), 6, g)).unwrap();
    sc.submit(req(3, good[1].clone(), 6)).unwrap();
    let reports = sc.run_until_idle(&lm, 100).unwrap();
    assert!(reports.iter().any(|r| r.isolated));
    let out = collect(&reports);
    let error = out[&2].failed.as_ref().unwrap().to_string();
    assert!(error.contains("poisoned"), "{error}");
    assert_eq!(out[&2].tokens.len(), 3);
    for (id, p) in [(1u64, &good[0]), (3, &good[1])] {
        assert_eq!(out[&id].tokens, cold(&lm, s, p, 6), "request {id}");
    }
    sc.store().check_invariants().unwrap();
    assert_eq!(sc.store().min_free_pages(), sc.store().n_pages());
}

#[test]
fn leases_are_held_while_active_and_requests_validate() {
    let lm = FakeLm::kv_only();
    let s = sequential();
    let mut sc = Scheduler::new(&lm, s, cfg(1, 16, 4, 4, 32), &dev(), Arc::new(Unlimited)).unwrap();
    let lease = Arc::new(());
    let mut r = req(1, prompt(1, 6), 3);
    r.lease = Some(Box::new(lease.clone()));
    sc.submit(r).unwrap();
    sc.submit(req(2, prompt(2, 3), 1)).unwrap();
    let first = sc.step(&lm).unwrap();
    assert_eq!(first.planned.len(), 1);
    assert_eq!(Arc::strong_count(&lease), 2);
    let st = sc.status();
    assert_eq!(st.queued, 1);
    assert_eq!(st.slots[0].request, Some(1));
    assert_eq!(st.slots[0].state, SlotState::Prefill { done: 4, total: 6 });
    sc.run_until_idle(&lm, 50).unwrap();
    assert_eq!(Arc::strong_count(&lease), 1);

    let mut r = req(3, prompt(3, 9), 5);
    r.lease = Some(Box::new(lease.clone()));
    sc.submit(r).unwrap();
    sc.step(&lm).unwrap();
    assert!(sc.cancel(3));
    assert!(!sc.cancel(3));
    assert_eq!(Arc::strong_count(&lease), 1);
    assert!(sc.is_idle());

    assert_eq!(
        sc.submit(req(4, vec![], 1)).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sc.submit(req(5, prompt(5, 33), 1)).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    sc.submit(req(6, prompt(6, 4), 0)).unwrap();
    let out = collect(&sc.run_until_idle(&lm, 5).unwrap());
    assert_eq!(out[&6].finished.as_ref().unwrap().0, FinishReason::Length);
    assert!(out[&6].tokens.is_empty());
    for i in 0..8 {
        sc.submit(req(10 + i, prompt(1, 4), 1)).unwrap();
    }
    assert_eq!(
        sc.submit(req(99, prompt(1, 4), 1)).unwrap_err().kind(),
        ErrorKind::Busy
    );
    let mut sc2 =
        Scheduler::new(&lm, s, cfg(1, 64, 64, 4, 32), &dev(), Arc::new(Unlimited)).unwrap();
    sc2.submit(req(7, prompt(7, 32), 5)).unwrap();
    let out = collect(&sc2.run_until_idle(&lm, 5).unwrap());
    assert_eq!(out[&7].tokens.len(), 1);
    assert_eq!(out[&7].finished.as_ref().unwrap().0, FinishReason::Length);
}
