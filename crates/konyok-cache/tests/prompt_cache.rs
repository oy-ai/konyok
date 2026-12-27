// SPDX-License-Identifier: Apache-2.0

//! Prompt cache through the scheduler: hits give outputs identical to a cold run (KV-only restores
//! at the exact common prefix, hybrid restores from the latest checkpoint within it), tokens saved
//! are reported, eviction follows the policy and the memory reservations.
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use common::*;
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{
    Budget, CachePolicy, CachePolicyRegistry, EntryStats, Event, FinishReason, MemoryReservation,
    PromptCacheConfig, Scheduler, SchedulerConfig, SeqRequest, SeqStats, SlotConfig, Unlimited,
};
use konyok_core::{Bytes, Plugin, register};
use konyok_graph::{CausalLm, LayerSchedule};
use std::sync::Arc;

/// Evicts the longest entry first (to tell policies apart from LRU).
#[derive(Debug)]
struct LongestFirst;

impl Plugin for LongestFirst {
    fn id(&self) -> &'static str {
        "test_longest_first"
    }
}

impl CachePolicy for LongestFirst {
    fn score(&self, e: &EntryStats) -> f64 {
        -(e.tokens as f64)
    }
}

register!(CachePolicyRegistry, LongestFirst);

fn cfg(page: usize, chunk: usize, every: usize) -> SchedulerConfig {
    SchedulerConfig {
        slots: SlotConfig {
            n_slots: 2,
            step_tokens: 64,
            prefill_chunk: chunk,
        },
        n_ctx: 128,
        page_tokens: page,
        kv_pages: None,
        prompt_cache_pages: 64,
        max_queue: 8,
        prompt_cache: PromptCacheConfig {
            checkpoint_every: every,
            ..PromptCacheConfig::default()
        },
        owner: "fake".into(),
        speculative: Default::default(),
    }
}

fn sched(
    lm: &FakeLm,
    s: &'static dyn LayerSchedule,
    c: SchedulerConfig,
    mem: Arc<dyn MemoryReservation>,
) -> Scheduler {
    Scheduler::new(lm, s, c, &dev(), mem).unwrap()
}

/// Run one request to completion; (tokens, logits, stats).
fn run(
    s: &mut Scheduler,
    lm: &FakeLm,
    id: u64,
    p: &[u32],
    n: usize,
) -> (Vec<u32>, Vec<Vec<f32>>, SeqStats) {
    let (g, log) = Greedy::new();
    s.submit(SeqRequest {
        id,
        prompt: p.to_vec(),
        max_tokens: n,
        selector: Box::new(g),
        adapter: None,
        lease: None,
        use_prompt_cache: true,
        fast: false,
        drafter: None,
        stream: None,
        media: Vec::new(),
    })
    .unwrap();
    let mut toks = Vec::new();
    let mut stats = None;
    for r in s.run_until_idle(lm, 1000).unwrap() {
        for e in r.events {
            match e {
                Event::Token { id, .. } => toks.push(id),
                Event::Finished {
                    reason, stats: st, ..
                } => {
                    assert_eq!(reason, FinishReason::Length);
                    stats = Some(st);
                }
                Event::Failed { error, .. } => panic!("request failed: {error}"),
            }
        }
    }
    let logs = log.lock().unwrap().clone();
    (toks, logs, stats.unwrap())
}

fn cold(
    lm: &FakeLm,
    s: &'static dyn LayerSchedule,
    p: &[u32],
    n: usize,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut c = ContiguousSequenceCache::new(&lm.cache_layout(s).unwrap(), 256);
    direct(lm, s, &mut c, p, p.len(), n)
}

fn diverge(base: &[u32], at: usize, tail: usize) -> Vec<u32> {
    let mut p = base[..at].to_vec();
    let first = (base[at] + 1) % (VOCAB as u32 - 1);
    p.push(first);
    p.extend(prompt(77, tail - 1));
    p
}

#[test]
fn hybrid_hit_restores_the_latest_checkpoint_and_equals_a_cold_run() {
    let lm = FakeLm::hybrid();
    let s = looped();
    let mut sc = sched(&lm, s, cfg(4, 8, 12), Arc::new(Unlimited));
    let a = prompt(1, 40);
    let (ta, la, st) = run(&mut sc, &lm, 1, &a, 5);
    assert_eq!((ta.clone(), la), cold(&lm, s, &a, 5));
    assert_eq!(st.cached_tokens, 0);
    assert_eq!(sc.prompt_cache().stats().checkpoints_taken, 4);

    let b = diverge(&a, 30, 10);
    let (tb, lb, st) = run(&mut sc, &lm, 2, &b, 5);
    assert_eq!((tb, lb), cold(&lm, s, &b, 5));
    assert_eq!(st.restored_checkpoint, Some(16));
    assert_eq!(st.cached_tokens, 16);

    let mut c = a.clone();
    c.extend_from_slice(&ta[..4]);
    c.extend(prompt(5, 6));
    let (tc, lc, st) = run(&mut sc, &lm, 3, &c, 4);
    assert_eq!((tc, lc), cold(&lm, s, &c, 4));
    assert_eq!(st.restored_checkpoint, Some(44));
    assert_eq!(st.cached_tokens, 44);

    let stats = sc.prompt_cache().stats();
    assert_eq!(stats.hits, 2);
    assert_eq!(stats.tokens_saved, 60);
    sc.store().check_invariants().unwrap();
    sc.prompt_cache_mut().clear();
    assert_eq!(sc.store().min_free_pages(), sc.store().n_pages());
}

#[test]
fn kv_only_hit_restores_the_exact_prefix_with_copy_on_write() {
    let lm = FakeLm::kv_only();
    let s = sequential();
    let mut sc = sched(&lm, s, cfg(4, 8, 0), Arc::new(Unlimited));
    let a = prompt(2, 40);
    let (ta, la, _) = run(&mut sc, &lm, 1, &a, 3);
    assert_eq!((ta, la), cold(&lm, s, &a, 3));
    let b = diverge(&a, 30, 9);
    let (tb, lb, st) = run(&mut sc, &lm, 2, &b, 3);
    assert_eq!((tb, lb), cold(&lm, s, &b, 3));
    assert_eq!(st.cached_tokens, 30);
    assert_eq!(st.restored_checkpoint, None);
    let (ta2, la2, st) = run(&mut sc, &lm, 3, &a, 3);
    assert_eq!((ta2, la2), cold(&lm, s, &a, 3));
    assert_eq!(st.cached_tokens, 39);
    let (_, _, st) = run(&mut sc, &lm, 4, &prompt(9, 20), 2);
    assert_eq!(st.cached_tokens, 0);
    sc.store().check_invariants().unwrap();
}

fn entry_lens(sc: &Scheduler) -> Vec<usize> {
    let mut v: Vec<usize> = sc
        .prompt_cache()
        .entry_tokens()
        .iter()
        .map(|t| t.len())
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn eviction_follows_the_policy() {
    let lm = FakeLm::kv_only();
    for (policy, want) in [("lru", vec![12, 30]), ("test_longest_first", vec![12, 20])] {
        let mut c = cfg(4, 8, 0);
        c.prompt_cache.max_entries = 2;
        c.prompt_cache.policy = policy.into();
        let mut sc = sched(&lm, sequential(), c, Arc::new(Unlimited));
        for (i, n) in [20usize, 30, 12].into_iter().enumerate() {
            run(&mut sc, &lm, i as u64, &prompt(10 + i as u32, n), 1);
        }
        assert_eq!(entry_lens(&sc), want, "{policy}");
        assert_eq!(sc.prompt_cache().stats().evictions, 1);
    }
    let mut c = cfg(4, 8, 0);
    c.prompt_cache.policy = "no_such_policy".into();
    assert!(Scheduler::new(&lm, sequential(), c, &dev(), Arc::new(Unlimited)).is_err());
}

#[test]
fn checkpoints_reserve_memory_and_refusals_evict_then_skip() {
    let lm = FakeLm::hybrid();
    let s = looped();
    let c = cfg(4, 8, 8);
    let probe = sched(&lm, s, c.clone(), Arc::new(Unlimited));
    let pool = probe.store().bytes();
    drop(probe);
    let ck = Bytes(2 * ((D + S * S) * 4) as u64);
    let budget = Budget::new(pool.saturating_add(Bytes(ck.0 * 2)));
    let mut sc = sched(&lm, s, c, Arc::new(budget.clone()));
    assert_eq!(budget.used(), pool);

    let a = prompt(3, 40);
    let (ta, la, _) = run(&mut sc, &lm, 1, &a, 3);
    assert_eq!((ta, la), cold(&lm, s, &a, 3));
    let st = sc.prompt_cache().stats();
    assert_eq!(st.checkpoints_taken, 2);
    assert!(st.checkpoints_refused > 0);
    assert_eq!(st.entries, 1);
    assert_eq!(st.checkpoint_bytes, Bytes(ck.0 * 2));
    assert!(budget.used() <= budget.budget());

    let b = prompt(4, 30);
    let (tb, lb, _) = run(&mut sc, &lm, 2, &b, 3);
    assert_eq!((tb, lb), cold(&lm, s, &b, 3));
    let st = sc.prompt_cache().stats();
    assert_eq!(st.evictions, 1);
    assert_eq!(st.entries, 1);
    assert!(budget.refused() > 0);
    assert!(budget.used() <= budget.budget());
    sc.store().check_invariants().unwrap();
    drop(sc);
    assert_eq!(budget.used(), Bytes::ZERO);
}
