// SPDX-License-Identifier: Apache-2.0

//! M3 W5-01: the prompt cache slots over a mock [`DeviceDecode`] (moved from `ds:pcache.rs`).
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/dev.rs"]
mod dev;

use dev::Dev;
use konyok_cache::snap::{CacheOpts, Outcome, PromptCache};
use konyok_graph::{DeviceDecode, Snap};

fn conv(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| seed.wrapping_mul(7919).wrapping_add(i.wrapping_mul(31)) % 50_000)
        .collect()
}

/// Prefill `pk[keep..]` after `prepare` (as the engine's forward would).
fn run(d: &mut Dev, pk: &[u32], keep: usize) {
    assert_eq!(d.pos(), keep);
    for c in pk[keep..].chunks(d.chunk()) {
        d.prefill(c, None, false, None, &[]).unwrap();
    }
}

/// One request: prepare, prefill, then `out` generated positions; returns the outcome.
fn turn(
    c: &mut PromptCache<u32>,
    d: &mut Dev,
    keys: &mut Vec<u32>,
    pk: &[u32],
    out: &[u32],
) -> Outcome {
    keys.truncate(d.pos());
    let o = c.prepare(d, keys, pk, true).unwrap();
    assert_eq!(
        &d.st[..],
        &Dev::expect(&pk[..o.keep])[..],
        "wrong state after prepare"
    );
    run(d, pk, o.keep);
    keys.truncate(o.keep);
    keys.extend_from_slice(&pk[o.keep..]);
    let mut full = pk.to_vec();
    full.extend_from_slice(out);
    run(d, &full, pk.len());
    keys.extend_from_slice(out);
    o
}

fn new_dev() -> (Dev, Vec<u32>) {
    (Dev::new(), Vec::new())
}

#[test]
fn two_conversations_alternated_hit_on_every_second_visit() {
    let mut c = PromptCache::new(CacheOpts {
        slots: 3,
        budget: 1 << 30,
        ..CacheOpts::default()
    });
    let (mut d, mut keys) = new_dev();
    let a = conv(1, 20_000);
    let b = conv(2, 20_000);
    let ga = conv(3, 300);
    let gb = conv(4, 300);
    assert_eq!(turn(&mut c, &mut d, &mut keys, &a, &ga).keep, 0);
    let o = turn(&mut c, &mut d, &mut keys, &b, &gb);
    assert_eq!((o.keep, o.saved.map(|s| s.0)), (0, Some(20_300)), "{o:?}");
    let o = turn(&mut c, &mut d, &mut keys, &a, &ga);
    assert_eq!(o.restored.map(|r| r.0), Some(19_998), "{o:?}");
    assert_eq!(
        o.saved.map(|s| s.0),
        Some(20_300),
        "B saved before the restore: {o:?}"
    );
    let o = turn(&mut c, &mut d, &mut keys, &b, &gb);
    assert_eq!(o.restored.map(|r| r.0), Some(19_998), "{o:?}");
    let mut a2 = a.clone();
    a2.extend_from_slice(&ga[..200]);
    a2.extend(conv(5, 500));
    let o = turn(&mut c, &mut d, &mut keys, &a2, &conv(6, 100));
    assert_eq!(o.restored.map(|r| r.0), Some(20_200), "{o:?}");
    let o = turn(&mut c, &mut d, &mut keys, &conv(7, 40), &[]);
    assert!(o.slots <= 2, "{o:?}");
    assert!(d.loads >= 3);
}

#[test]
fn same_conversation_turns_never_save() {
    let mut c = PromptCache::new(CacheOpts::default());
    let (mut d, mut keys) = new_dev();
    let mut p = conv(1, 5000);
    for k in 0..5 {
        let g = conv(10 + k, 400);
        let o = turn(&mut c, &mut d, &mut keys, &p, &g);
        assert!(o.saved.is_none() && o.restored.is_none(), "{o:?}");
        p.extend_from_slice(&g[..200]);
        p.extend(conv(20 + k, 300));
    }
    assert_eq!(d.saves, 0);
}

#[test]
fn a_short_request_between_turns_does_not_cost_the_prefix() {
    let mut c = PromptCache::new(CacheOpts::default());
    let (mut d, mut keys) = new_dev();
    let p = conv(1, 50_000);
    turn(&mut c, &mut d, &mut keys, &p, &conv(2, 100));
    let o = turn(&mut c, &mut d, &mut keys, &conv(3, 40), &conv(4, 8));
    assert_eq!(o.saved.map(|s| s.0), Some(50_100));
    let mut p2 = p.clone();
    p2.extend(conv(5, 300));
    let o = turn(&mut c, &mut d, &mut keys, &p2, &[]);
    assert_eq!(o.restored.map(|r| r.0), Some(50_000), "{o:?}");
    assert_eq!(d.saves, 1);
}

#[test]
fn lru_and_budget_bound_the_snapshots() {
    let opts = CacheOpts {
        slots: 2,
        budget: 3 * 3000 * 8,
        min_tokens: 100,
        ..CacheOpts::default()
    };
    let mut c = PromptCache::new(opts);
    let (mut d, mut keys) = new_dev();
    let cs: Vec<Vec<u32>> = (0..4).map(|i| conv(100 + i, 3000)).collect();
    for p in &cs {
        let o = turn(&mut c, &mut d, &mut keys, p, &[]);
        assert!(o.slots <= 2 && o.bytes <= opts.budget, "{o:?}");
    }
    let o = turn(&mut c, &mut d, &mut keys, &cs[0], &[]);
    assert!(o.restored.is_none(), "{o:?}");
    let o = turn(&mut c, &mut d, &mut keys, &cs[2], &[]);
    assert!(o.restored.is_some(), "{o:?}");
    let mut c = PromptCache::new(CacheOpts {
        budget: 1000,
        min_tokens: 100,
        ..opts
    });
    let (mut d, mut keys) = new_dev();
    turn(&mut c, &mut d, &mut keys, &cs[0], &[]);
    let o = turn(&mut c, &mut d, &mut keys, &cs[1], &[]);
    assert_eq!((o.slots, o.bytes), (0, 0));
}

/// The live sequence as a disk snapshot would hold it (the disk tier's `persist_live`); the
/// snapshot is returned too, as the files a restart indexes again.
fn persist(
    c: &mut PromptCache<u32>,
    d: &mut Dev,
    keys: &[u32],
    files: &mut Vec<(Vec<u32>, usize, usize, Snap)>,
) -> bool {
    let (lo, plen) = c.live_range(keys.len());
    if c.disk_covers(keys, plen) {
        return false;
    }
    let s = d.export(lo, keys.len()).unwrap();
    let b = s.bytes();
    let plen = plen.min(keys.len());
    files.push((keys.to_vec(), plen, lo, s.clone()));
    c.add_disk(keys.to_vec(), plen, lo, s, b)
}

#[test]
fn disk_snapshots_survive_a_restart_and_restore_like_slots() {
    let mut c = PromptCache::new(CacheOpts::default());
    c.disk_budget = 1 << 30;
    let (mut d, mut keys) = new_dev();
    let mut files = Vec::new();
    let a = conv(1, 20_000);
    let ga = conv(2, 300);
    turn(&mut c, &mut d, &mut keys, &a, &ga);
    assert!(persist(&mut c, &mut d, &keys, &mut files));
    assert!(!persist(&mut c, &mut d, &keys, &mut files));
    let mut c = PromptCache::new(CacheOpts::default());
    c.disk_budget = 1 << 30;
    for (k, p, lo, s) in files.drain(..) {
        let b = s.bytes();
        assert!(c.add_disk(k, p, lo, s, b));
    }
    let (mut d, mut keys) = new_dev();
    let mut a2 = a.clone();
    a2.extend_from_slice(&ga[..250]);
    a2.extend(conv(3, 400));
    let o = turn(&mut c, &mut d, &mut keys, &a2, &conv(4, 100));
    assert_eq!(
        (o.restored.map(|r| r.0), o.from_disk),
        (Some(20_250), true),
        "{o:?}"
    );
    assert!(persist(&mut c, &mut d, &keys, &mut files));
    assert_eq!(c.disk_len(), 1);
    assert_eq!(c.take_dropped().len(), 1);
    assert!(c.disk_covers(&a, a.len()));
}

#[test]
fn disk_budget_and_lru() {
    let mut c = PromptCache::new(CacheOpts {
        slots: 0,
        min_tokens: 100,
        ..CacheOpts::default()
    });
    c.disk_budget = 3 * 3000 * 8 + 100;
    let (mut d, mut keys) = new_dev();
    let mut files = Vec::new();
    let cs: Vec<Vec<u32>> = (0..5).map(|i| conv(100 + i, 3000)).collect();
    for p in &cs[..3] {
        turn(&mut c, &mut d, &mut keys, p, &[]);
        assert!(persist(&mut c, &mut d, &keys, &mut files));
    }
    assert_eq!((c.disk_len(), c.take_dropped().len()), (3, 0));
    let o = turn(&mut c, &mut d, &mut keys, &cs[0], &[]);
    assert!(o.from_disk, "{o:?}");
    turn(&mut c, &mut d, &mut keys, &cs[3], &[]);
    assert!(persist(&mut c, &mut d, &keys, &mut files));
    assert!(c.disk_bytes() <= c.disk_budget);
    let gone = c.take_dropped();
    assert_eq!(gone.len(), 1);
    assert_eq!(gone[0].hi, 3000);
    let hashes: Vec<u64> = gone[0].sections[0]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b))
        .collect();
    assert_eq!(hashes, Dev::expect(&cs[1]), "the LRU one (1) goes");
    assert!(c.disk_covers(&cs[0], cs[0].len()), "0 was used: kept");
    let big = conv(9, 20_000);
    turn(&mut c, &mut d, &mut keys, &big, &[]);
    assert!(!persist(&mut c, &mut d, &keys, &mut files));
    assert_eq!(c.disk_len(), 3);
}

#[test]
fn a_disk_snapshot_that_fails_to_load_falls_back_to_the_live_prefix() {
    let mut c = PromptCache::new(CacheOpts {
        slots: 0,
        ..CacheOpts::default()
    });
    c.disk_budget = 1 << 30;
    let (mut d, mut keys) = new_dev();
    let a = conv(1, 8000);
    turn(&mut c, &mut d, &mut keys, &a, &[]);
    let (lo, plen) = c.live_range(keys.len());
    let mut s = d.export(lo, keys.len()).unwrap();
    s.meta = vec![1];
    c.add_disk(keys.clone(), plen, lo, s, 1000);
    let b = conv(5, 50);
    turn(&mut c, &mut d, &mut keys, &b, &[]);
    let o = turn(&mut c, &mut d, &mut keys, &a, &[]);
    assert!(o.load_error.is_some() && o.restored.is_none(), "{o:?}");
    assert_eq!(c.take_dropped().len(), 1);
    assert_eq!(c.disk_len(), 0);
}

#[test]
fn restore_points_respect_the_window() {
    let mut c = PromptCache::new(CacheOpts::default());
    let (mut d, mut keys) = new_dev();
    let a = conv(1, 20_000);
    let mut b = a[..10_000].to_vec();
    b.extend(conv(2, 10_000));
    turn(&mut c, &mut d, &mut keys, &a, &[]);
    let o = turn(&mut c, &mut d, &mut keys, &b, &[]);
    assert_eq!((o.keep, o.restored), (10_000, None), "{o:?}");
    assert!(o.saved.is_some());
    let o = turn(&mut c, &mut d, &mut keys, &a, &[]);
    assert_eq!(o.restored.map(|r| r.0), Some(19_998), "{o:?}");
    let o = turn(&mut c, &mut d, &mut keys, &b, &[]);
    assert_eq!(o.restored.map(|r| r.0), Some(19_998), "{o:?}");
}

#[test]
fn opts_from_extra() {
    let o = CacheOpts::from_extra(
        &serde_json::json!({"prompt_cache_slots": 5, "prompt_cache_mib": 64}),
    );
    assert_eq!(
        (o.slots, o.budget, o.min_tokens),
        (5, 64 << 20, CacheOpts::default().min_tokens)
    );
}

/// A device whose snapshots resume only at their end, at a multiple of 64 the prompt passed
/// (`Dev`: [`Dev::whole`]).
fn end_only() -> (Dev, Vec<u32>) {
    let mut d = Dev::new();
    d.end_only = true;
    (d, Vec::new())
}

fn strict() -> CacheOpts {
    CacheOpts {
        share_prefix: false,
        ..CacheOpts::default()
    }
}

#[test]
fn a_snapshot_of_an_end_only_device_is_taken_where_it_resumes() {
    let mut c = PromptCache::new(strict());
    let (mut d, mut keys) = end_only();
    let a = conv(1, 5000);
    let b = conv(2, 3000);
    turn(&mut c, &mut d, &mut keys, &a, &conv(3, 200));
    let o = turn(&mut c, &mut d, &mut keys, &b, &conv(4, 200));
    assert_eq!(o.saved.map(|s| s.0), Some(4992), "{o:?}");
    let mut next = a.clone();
    next.extend(conv(5, 300));
    let o = turn(&mut c, &mut d, &mut keys, &next, &[]);
    assert_eq!(o.restored.map(|r| r.0), Some(4992), "{o:?}");
    assert_eq!(o.saved.map(|s| s.0), Some(2944), "{o:?}");
    let s = c.stats();
    assert_eq!((s.lookups, s.hits, s.tokens_saved), (3, 1, 4992));
    assert!(s.refused.is_empty());
}

#[test]
fn conversations_that_start_alike_share_the_start_and_lose_nothing() {
    let mut c = PromptCache::new(strict());
    let (mut d, mut keys) = new_dev();
    let system = conv(1, 10_000);
    let a = [system.clone(), conv(2, 100)].concat();
    let b = [system, conv(3, 100)].concat();
    turn(&mut c, &mut d, &mut keys, &a, &conv(4, 50));
    let o = turn(&mut c, &mut d, &mut keys, &b, &conv(5, 50));
    assert_eq!((o.keep, o.restored), (10_000, None), "{o:?}");
    assert_eq!(o.saved.map(|s| s.0), Some(10_150), "{o:?}");
    let next = [a.clone(), conv(6, 20)].concat();
    let o = turn(&mut c, &mut d, &mut keys, &next, &[]);
    assert_eq!(o.restored.map(|r| r.0), Some(10_100), "{o:?}");
    assert_eq!(c.len(), 2);
}

/// A sequence that can only go back to one position lends that one, and only to a prompt that is the
/// same up to there; its own next turn still finds it.
#[test]
fn a_copy_is_lent_only_up_to_the_first_key_that_differs() {
    let mut store: PromptCache<u32> = PromptCache::new(strict());
    let mut own = PromptCache::new(strict());
    let (mut d, mut keys) = end_only();
    let first = conv(1, 5000);
    turn(&mut own, &mut d, &mut keys, &first, &conv(2, 200));
    let held = d.pos();
    for (differs, start) in [(4999, 4992), (4992, 4992), (4991, 0), (10, 0)] {
        let mut prompt = first.clone();
        prompt[differs] += 1;
        assert_eq!(own.live_shared(&keys, &prompt), 0, "not its next turn");
        assert_eq!(PromptCache::<u32>::live_start(&d, &keys, &prompt), start);
        if start == 0 {
            continue;
        }
        own.swap_store(&mut store);
        assert!(own.lend(&mut d, &keys, start));
        own.swap_store(&mut store);
        assert_eq!((d.pos(), keys.len()), (held, held), "the sequence stays");
        let (mut other, mut other_keys) = end_only();
        let mut borrower = PromptCache::new(strict());
        borrower.swap_store(&mut store);
        let o = turn(&mut borrower, &mut other, &mut other_keys, &prompt, &[]);
        borrower.swap_store(&mut store);
        assert_eq!(o.restored.map(|r| r.0), Some(start), "{o:?}");
        assert!(store.drop_snapshots() > 0);
    }
    let next = [first, conv(3, 50)].concat();
    assert_eq!(own.live_shared(&keys, &next), 5000);
}

#[test]
fn a_refused_snapshot_is_counted_by_reason() {
    use konyok_cache::snap::Refusal;
    use konyok_cache::{Budget, MemoryReservation};
    use std::sync::Arc;
    let (a, b) = (conv(1, 5000), conv(2, 5000));
    let refused = |c: &PromptCache<u32>| -> Vec<(&str, u64)> {
        c.stats()
            .refused
            .iter()
            .map(|(why, &n)| (why.name(), n))
            .collect()
    };
    let visit = |c: &mut PromptCache<u32>, d: &mut Dev| {
        let mut keys = Vec::new();
        turn(c, d, &mut keys, &a, &[]);
        turn(c, d, &mut keys, &b, &[])
    };
    let mut c = PromptCache::new(strict());
    let (mut d, _) = end_only();
    d.export_fails = true;
    assert!(visit(&mut c, &mut d).saved.is_none());
    assert_eq!(refused(&c), [("export", 1)]);
    let mut c = PromptCache::new(CacheOpts {
        budget: 1000,
        ..strict()
    });
    let (mut d, _) = end_only();
    visit(&mut c, &mut d);
    assert_eq!((refused(&c), d.saves), (vec![("budget", 1)], 0));
    let memory = Budget::new(konyok_core::Bytes(1000));
    let shared: Arc<dyn MemoryReservation> = Arc::new(memory.clone());
    let mut c = PromptCache::new(strict()).with_memory(shared, "m/prompt_cache".into());
    let (mut d, _) = end_only();
    visit(&mut c, &mut d);
    assert_eq!((refused(&c), d.saves), (vec![("memory", 1)], 0));
    memory.set_budget(konyok_core::Bytes(50_000));
    let mut keys = Vec::new();
    d.truncate(0);
    for seed in 3..6 {
        turn(&mut c, &mut d, &mut keys, &conv(seed, 5000), &[]);
        assert!(memory.used().0 <= 50_000);
    }
    assert_eq!((c.len(), c.stats().evicted), (1, 1));
    assert_eq!(c.drop_snapshots(), 1);
    assert_eq!(memory.used().0, 0);
    let mut c = PromptCache::new(strict());
    let (mut d, _) = end_only();
    let mut keys = Vec::new();
    turn(&mut c, &mut d, &mut keys, &a, &[]);
    turn(&mut c, &mut d, &mut keys, &b, &[]);
    d.import_fails = true;
    let next = [a.clone(), conv(9, 10)].concat();
    let o = turn(&mut c, &mut d, &mut keys, &next, &[]);
    assert_eq!((o.keep, o.restored), (0, None));
    assert_eq!(refused(&c), [("restore", 1)]);
    assert_eq!(Refusal::Restore.name(), "restore");
}

#[test]
fn sequences_share_one_store() {
    let mut store: PromptCache<u32> = PromptCache::new(strict());
    let mut slots: Vec<(PromptCache<u32>, Dev, Vec<u32>)> = (0..2)
        .map(|_| {
            let (d, keys) = end_only();
            (PromptCache::new(strict()), d, keys)
        })
        .collect();
    let mut run = |slot: usize, prompt: &[u32]| {
        let (c, d, keys) = &mut slots[slot];
        c.swap_store(&mut store);
        let o = turn(c, d, keys, prompt, &conv(8, 30));
        c.swap_store(&mut store);
        o
    };
    let (a, b) = (conv(1, 4000), conv(2, 4000));
    run(0, &a);
    run(1, &b);
    run(0, &conv(3, 4000));
    let next = [a, conv(4, 100)].concat();
    let o = run(1, &next);
    assert_eq!(o.restored.map(|r| r.0), Some(3968), "{o:?}");
    let next = [b, conv(5, 100)].concat();
    let o = run(0, &next);
    assert_eq!(o.restored.map(|r| r.0), Some(3968), "{o:?}");
    assert_eq!(store.stats().hits, 2);
}

#[test]
fn the_copy_of_a_running_conversation_goes_first() {
    let mut c = PromptCache::new(CacheOpts {
        slots: 2,
        ..strict()
    });
    let (mut d, mut keys) = end_only();
    let (a, b, x) = (conv(1, 2000), conv(2, 2000), conv(3, 2000));
    turn(&mut c, &mut d, &mut keys, &a, &[]);
    turn(&mut c, &mut d, &mut keys, &b, &[]);
    let next = [a, conv(4, 100)].concat();
    let o = turn(&mut c, &mut d, &mut keys, &next, &[]);
    assert_eq!(o.restored.map(|r| r.0), Some(1984), "{o:?}");
    d.truncate(0);
    keys.clear();
    turn(&mut c, &mut d, &mut keys, &x, &[]);
    turn(&mut c, &mut d, &mut keys, &conv(5, 2000), &[]);
    let next = [b, conv(6, 100)].concat();
    let o = turn(&mut c, &mut d, &mut keys, &next, &[]);
    assert_eq!(o.restored.map(|r| r.0), Some(1984), "{o:?}");
}
