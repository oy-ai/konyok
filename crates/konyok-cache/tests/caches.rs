// SPDX-License-Identifier: Apache-2.0

//! Paged and contiguous caches give identical outputs (hybrid fake model, sequential and looped
//! schedules, random chunkings and page sizes), and the page pool is left consistent.
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{PagedConfig, PagedKvStore, PagedSequenceCache, Unlimited};
use konyok_graph::{CausalLm, LayerSchedule};
use proptest::prelude::*;

fn paged_run(
    lm: &FakeLm,
    sched: &'static dyn LayerSchedule,
    page_tokens: usize,
    p: &[u32],
    chunk: usize,
    n: usize,
) -> (Vec<u32>, Vec<Vec<f32>>, PagedKvStore) {
    let layout = lm.cache_layout(sched).unwrap();
    let store = PagedKvStore::new(
        &layout,
        PagedConfig::for_sequences(page_tokens, 1, 128, 0).unwrap(),
        &dev(),
        &Unlimited,
        "t",
    )
    .unwrap();
    let mut c = PagedSequenceCache::new(&store, &layout, 128).unwrap();
    let (t, l) = direct(lm, sched, &mut c, p, chunk, n);
    (t, l, store)
}

fn contiguous_run(
    lm: &FakeLm,
    sched: &'static dyn LayerSchedule,
    p: &[u32],
    n: usize,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let layout = lm.cache_layout(sched).unwrap();
    let mut c = ContiguousSequenceCache::new(&layout, 128);
    direct(lm, sched, &mut c, p, p.len(), n)
}

#[test]
fn paged_and_contiguous_are_identical_on_both_schedules() {
    let lm = FakeLm::hybrid();
    for sched in [sequential(), looped()] {
        for (len, page, chunk) in [(1, 4, 1), (7, 4, 3), (16, 4, 16), (23, 5, 4), (30, 16, 7)] {
            let p = prompt(len as u32, len);
            let want = contiguous_run(&lm, sched, &p, 6);
            let (t, l, store) = paged_run(&lm, sched, page, &p, chunk, 6);
            assert_eq!(t, want.0, "{} len {len} page {page}", sched.id());
            assert_eq!(l, want.1, "{} len {len} page {page}", sched.id());
            store.check_invariants().unwrap();
            assert_eq!(store.min_free_pages(), store.n_pages());
        }
    }
    assert!(lm.paged_reads.load(std::sync::atomic::Ordering::Relaxed) > 0);
    let layout = lm.cache_layout(looped()).unwrap();
    assert_eq!(layout.slot_layer, vec![0, 1, 2, 1, 2, 3]);
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, .. ProptestConfig::default() })]

    #[test]
    fn prop_paged_equals_contiguous(
        len in 1usize..40,
        page in 1usize..9,
        chunk in 1usize..12,
        n in 1usize..5,
        seed in 0u32..1000,
        loop_it in any::<bool>(),
    ) {
        let lm = FakeLm::hybrid();
        let sched = if loop_it { looped() } else { sequential() };
        let p = prompt(seed, len);
        let want = contiguous_run(&lm, sched, &p, n);
        let (t, l, store) = paged_run(&lm, sched, page, &p, chunk, n);
        prop_assert_eq!(t, want.0);
        prop_assert_eq!(l, want.1);
        prop_assert!(store.check_invariants().is_ok());
        prop_assert_eq!(store.min_free_pages(), store.n_pages());
    }
}
