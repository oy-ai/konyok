// SPDX-License-Identifier: Apache-2.0

//! Sequence caches, prompt-cache policies (owner: task cache).
//!
//! * the paged KV store honours the `KvLayer` / `PagedView` contract of `konyok_graph::cache` under
//!   random append / share / truncate / drop sequences: `pages()` validates and gathers to exactly
//!   `view()`, which equals a host shadow rounded to F16 (and the contiguous cache); shared pages are
//!   never written; the pool bookkeeping stays consistent and every page comes back;
//! * every registered [`CachePolicy`](konyok_cache::CachePolicy): finite, deterministic scores, and a
//!   prompt cache using it keeps `max_entries` and releases every page on clear;
//! * every registered layer schedule's layout over a hybrid model gets a paged store and sequence.
#![allow(clippy::unwrap_used)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{
    CachePolicyRegistry, EntryStats, PagedConfig, PagedKvLayer, PagedKvStore, PagedSequenceCache,
    PromptCache, PromptCacheConfig, Unlimited,
};
use konyok_core::{Bytes, DType};
use konyok_graph::{CacheLayout, KvLayer, LayerCacheKind, ScheduleRegistry, SequenceCache};
use proptest::prelude::*;
use std::sync::Arc;

const H: usize = 2;
const HD: usize = 3;

fn flex() -> Device {
    konyok_backend::open(&"flex".parse().unwrap()).unwrap()
}

fn kv_kind() -> LayerCacheKind {
    LayerCacheKind::Kv {
        n_head_kv: H,
        head_dim: HD,
        dtype: DType::F16,
        rotation: None,
    }
}

fn kv_layout() -> CacheLayout {
    CacheLayout::sequential(vec![kv_kind()])
}

type Row = [[f32; HD]; H];

/// `[H, n, HD]` values from a seed; the host shadow keeps them per token, rounded to F16.
fn chunk(seed: u32, n: usize, dev: &Device) -> (Tensor<3>, Vec<Row>) {
    let val = |t: usize, h: usize, x: usize| {
        ((seed as f32) * 0.731 + (t as f32) * 1.37 + (h * HD + x) as f32 * 0.113).sin() * 7.0
    };
    let mut flat = vec![0.0f32; H * n * HD];
    let mut rows = vec![[[0.0f32; HD]; H]; n];
    for (t, row) in rows.iter_mut().enumerate() {
        for (h, r) in row.iter_mut().enumerate() {
            for (x, slot) in r.iter_mut().enumerate() {
                let v = val(t, h, x);
                flat[(h * n + t) * HD + x] = v;
                *slot = half::f16::from_f32(v).to_f32();
            }
        }
    }
    (
        Tensor::from_data(TensorData::new(flat, [H, n, HD]), dev),
        rows,
    )
}

fn host(t: Tensor<3>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

fn flat(rows: &[Row]) -> Vec<f32> {
    let n = rows.len();
    let mut out = vec![0.0; H * n * HD];
    for (t, r) in rows.iter().enumerate() {
        for (h, hr) in r.iter().enumerate() {
            for (x, v) in hr.iter().enumerate() {
                out[(h * n + t) * HD + x] = *v;
            }
        }
    }
    out
}

/// Check one layer against its shadow through both access paths.
fn check_layer(l: &PagedKvLayer, shadow: &[Row]) -> Result<(), TestCaseError> {
    prop_assert_eq!(l.len(), shadow.len());
    if shadow.is_empty() {
        prop_assert!(l.view().is_err());
        return Ok(());
    }
    let (k, v) = l.view().unwrap();
    prop_assert_eq!(k.dims(), [H, shadow.len(), HD]);
    let want = flat(shadow);
    prop_assert_eq!(host(k), want.clone());
    prop_assert_eq!(host(v), want);
    let pv = l.pages().unwrap();
    prop_assert!(pv.validate(H, HD).is_ok());
    let [_, _, pt, _] = pv.k_pool.dims();
    let pool = pv.k_pool.into_data().try_to_vec::<f32>().unwrap();
    for (t, r) in shadow.iter().enumerate() {
        let page = pv.block_table[t / pt] as usize;
        for (h, hr) in r.iter().enumerate() {
            for (x, v) in hr.iter().enumerate() {
                prop_assert_eq!(pool[((page * H + h) * pt + t % pt) * HD + x], *v);
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
enum Op {
    Append { layer: usize, n: usize },
    Share { layer: usize, len_pct: u8 },
    Truncate { layer: usize, len_pct: u8 },
    Drop { layer: usize },
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (0usize..4, 1usize..9).prop_map(|(layer, n)| Op::Append { layer, n }),
        2 => (0usize..4, any::<u8>()).prop_map(|(layer, len_pct)| Op::Share { layer, len_pct }),
        1 => (0usize..4, any::<u8>()).prop_map(|(layer, len_pct)| Op::Truncate { layer, len_pct }),
        1 => (0usize..4).prop_map(|layer| Op::Drop { layer }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 48, .. ProptestConfig::default() })]

    #[test]
    fn paged_kv_honours_the_kv_layer_contract(
        page in 1usize..6,
        n_pages in 4usize..24,
        ops in proptest::collection::vec(op(), 1..30),
    ) {
        let dev = flex();
        let store = PagedKvStore::new(
            &kv_layout(),
            PagedConfig { page_tokens: page, n_pages },
            &dev,
            &Unlimited,
            "conformance",
        )
        .unwrap();
        let mut layers: Vec<(PagedKvLayer, Vec<Row>)> = Vec::new();
        let mut seed = 0u32;
        for o in ops {
            match o {
                Op::Append { layer, n } => {
                    if layer >= layers.len() {
                        layers.push((store.layer(0).unwrap(), Vec::new()));
                    }
                    let i = layer.min(layers.len() - 1);
                    seed += 1;
                    let (t, rows) = chunk(seed, n, &dev);
                    let need = layers[i].0.pages_needed(n);
                    let free = store.min_free_pages();
                    match layers[i].0.append(t.clone(), t) {
                        Ok(()) => {
                            prop_assert!(need <= free);
                            layers[i].1.extend(rows);
                        }
                        Err(e) => {
                            prop_assert!(need > free, "{}", e);
                            prop_assert_eq!(e.kind(), konyok_core::ErrorKind::OutOfMemory);
                        }
                    }
                }
                Op::Share { layer, len_pct } if !layers.is_empty() => {
                    let i = layer % layers.len();
                    let len = layers[i].1.len() * usize::from(len_pct) / 255;
                    let shared = layers[i].0.share(len).unwrap();
                    let rows = layers[i].1[..len].to_vec();
                    layers.push((shared, rows));
                }
                Op::Truncate { layer, len_pct } if !layers.is_empty() => {
                    let i = layer % layers.len();
                    let len = layers[i].1.len() * usize::from(len_pct) / 255;
                    layers[i].0.truncate(len);
                    layers[i].1.truncate(len);
                }
                Op::Drop { layer } if !layers.is_empty() => {
                    let i = layer % layers.len();
                    layers.remove(i);
                }
                _ => {}
            }
            prop_assert!(store.check_invariants().is_ok());
            for (l, shadow) in &layers {
                check_layer(l, shadow)?;
            }
        }
        drop(layers);
        prop_assert_eq!(store.min_free_pages(), n_pages);
        prop_assert!(store.check_invariants().is_ok());
    }
}

#[test]
fn paged_and_contiguous_layers_store_the_same_values() {
    let dev = flex();
    let layout = kv_layout();
    let store = PagedKvStore::new(
        &layout,
        PagedConfig {
            page_tokens: 3,
            n_pages: 8,
        },
        &dev,
        &Unlimited,
        "c",
    )
    .unwrap();
    let mut p = PagedSequenceCache::new(&store, &layout, 24).unwrap();
    let mut c = ContiguousSequenceCache::new(&layout, 24);
    for (seed, n) in [(1, 4), (2, 1), (3, 7)] {
        let (t, _) = chunk(seed, n, &dev);
        p.kv(0).unwrap().append(t.clone(), t.clone()).unwrap();
        c.kv(0).unwrap().append(t.clone(), t).unwrap();
    }
    let (pk, pv) = p.kv(0).unwrap().view().unwrap();
    let (ck, cv) = c.kv(0).unwrap().view().unwrap();
    assert_eq!(host(pk), host(ck));
    assert_eq!(host(pv), host(cv));
}

fn sample_stats() -> Vec<EntryStats> {
    let mut v = Vec::new();
    for (i, (bytes, tokens, hits)) in [(0u64, 1usize, 0u64), (1 << 20, 4096, 3), (1 << 33, 1, 1000)]
        .into_iter()
        .enumerate()
    {
        for last_used in [0u64, 1, 1 << 40] {
            v.push(EntryStats {
                bytes: Bytes(bytes + i as u64),
                tokens,
                hits,
                last_used,
            });
        }
    }
    v
}

/// A KV-only sequence of `n` tokens on `store`.
fn sequence(store: &PagedKvStore, n: usize, seed: u32, dev: &Device) -> PagedSequenceCache {
    let mut s = PagedSequenceCache::new(store, &kv_layout(), 64).unwrap();
    let (t, _) = chunk(seed, n, dev);
    s.kv(0).unwrap().append(t.clone(), t).unwrap();
    s.advance(n).unwrap();
    s
}

#[test]
fn every_cache_policy_scores_sanely_and_bounds_the_cache() {
    let dev = flex();
    for policy in CachePolicyRegistry::all() {
        for s in sample_stats() {
            let a = policy.score(&s);
            assert!(a.is_finite(), "{}: score {a} for {s:?}", policy.id());
            assert_eq!(a.to_bits(), policy.score(&s).to_bits(), "{}", policy.id());
        }
        let store = PagedKvStore::new(
            &kv_layout(),
            PagedConfig {
                page_tokens: 4,
                n_pages: 64,
            },
            &dev,
            &Unlimited,
            "c",
        )
        .unwrap();
        let mut pc = PromptCache::new(
            PromptCacheConfig {
                max_entries: 3,
                policy: policy.id().into(),
                ..PromptCacheConfig::default()
            },
            &store,
            Arc::new(Unlimited),
            "c/prompt_cache",
        )
        .unwrap();
        for i in 0..6u32 {
            let n = 4 + 3 * i as usize;
            let seq = sequence(&store, n, 100 + i, &dev);
            let tokens: Vec<u32> = (0..n as u32).map(|t| t * 31 + i).collect();
            pc.insert(&tokens, &seq, Vec::new()).unwrap();
            assert!(pc.len() <= 3, "{}", policy.id());
            if let Some(hit) = pc.lookup(&tokens, &store, &kv_layout(), 64).unwrap() {
                assert_eq!(hit.reused, n - 1, "{}", policy.id());
            }
        }
        assert_eq!(pc.stats().evictions, 3, "{}", policy.id());
        pc.clear();
        assert!(pc.is_empty());
        assert_eq!(store.min_free_pages(), 64, "{}", policy.id());
        store.check_invariants().unwrap();
    }
}

#[test]
fn every_schedule_layout_gets_a_paged_store_and_sequence() {
    let dev = flex();
    let physical = vec![
        kv_kind(),
        LayerCacheKind::Recurrent {
            conv_elems: 4,
            state_elems: 9,
        },
        LayerCacheKind::None,
        kv_kind(),
    ];
    for s in ScheduleRegistry::all() {
        let layout = CacheLayout::for_schedule(&physical, s).unwrap();
        let store = PagedKvStore::new(
            &layout,
            PagedConfig::for_sequences(16, 2, 64, 4).unwrap(),
            &dev,
            &Unlimited,
            "c",
        )
        .unwrap();
        let mut seq = PagedSequenceCache::new(&store, &layout, 64).unwrap();
        for (slot, kind) in layout.layers.iter().enumerate() {
            match kind {
                LayerCacheKind::Kv { .. } => assert!(seq.kv(slot).is_ok(), "{}", s.id()),
                LayerCacheKind::Recurrent { .. } => {
                    assert!(seq.state(slot).is_ok(), "{}", s.id())
                }
                LayerCacheKind::Rows { .. } => assert!(seq.rows(slot).is_ok(), "{}", s.id()),
                LayerCacheKind::None => {
                    assert!(seq.kv(slot).is_err() && seq.state(slot).is_err())
                }
            }
        }
        let other = CacheLayout::sequential(vec![LayerCacheKind::None]);
        assert!(PagedSequenceCache::new(&store, &other, 64).is_err());
    }
}
