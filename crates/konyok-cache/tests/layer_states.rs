// SPDX-License-Identifier: Apache-2.0

//! A layer with several states: K/V and rows in one layer, rows and two recurrent states in
//! another, one cache slot each. Rollback, speculative rewind, shared prefixes and prompt-cache hits
//! leave every slot bit for bit as in a sequence that never took the discarded tokens, on both
//! caches; on flex, and on cube-cpu when it is compiled in.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use burn::tensor::{Device, Tensor, TensorData};
use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_cache::{
    PagedConfig, PagedKvStore, PagedSequenceCache, PromptCache, PromptCacheConfig, Unlimited,
};
use konyok_core::{Bytes, DType, ErrorKind};
use konyok_graph::cache::{CacheLayout, LayerCacheKind, RowsData, RowsPlace, SequenceCache};
use konyok_graph::model::{VerifyOutput, rewind_verify};
use std::sync::Arc;

const CONTEXT: usize = 64;
const PAGE: usize = 4;
const HEADS: usize = common::H_KV;
const HEAD_DIM: usize = common::HD;
const KEYS: usize = 3;
const CONV: [usize; 2] = [4, 2];
const CELLS: [usize; 2] = [0, 6];

fn devices() -> Vec<Device> {
    let mut names = vec!["flex"];
    if konyok_backend::BackendRegistry::get("cpu").is_some() {
        names.push("cpu");
    }
    names
        .into_iter()
        .map(|name| konyok_backend::open(&name.parse().unwrap()).unwrap())
        .collect()
}

fn rows(width: usize, elem: DType, place: RowsPlace) -> LayerCacheKind {
    LayerCacheKind::Rows { width, elem, place }
}

/// Layer 0: K/V and device rows; layer 1: host rows and two recurrent states, one without cells.
fn layout() -> CacheLayout {
    let recurrent = |index: usize| LayerCacheKind::Recurrent {
        conv_elems: CONV[index],
        state_elems: CELLS[index],
    };
    CacheLayout {
        layers: vec![
            common::kv(),
            rows(1, DType::U32, RowsPlace::Host),
            rows(KEYS, DType::F16, RowsPlace::Device),
            recurrent(0),
            recurrent(1),
        ],
        slot_layer: vec![0, 1, 0, 1, 1],
    }
}

/// `count` values that depend on the token, the position and `salt`.
fn values(token: u32, position: usize, salt: usize, count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let mixed = token as usize * 31 + position * 7 + salt * 13 + index * 3;
            (mixed % 97) as f32 * 0.037 - 1.5
        })
        .collect()
}

fn tensor<const D: usize>(data: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(data, shape), device)
}

fn bits<const D: usize>(tensor: Tensor<D>) -> Vec<u32> {
    let data = tensor.into_data().try_to_vec::<f32>().unwrap();
    data.into_iter().map(f32::to_bits).collect()
}

type States = Vec<(usize, Tensor<2>, Tensor<3>)>;

/// The positional slots of a call: one row per token in K/V and in both rows slots.
fn write_rows(cache: &mut dyn SequenceCache, tokens: &[u32], device: &Device) {
    let base = cache.n_past();
    let each = |salt: usize, count: usize| -> Vec<f32> {
        let positions = tokens.iter().enumerate();
        positions
            .flat_map(|(index, &token)| values(token, base + index, salt, count))
            .collect()
    };
    let shape = [tokens.len(), HEADS, HEAD_DIM];
    let heads = |salt| tensor(each(salt, HEADS * HEAD_DIM), shape, device).swap_dims(0, 1);
    cache.kv(0).unwrap().append(heads(1), heads(2)).unwrap();
    let history = RowsData::from_ids(tokens, DType::U32).unwrap();
    cache.rows(1).unwrap().append(history).unwrap();
    let keys = tensor(each(3, KEYS), [tokens.len(), KEYS], device);
    let keys = RowsData::Device(Box::new(keys));
    cache.rows(2).unwrap().append(keys).unwrap();
}

/// The recurrent slots after `token`: half the old state plus the token's values, new tensors.
fn write_states(cache: &mut dyn SequenceCache, token: u32, at: usize, device: &Device) -> States {
    let mut stored = States::new();
    for index in 0..2 {
        let slot = 3 + index;
        let window = tensor(
            values(token, at, slot, CONV[index]),
            [1, CONV[index]],
            device,
        );
        let cells = tensor(
            values(token, at, slot + 5, CELLS[index]),
            [1, 1, CELLS[index]],
            device,
        );
        let state = cache.state(slot).unwrap();
        let (window, cells) = match state.get().unwrap() {
            Some((held, _)) if CELLS[index] == 0 => (window + held * 0.5, cells),
            Some((held, old)) => (window + held * 0.5, cells + old * 0.5),
            None => (window, cells),
        };
        state.set(window.clone(), cells.clone()).unwrap();
        stored.push((slot, window, cells));
    }
    stored
}

/// One call of the stand-in model: the state after every position.
fn feed(cache: &mut dyn SequenceCache, tokens: &[u32], device: &Device) -> VerifyOutput {
    let base = cache.n_past();
    write_rows(cache, tokens, device);
    let states = tokens
        .iter()
        .enumerate()
        .map(|(index, &token)| write_states(cache, token, base + index, device))
        .collect();
    cache.advance(tokens.len()).unwrap();
    VerifyOutput {
        logits: Tensor::zeros([tokens.len(), 1], device),
        states,
    }
}

/// Every bit a sequence holds, slot by slot.
fn held(cache: &mut dyn SequenceCache) -> Vec<Vec<u32>> {
    let (keys, values) = cache.kv(0).unwrap().view().unwrap();
    let mut all = vec![vec![cache.n_past() as u32], bits(keys), bits(values)];
    for slot in [1, 2] {
        let rows = cache.rows(slot).unwrap();
        all.push(match rows.view(0..rows.len()).unwrap() {
            RowsData::HostU32(ids) => ids,
            RowsData::HostF32(host) => host.into_iter().map(f32::to_bits).collect(),
            RowsData::Device(device) => bits(*device),
        });
    }
    for slot in [3, 4] {
        let (window, cells) = cache.state(slot).unwrap().get().unwrap().unwrap();
        assert_eq!(cells.dims()[2], CELLS[slot - 3]);
        all.push(bits(window));
        if CELLS[slot - 3] > 0 {
            all.push(bits(cells));
        }
    }
    all
}

fn store(layout: &CacheLayout, device: &Device) -> PagedKvStore {
    let plan = PagedConfig::for_sequences(PAGE, 4, CONTEXT, 0).unwrap();
    PagedKvStore::new(layout, plan, device, &Unlimited, "test").unwrap()
}

/// The state of a fresh contiguous sequence after `tokens`.
fn cold(tokens: &[u32], device: &Device) -> Vec<Vec<u32>> {
    let mut cache = ContiguousSequenceCache::new(&layout(), CONTEXT);
    feed(&mut cache, tokens, device);
    held(&mut cache)
}

const PROMPT: [u32; 6] = [5, 11, 2, 40, 8, 19];
const DRAFT: [u32; 5] = [23, 7, 31, 4, 12];
const REST: [u32; 4] = [17, 3, 29, 6];

fn joined(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

#[test]
fn a_rewind_leaves_no_trace() {
    for device in devices() {
        let store = store(&layout(), &device);
        for keep in 1..=DRAFT.len() {
            let mut single = ContiguousSequenceCache::new(&layout(), CONTEXT);
            let mut pages = PagedSequenceCache::new(&store, &layout(), CONTEXT).unwrap();
            for cache in [&mut single as &mut dyn SequenceCache, &mut pages] {
                assert_eq!(cache.recurrent_slots(), Some(vec![3, 4]));
                feed(cache, &PROMPT, &device);
                let output = feed(cache, &DRAFT, &device);
                rewind_verify(cache, PROMPT.len(), &output, keep).unwrap();
                let kept = joined(&[&PROMPT, &DRAFT[..keep]]);
                assert_eq!(held(cache), cold(&kept, &device), "keep {keep}");
                feed(cache, &REST, &device);
                let all = joined(&[&kept, &REST]);
                assert_eq!(held(cache), cold(&all, &device), "keep {keep}, then more");
            }
        }
        assert_eq!(store.min_free_pages(), store.n_pages(), "a page leaked");
    }
}

#[test]
fn a_rewind_without_one_recurrent_slot_is_refused() {
    for device in devices() {
        for missing in [3, 4] {
            for keep in [2, DRAFT.len()] {
                let mut cache = ContiguousSequenceCache::new(&layout(), CONTEXT);
                feed(&mut cache, &PROMPT, &device);
                let mut output = feed(&mut cache, &DRAFT, &device);
                let before = held(&mut cache);
                output.states[keep - 1].retain(|state| state.0 != missing);
                let error = rewind_verify(&mut cache, PROMPT.len(), &output, keep).unwrap_err();
                assert!(error.to_string().contains(&format!("slot {missing}")));
                assert_eq!(held(&mut cache), before);
            }
        }
    }
}

/// A step that failed after some kernels stored their part: every slot goes back.
#[test]
fn a_failed_step_rolls_every_slot_back() {
    for device in devices() {
        let store = store(&layout(), &device);
        let mut cache = PagedSequenceCache::new(&store, &layout(), CONTEXT).unwrap();
        feed(&mut cache, &PROMPT, &device);
        let free = store.free_pages();
        for stage in 0..3 {
            let before = cache.snapshot();
            match stage {
                0 => write_rows(&mut cache, &DRAFT, &device),
                1 => {
                    let history = RowsData::from_ids(&DRAFT, DType::U32).unwrap();
                    cache.rows(1).unwrap().append(history).unwrap();
                    write_states(&mut cache, 9, PROMPT.len(), &device);
                }
                _ => {
                    feed(&mut cache, &DRAFT, &device);
                }
            }
            cache.rollback(&before);
            assert_eq!(held(&mut cache), cold(&PROMPT, &device), "stage {stage}");
            assert_eq!(store.free_pages(), free, "stage {stage}");
        }
        feed(&mut cache, &REST, &device);
        let all = joined(&[&PROMPT, &REST]);
        assert_eq!(held(&mut cache), cold(&all, &device));
    }
}

/// Two sequences share a prefix that ends inside a page, then diverge: the page is copied for the
/// first writer of each slot, the other keeps its rows.
#[test]
fn sequences_diverge_from_a_shared_page() {
    for device in devices() {
        let store = store(&layout(), &device);
        let mut first = PagedSequenceCache::new(&store, &layout(), CONTEXT).unwrap();
        feed(&mut first, &PROMPT, &device);
        assert_ne!(PROMPT.len() % PAGE, 0);
        let state = first.checkpoint(&Unlimited, "test").unwrap();
        let shared = first.share_kv(PROMPT.len()).unwrap();
        let held_by: Vec<bool> = shared.iter().map(Option::is_some).collect();
        assert_eq!(held_by, [true, true, true, false, false]);
        let free = store.min_free_pages();
        let mut second = PagedSequenceCache::restore(
            &store,
            &layout(),
            CONTEXT,
            &shared,
            Some(&state),
            PROMPT.len(),
        )
        .unwrap();
        assert_eq!(store.min_free_pages(), free, "sharing copies nothing");
        assert_eq!(second.pages_needed(1), [(0, 1), (1, 1), (2, 1)]);
        feed(&mut second, &REST, &device);
        feed(&mut first, &DRAFT, &device);
        let left = cold(&joined(&[&PROMPT, &DRAFT]), &device);
        let right = cold(&joined(&[&PROMPT, &REST]), &device);
        assert_eq!(held(&mut first), left);
        assert_eq!(held(&mut second), right);
        drop((first, second, shared));
        assert_eq!(store.min_free_pages(), store.n_pages(), "a page leaked");
    }
}

/// Hits whose common prefix ends below, at and above a checkpoint: every slot is restored at the
/// last checkpoint inside the prefix, and none below the first.
#[test]
fn a_prompt_hit_restores_every_slot() {
    for device in devices() {
        let store = store(&layout(), &device);
        let plan = PromptCacheConfig::default();
        let mut prompts = PromptCache::new(plan, &store, Arc::new(Unlimited), "test").unwrap();
        let mut cache = PagedSequenceCache::new(&store, &layout(), CONTEXT).unwrap();
        feed(&mut cache, &PROMPT, &device);
        let checkpoint = prompts.take_checkpoint(&cache).unwrap().unwrap();
        feed(&mut cache, &DRAFT, &device);
        let last = prompts.take_checkpoint(&cache).unwrap().unwrap();
        let whole = joined(&[&PROMPT, &DRAFT]);
        prompts
            .insert(&whole, &cache, vec![checkpoint, last])
            .unwrap();
        let mut ask = |common: usize| {
            let asked = joined(&[&whole[..common], &[90, 91, 92]]);
            let hit = prompts.lookup(&asked, &store, &layout(), CONTEXT).unwrap();
            hit.map(|hit| (hit.reused, hit.cache, asked))
        };
        assert!(
            ask(PROMPT.len() - 1).is_none(),
            "below the first checkpoint"
        );
        for (common, reused) in [
            (PROMPT.len(), PROMPT.len()),
            (PROMPT.len() + 2, PROMPT.len()),
            (whole.len(), whole.len()),
        ] {
            let (got, mut hit, asked) = ask(common).unwrap();
            assert_eq!(got, reused, "common prefix {common}");
            assert_eq!(held(&mut hit), cold(&asked[..reused], &device));
            feed(&mut hit, &asked[reused..], &device);
            assert_eq!(held(&mut hit), cold(&asked, &device));
        }
        assert_eq!(held(&mut cache), cold(&whole, &device), "the donor moved");
    }
}

/// Without recurrent state a hit is exact: rows are cut to the common prefix, like K/V.
#[test]
fn rows_need_no_checkpoint() {
    for device in devices() {
        let layout = CacheLayout::sequential(vec![rows(1, DType::U32, RowsPlace::Host)]);
        let store = store(&layout, &device);
        let plan = PromptCacheConfig::default();
        let mut prompts = PromptCache::new(plan, &store, Arc::new(Unlimited), "test").unwrap();
        let mut cache = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
        let history = RowsData::from_ids(&PROMPT, DType::U32).unwrap();
        cache.rows(0).unwrap().append(history).unwrap();
        cache.advance(PROMPT.len()).unwrap();
        prompts.insert(&PROMPT, &cache, Vec::new()).unwrap();
        let asked = joined(&[&PROMPT[..5], &[90]]);
        let hit = prompts.lookup(&asked, &store, &layout, CONTEXT).unwrap();
        let mut hit = hit.unwrap().cache;
        let kept = hit.rows(0).unwrap().view(0..5).unwrap();
        assert_eq!(kept.into_ids().unwrap(), PROMPT[..5]);
        assert_eq!(hit.rows(0).unwrap().len(), 5);
    }
}

/// `pages()` addresses the rows `view()` copies, across pages, on both caches.
#[test]
fn pages_and_view_agree() {
    for device in devices() {
        let kinds = vec![
            rows(KEYS, DType::F32, RowsPlace::Device),
            rows(KEYS, DType::F16, RowsPlace::Device),
            rows(2, DType::F32, RowsPlace::Host),
        ];
        let layout = CacheLayout::sequential(kinds);
        let store = store(&layout, &device);
        let mut single = ContiguousSequenceCache::new(&layout, CONTEXT);
        let mut pages = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
        let count = 2 * PAGE + 1;
        for cache in [&mut single as &mut dyn SequenceCache, &mut pages] {
            for slot in [0, 1] {
                let data = values(3, slot, 0, count * KEYS);
                let layer = cache.rows(slot).unwrap();
                assert!(layer.is_empty() && layer.pages().is_none_or(|view| view.len == 0));
                let keys = RowsData::Device(Box::new(tensor(data.clone(), [count, KEYS], &device)));
                layer.append(keys).unwrap();
                let view = layer.pages().unwrap();
                let pool = view.pool.clone().cast(burn::tensor::DType::F32);
                let pool = pool.into_data().try_to_vec::<f32>().unwrap();
                let mut gathered = Vec::new();
                for row in 1..view.len {
                    let page = view.block_table[row / view.page_tokens] as usize;
                    let start = (page * view.page_tokens + row % view.page_tokens) * KEYS;
                    gathered.extend(pool[start..start + KEYS].iter().map(|x| x.to_bits()));
                }
                let copied = layer.view(1..count).unwrap().into_device().unwrap();
                assert_eq!(bits(copied), gathered);
                if slot == 0 {
                    let want: Vec<u32> = data[KEYS..].iter().map(|x| x.to_bits()).collect();
                    assert_eq!(gathered, want, "f32 rows are stored as they come");
                }
            }
            let layer = cache.rows(2).unwrap();
            let data = values(4, 0, 0, count * 2);
            layer.append(RowsData::HostF32(data.clone())).unwrap();
            assert!(layer.pages().is_none());
            match layer.view(3..count).unwrap() {
                RowsData::HostF32(got) => assert_eq!(got, data[6..]),
                other => panic!("{other:?}"),
            }
        }
    }
}

#[test]
fn wrong_rows_are_refused() {
    let device = devices().remove(0);
    let store = store(&layout(), &device);
    let mut single = ContiguousSequenceCache::new(&layout(), CONTEXT);
    let mut pages = PagedSequenceCache::new(&store, &layout(), CONTEXT).unwrap();
    for cache in [&mut single as &mut dyn SequenceCache, &mut pages] {
        for slot in [0, 3, 9] {
            let error = cache.rows(slot).err().unwrap().to_string();
            assert!(error.contains(&format!("slot {slot}")), "{error}");
        }
        assert!(cache.kv(1).is_err() && cache.state(2).is_err());
        let history = cache.rows(1).unwrap();
        assert!(history.append(RowsData::HostF32(vec![1.0])).is_err());
        assert!(history.view(0..1).is_err());
        let keys = cache.rows(2).unwrap();
        let narrow = tensor(vec![0.0; 2], [1, 2], &device);
        assert!(keys.append(RowsData::Device(Box::new(narrow))).is_err());
        assert_eq!(keys.len(), 0);
    }
    for kind in [
        rows(0, DType::U32, RowsPlace::Host),
        rows(1, DType::F16, RowsPlace::Host),
        rows(1, DType::U32, RowsPlace::Device),
    ] {
        assert_eq!(
            kind.check_rows().unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        let layout = CacheLayout::sequential(vec![kind]);
        let plan = PagedConfig::for_sequences(PAGE, 1, CONTEXT, 0).unwrap();
        assert!(PagedKvStore::new(&layout, plan, &device, &Unlimited, "test").is_err());
    }
    assert!(RowsData::from_ids(&[(1 << 24) + 1], DType::F32).is_err());
    let exact = RowsData::from_ids(&[1 << 24], DType::F32).unwrap();
    assert_eq!(exact.into_ids().unwrap(), [1 << 24]);
}

/// The new kind counts in the page bytes and in the pages a step needs; a step the pool cannot
/// hold is refused with nothing written.
#[test]
fn rows_count_in_the_memory_plan() {
    let device = devices().remove(0);
    let history = rows(1, DType::U32, RowsPlace::Host);
    let keys = rows(KEYS, DType::F32, RowsPlace::Device);
    let layout = CacheLayout::sequential(vec![history, keys]);
    let plan = PagedConfig::for_sequences(PAGE, 1, 2 * PAGE, 0).unwrap();
    let store = PagedKvStore::new(&layout, plan, &device, &Unlimited, "test").unwrap();
    assert_eq!(
        store.page_bytes(),
        Bytes(4 * PAGE as u64 * (1 + KEYS as u64))
    );
    let free = store.n_pages();
    let mut cache = PagedSequenceCache::new(&store, &layout, CONTEXT).unwrap();
    assert_eq!(cache.pages_needed(PAGE + 1), [(0, 2), (1, 2)]);
    let many: Vec<u32> = (0..(free * PAGE + 1) as u32).collect();
    let layer = cache.rows(0).unwrap();
    let error = layer
        .append(RowsData::from_ids(&many, DType::U32).unwrap())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::OutOfMemory);
    assert_eq!(layer.len(), 0);
    assert_eq!(store.min_free_pages(), free);
}

/// The serialized form of the kinds a layout had before rows is unchanged, and rows round-trip.
#[test]
fn layouts_serialize_as_before() {
    let old = CacheLayout::sequential(vec![
        common::kv(),
        LayerCacheKind::Recurrent {
            conv_elems: 3,
            state_elems: 5,
        },
        LayerCacheKind::None,
    ]);
    let text = serde_json::to_value(&old).unwrap();
    let kv = &text["layers"][0]["kv"];
    assert_eq!(
        (&kv["n_head_kv"], &kv["head_dim"]),
        (&HEADS.into(), &HEAD_DIM.into())
    );
    let recurrent = serde_json::json!({"recurrent": {"conv_elems": 3, "state_elems": 5}});
    assert_eq!(text["layers"][1], recurrent);
    assert_eq!(text["layers"][2], "none");
    assert_eq!(text["slot_layer"], serde_json::json!([0, 1, 2]));
    let all: CacheLayout = serde_json::from_value(serde_json::to_value(layout()).unwrap()).unwrap();
    assert_eq!(all, layout());
}
