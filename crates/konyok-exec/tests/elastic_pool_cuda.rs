// SPDX-License-Identifier: Apache-2.0

//! On a CUDA device the KV pools reserve addresses, take device memory page by page and
//! return it when idle, with the values and logits of a pool that has all its memory, bit for bit.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use burn::tensor::{Device, Tensor, TensorData};
use common::*;
use konyok_cache::{PagedConfig, PagedKvLayer, PagedKvStore, PagedSequenceCache, Unlimited};
use konyok_core::DType;
use konyok_graph::cache::{CacheLayout, KvLayer, LayerCacheKind};
use konyok_graph::{CausalLm, ScheduleRegistry};
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;
use std::sync::Mutex;

/// The tests read one device's memory: one at a time.
static DEVICE: Mutex<()> = Mutex::new(());

const MIB: f64 = 1048576.0;

/// (bytes the client's pools reserve, bytes the driver reports used on the device), without the
/// free pages the pools keep for later.
fn held(device: &Device) -> (u64, u64) {
    device.sync().unwrap();
    device.memory_cleanup();
    device.sync().unwrap();
    let reserved = device.memory_pool_usage().unwrap().bytes_reserved;
    let memory = konyok_backend::BackendRegistry::require("cuda")
        .and_then(|backend| backend.memory(0))
        .unwrap();
    (reserved, memory.total.0 - memory.free.0)
}

fn store(layout: &CacheLayout, page_tokens: usize, pages: usize, device: &Device) -> PagedKvStore {
    let pools = PagedConfig {
        page_tokens,
        n_pages: pages,
    };
    PagedKvStore::new(layout, pools, device, &Unlimited, "elastic").unwrap()
}

/// `tokens` rows of a layer of `heads` x `dim`, and the values.
fn rows(
    heads: usize,
    tokens: usize,
    dim: usize,
    seed: u64,
    device: &Device,
) -> (Tensor<3>, Vec<f32>) {
    let values = seeded(heads * tokens * dim, seed, 1.0);
    let data = TensorData::new(values.clone(), [heads, tokens, dim]);
    (Tensor::from_data(data, device), values)
}

fn keys(layer: &PagedKvLayer) -> Vec<f32> {
    konyok_ops::tensor::to_host(layer.view().unwrap().0).unwrap()
}

#[test]
fn memory_follows_the_pages_in_use() {
    let _one = DEVICE.lock().unwrap();
    let (device, _) = dev();
    let (heads, dim, page_tokens, pages) = (8, 64, 256, 64);
    let kind = LayerCacheKind::Kv {
        n_head_kv: heads,
        head_dim: dim,
        dtype: DType::F32,
        rotation: None,
    };
    let layout = CacheLayout::sequential(vec![kind.clone(), kind]);
    if !hg::is_cuda(&device) {
        let store = store(&layout, page_tokens, 2, &device);
        assert_eq!(store.usage().backed_bytes, store.bytes());
        return;
    }
    let (reserved_before, used_before) = held(&device);
    let store = store(&layout, page_tokens, pages, &device);
    let report = |phase: &str| {
        let (reserved, used) = held(&device);
        let reserved = reserved.saturating_sub(reserved_before);
        let used = used.saturating_sub(used_before);
        println!(
            "ELASTIC {phase}: ceiling {:.1} MiB, pools reserve {:.1} MiB, driver used {:.1} MiB",
            store.bytes().0 as f64 / MIB,
            reserved as f64 / MIB,
            used as f64 / MIB
        );
        (reserved, used)
    };
    let ceiling = store.bytes().0;
    let (reserved, used) = report("empty");
    assert!(reserved < ceiling / 16 && used < ceiling / 8);

    let (values, want) = rows(heads, 300, dim, 1, &device);
    let mut short = store.layer(0).unwrap();
    short.append(values.clone(), values).unwrap();
    assert_eq!(keys(&short), want);
    report("300 tokens");

    let tokens = page_tokens * 40;
    let (values, long_want) = rows(heads, tokens, dim, 2, &device);
    let mut long = store.layer(1).unwrap();
    long.append(values.clone(), values).unwrap();
    assert_eq!(keys(&long), long_want);
    assert_eq!(keys(&short), want);
    let (reserved_full, used_full) = report("10240 tokens");
    assert!(reserved_full >= store.usage().backed_bytes.0 && reserved_full < ceiling);

    drop(long);
    store.trim().unwrap();
    let (reserved_idle, used_idle) = report("trimmed");
    assert!(reserved_idle < reserved_full / 4);
    assert!(used_idle + ceiling / 4 < used_full);
    assert_eq!(keys(&short), want);

    let (values, again) = rows(heads, 900, dim, 3, &device);
    let mut next = store.layer(1).unwrap();
    next.append(values.clone(), values).unwrap();
    assert_eq!(keys(&next), again);
    assert_eq!(keys(&short), want);
    drop((short, next, store));
    let (reserved_after, _) = held(&device);
    assert!(reserved_after < reserved_before + ceiling / 16);
}

/// Layers of `store` that hold its first pages, `tokens` in every KV slot.
fn occupy(store: &PagedKvStore, tokens: usize, device: &Device) -> Vec<PagedKvLayer> {
    let mut layers = Vec::new();
    for (slot, kind) in store.kinds().iter().enumerate() {
        if let LayerCacheKind::Kv {
            n_head_kv: heads,
            head_dim: dim,
            ..
        } = kind
        {
            let mut layer = store.layer(slot).unwrap();
            let (values, _) = rows(*heads, tokens, *dim, slot as u64, device);
            layer.append(values.clone(), values).unwrap();
            layers.push(layer);
        }
    }
    layers
}

/// The logits of a prompt and 90 decode steps. With `churn` the sequence starts just below the
/// end of the first 2 MiB of the pools, and other pages get and return memory between the steps.
fn decode(lm: &dyn CausalLm, pages: usize, churn: bool, device: &Device) -> Vec<Vec<u32>> {
    let layout = lm
        .cache_layout(ScheduleRegistry::require("sequential").unwrap())
        .unwrap();
    let page_tokens = 32;
    let store = store(&layout, page_tokens, pages, device);
    let page = layout
        .layers
        .iter()
        .find_map(|kind| match kind {
            LayerCacheKind::Kv {
                n_head_kv: heads,
                head_dim: dim,
                ..
            } => Some(heads * dim * page_tokens * 4),
            _ => None,
        })
        .unwrap();
    let below = (2 << 20) / page - 2;
    let _held = churn.then(|| occupy(&store, below * page_tokens, device));
    let mut cache = PagedSequenceCache::new(&store, &layout, 256).unwrap();
    let mut out = forward(lm, &[(&prompt(9, 277), false)], &mut [&mut cache]);
    for step in 0..90u32 {
        if churn && step % 20 == 10 {
            drop(occupy(&store, 3 * below * page_tokens, device));
            store.trim().unwrap();
        }
        out.extend(forward(
            lm,
            &[(&[step * 7 % 277], false)],
            &mut [&mut cache],
        ));
    }
    out.iter()
        .map(|row| row.iter().map(|x| x.to_bits()).collect())
        .collect()
}

#[test]
fn replayed_steps_survive_growth_and_trim() {
    let _one = DEVICE.lock().unwrap();
    let (device, _) = dev();
    let over = [
        ("qwen35.ssm.state_size", 32),
        ("qwen35.ssm.inner_size", 128),
    ];
    let model = load_graph(
        "qwen35",
        &tiny_with("qwen35", true, "-elastic", &over),
        &tiny_opts(NumericsProfile::F32),
    );
    let lm = model.as_causal_lm().unwrap();
    konyok_exec::replay::set_on(Some(true));
    hg::set_mode(Some(true));
    let want = decode(lm, 8, false, &device);
    if !hg::is_cuda(&device) {
        return;
    }
    let replays = hg::replays();
    let got = decode(lm, 8192, true, &device);
    let replayed = hg::replays() - replays;
    println!("ELASTIC replayed steps: {replayed}");
    assert!(replayed > 60);
    assert!(got == want, "logits differ from a pool with all its memory");
}
