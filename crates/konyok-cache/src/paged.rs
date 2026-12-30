// SPDX-License-Identifier: Apache-2.0

//! Block-paged KV store (task `cache`, ARCHITECTURE.md §8.2).
//!
//! * One pool per KV cache slot (virtual layer) of `n_pages × [n_head_kv, page_tokens, head_dim]`
//!   f32 values (the layout dtype's rounding is applied on write: F16 KV holds f16-representable
//!   values, exactly what ggml stores), allocated once at creation from **one reservation** through
//!   the [`MemoryReservation`] hook: the pool for `n_slots × n_ctx` (+ prompt-cache headroom) is
//!   admission control by construction — appending never allocates device memory.
//! * On a backend with elastic memory ([`konyok_backend::elastic`]) the pools are address ranges:
//!   a page gets device memory, in every KV slot at once, when the first slot takes it, and
//!   [`PagedKvStore::trim`] returns the memory of the pages nobody holds. The reservation stays
//!   the ceiling.
//! * A sequence's layer ([`PagedKvLayer`]) owns a block table (`Vec<u32>` of pool pages); pages are
//!   **reference-counted**: the prompt cache and every sequence restored from it share prefix pages.
//!   A page with more than one reference is never written: appending into a shared, partially
//!   filled last page first **copies it** (copy-on-write), full shared pages are simply followed by
//!   fresh ones.
//! * Running out of pages is an `Err` with kind `OutOfMemory` that changes nothing (the append is
//!   checked before any page is taken), never an allocation or a panic; the scheduler checks
//!   [`PagedKvLayer::pages_needed`] before each step and finishes a request with `length` when
//!   the pool (after prompt-cache eviction) cannot hold its next tokens.
//! * A slot of positional rows ([`PagedRows`]) is the same thing with one tensor per pool, or with
//!   host memory: the page bookkeeping of both is [`PageRun`], so sharing, copy-on-write, rollback
//!   and admission hold for every positional slot alike.
//! * [`KvLayer::pages`] hands attention kernels a [`PagedView`] (block table + pools) to read pages
//!   in place; [`KvLayer::view`] gathers a contiguous copy (reference path).
//!
//! Quantised KV storage (`q8_0`/`q4_0`) is not served in M1: creating a store for such a layout is
//! `Unsupported`.

use crate::memory::{Hold, MemoryReservation};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use konyok_backend::elastic::{ElasticMemory, Parts, elastic};
use konyok_core::{Bytes, DType, Error, Result};
use konyok_graph::cache::{
    CacheLayout, KvLayer, LayerCacheKind, PagedView, RowsData, RowsLayer, RowsPlace, RowsView,
};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Page pool configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedConfig {
    /// Tokens per page.
    pub page_tokens: usize,
    /// Pages in the pool of every KV slot (sized from the memory budget at load).
    pub n_pages: usize,
}

impl Default for PagedConfig {
    fn default() -> Self {
        PagedConfig {
            page_tokens: 256,
            n_pages: 0,
        }
    }
}

impl PagedConfig {
    /// Enough pages for `n_seqs` sequences of `n_ctx` tokens each, plus `extra_pages` (headroom the
    /// prompt cache may keep pinned).
    pub fn for_sequences(
        page_tokens: usize,
        n_seqs: usize,
        n_ctx: usize,
        extra_pages: usize,
    ) -> Result<PagedConfig> {
        if page_tokens == 0 {
            return Err(Error::InvalidInput("page_tokens must be > 0".into()));
        }
        let n_pages = n_ctx
            .div_ceil(page_tokens)
            .checked_mul(n_seqs)
            .and_then(|n| n.checked_add(extra_pages))
            .ok_or_else(|| Error::InvalidInput("KV page count overflows".into()))?;
        Ok(PagedConfig {
            page_tokens,
            n_pages,
        })
    }
}

/// Page index inside a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PageId(pub u32);

/// Round `t` to the values the storage dtype can hold (f32 → f16 is round-to-nearest-even, as
/// ggml's `ggml_cpy` into an F16 cache does). Shared with the contiguous cache so both store the
/// same values.
pub fn round_to_storage<const D: usize>(t: Tensor<D>, dtype: DType) -> Result<Tensor<D>> {
    check_kv_dtype(dtype)?;
    Ok(match dtype {
        DType::F16 => t.cast(FloatDType::F16).cast(FloatDType::F32),
        DType::BF16 => t.cast(FloatDType::BF16).cast(FloatDType::F32),
        _ => t,
    })
}

fn check_kv_dtype(dtype: DType) -> Result<()> {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => Ok(()),
        other => Err(Error::Unsupported(format!(
            "KV storage dtype {other:?} (M1 serves F16/BF16/F32 KV; quantised KV is M3)"
        ))),
    }
}

/// What the pages of one slot hold. A tensor is `None` only after a panic inside a tensor op while
/// the pool was taken out (then every later access is an `Internal` error instead of silently using
/// a wrong pool).
enum PoolData {
    /// `[n_pages, n_head_kv, page_tokens, head_dim]` each.
    Kv {
        k: Option<Box<Tensor<4>>>,
        v: Option<Box<Tensor<4>>>,
    },
    /// `[n_pages, page_tokens, width]`.
    Rows(Option<Box<Tensor<3>>>),
    /// `n_pages · page_tokens · width` values.
    HostF32(Vec<f32>),
    HostU32(Vec<u32>),
}

impl PoolData {
    fn device(&self) -> Option<Device> {
        match self {
            PoolData::Kv { k, v } => k.as_ref().or(v.as_ref()).map(|t| t.device()),
            PoolData::Rows(pool) => pool.as_ref().map(|t| t.device()),
            PoolData::HostF32(_) | PoolData::HostU32(_) => None,
        }
    }

    /// Copy page `from` over page `to` (of `pages`).
    fn copy_page(&mut self, slot: usize, pages: usize, from: usize, to: usize) -> Result<()> {
        let host = |values: usize| {
            let page = values / pages.max(1);
            (from * page..(from + 1) * page, to * page)
        };
        match self {
            PoolData::Kv { k, v } => {
                let (Some(held_keys), Some(held_values)) = (k.take(), v.take()) else {
                    return Err(SlotPool::lost(slot));
                };
                let (mut held_keys, mut held_values) = (*held_keys, *held_values);
                let [_, h, pt, d] = held_keys.dims();
                let key_page = held_keys.clone().slice([from..from + 1, 0..h, 0..pt, 0..d]);
                let value_page = held_values
                    .clone()
                    .slice([from..from + 1, 0..h, 0..pt, 0..d]);
                held_keys = held_keys.slice_assign([to..to + 1, 0..h, 0..pt, 0..d], key_page);
                held_values = held_values.slice_assign([to..to + 1, 0..h, 0..pt, 0..d], value_page);
                *k = Some(Box::new(held_keys));
                *v = Some(Box::new(held_values));
            }
            PoolData::Rows(pool) => {
                let taken = *pool.take().ok_or_else(|| SlotPool::lost(slot))?;
                let [_, page_tokens, width] = taken.dims();
                let page = taken
                    .clone()
                    .slice([from..from + 1, 0..page_tokens, 0..width]);
                *pool = Some(Box::new(
                    taken.slice_assign([to..to + 1, 0..page_tokens, 0..width], page),
                ));
            }
            PoolData::HostF32(values) => {
                let (source, target) = host(values.len());
                values.copy_within(source, target);
            }
            PoolData::HostU32(values) => {
                let (source, target) = host(values.len());
                values.copy_within(source, target);
            }
        }
        Ok(())
    }
}

struct SlotPool {
    data: PoolData,
    refs: Vec<u32>,
    /// Stack of free pages; `pop` yields the lowest page first on a fresh pool.
    free: Vec<u32>,
    /// The keys and values have memory only behind the pages of [`Backing`].
    elastic: bool,
}

/// Which pages have memory in the elastic pools.
struct Backing {
    memory: &'static dyn ElasticMemory,
    pages: Vec<bool>,
}

/// R03-free: a model's page pools are freed under the capture lock (see
/// `contiguous::ContiguousKv`'s `Drop`).
impl Drop for SlotPool {
    fn drop(&mut self) {
        let Some(device) = self.data.device() else {
            return;
        };
        let _g = konyok_ops::graph::capture_guard(&device);
        self.data = PoolData::Rows(None);
    }
}

impl SlotPool {
    /// Take a free page: the top of the stack, or with `backing` the lowest one that has memory
    /// (else the lowest).
    fn take_free(&mut self, backing: Option<&Backing>) -> Option<u32> {
        let Some(backing) = backing else {
            return self.free.pop();
        };
        let has_memory = |page: u32| backing.pages.get(page as usize).copied() == Some(true);
        let (index, _) = self
            .free
            .iter()
            .enumerate()
            .min_by_key(|(_, page)| (!has_memory(**page), **page))?;
        Some(self.free.swap_remove(index))
    }

    fn release(&mut self, p: u32) {
        if let Some(r) = self.refs.get_mut(p as usize)
            && *r > 0
        {
            *r -= 1;
            if *r == 0 {
                self.free.push(p);
            }
        }
    }

    fn new(data: PoolData, pages: usize, elastic: bool) -> SlotPool {
        SlotPool {
            data,
            refs: vec![0; pages],
            free: (0..pages as u32).rev().collect(),
            elastic,
        }
    }

    fn lost(slot: usize) -> Error {
        Error::Internal(format!(
            "pool of cache slot {slot} was lost to a panic in an earlier tensor op"
        ))
    }
}

/// A zeroed pool of `shape`: f16 for F16 values where pools are f16
/// (`konyok_ops::tensor::half_kv_pool`), else f32.
pub(crate) fn zero_pool<const D: usize>(
    shape: [usize; D],
    dtype: DType,
    device: &Device,
) -> Tensor<D> {
    let zeros = Tensor::<D>::zeros(shape, device);
    if dtype == DType::F16 && konyok_ops::tensor::half_kv_pool(device) {
        zeros.cast(burn::tensor::DType::F16)
    } else {
        zeros
    }
}

/// The bytes of one page of `pool`.
fn page_bytes(pool: &Tensor<4>) -> u64 {
    let [_, heads, tokens, dim] = pool.dims();
    (heads * tokens * dim * pool.dtype().size()) as u64
}

struct StoreInner {
    slots: Vec<Option<SlotPool>>,
    /// `None` when every pool has all its memory.
    backing: Option<Backing>,
}

impl StoreInner {
    /// The bytes of page runs `runs` in every elastic pool.
    fn parts(&self, runs: &[Range<usize>]) -> Parts {
        let mut parts = Parts::new();
        for tensor in self.elastic_tensors() {
            let pages = tensor.dims()[0];
            let page_bytes = page_bytes(tensor);
            for run in runs {
                let end = run.end.min(pages) as u64;
                parts.push((
                    tensor.clone(),
                    run.start as u64 * page_bytes..end * page_bytes,
                ));
            }
        }
        parts
    }

    /// The keys and values of every elastic pool.
    fn elastic_tensors(&self) -> impl Iterator<Item = &Tensor<4>> {
        let pools = self.slots.iter().flatten().filter(|pool| pool.elastic);
        pools
            .flat_map(|pool| match &pool.data {
                PoolData::Kv { k, v } => [k.as_deref(), v.as_deref()],
                _ => [None, None],
            })
            .flatten()
    }

    /// Put memory behind `pages`; on an error none of them counts as having any.
    fn back(&mut self, pages: &[u32]) -> Result<()> {
        let Some(backing) = &self.backing else {
            return Ok(());
        };
        let memory = backing.memory;
        let missing: Vec<usize> = pages
            .iter()
            .map(|&page| page as usize)
            .filter(|&page| !backing.pages[page])
            .collect();
        let runs: Vec<Range<usize>> = missing.iter().map(|&page| page..page + 1).collect();
        if runs.is_empty() {
            return Ok(());
        }
        if let Err(error) = memory.commit(self.parts(&runs)) {
            memory.decommit(self.parts(&runs))?;
            return Err(error);
        }
        if let Some(backing) = &mut self.backing {
            for page in missing {
                backing.pages[page] = true;
            }
        }
        Ok(())
    }

    /// The runs of pages no elastic pool references; empty when none of them has memory.
    fn idle_runs(&self) -> Vec<Range<usize>> {
        let mut runs: Vec<Range<usize>> = Vec::new();
        let Some(backing) = &self.backing else {
            return runs;
        };
        let mut any = false;
        for (page, has_memory) in backing.pages.iter().enumerate() {
            let mut pools = self.slots.iter().flatten().filter(|pool| pool.elastic);
            if !pools.all(|pool| pool.refs.get(page) == Some(&0)) {
                continue;
            }
            any |= has_memory;
            match runs.last_mut() {
                Some(run) if run.end == page => run.end = page + 1,
                _ => runs.push(page..page + 1),
            }
        }
        if !any {
            runs.clear();
        }
        runs
    }

    /// Return the memory of every page no elastic pool references.
    fn trim(&mut self) -> Result<()> {
        let runs = self.idle_runs();
        if runs.is_empty() {
            return Ok(());
        }
        let parts = self.parts(&runs);
        if let Some(backing) = &mut self.backing {
            backing.memory.decommit(parts)?;
            for page in runs.into_iter().flatten() {
                backing.pages[page] = false;
            }
        }
        Ok(())
    }
}

struct StoreShared {
    page_tokens: usize,
    n_pages: usize,
    kinds: Vec<LayerCacheKind>,
    bytes: Bytes,
    page_bytes: Bytes,
    device: Device,
    inner: Mutex<StoreInner>,
    _hold: Hold,
}

/// The KV page pools of one loaded model (cheap to clone; clones share the pools).
#[derive(Clone)]
pub struct PagedKvStore {
    shared: Arc<StoreShared>,
}

impl fmt::Debug for PagedKvStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedKvStore")
            .field("page_tokens", &self.shared.page_tokens)
            .field("n_pages", &self.shared.n_pages)
            .field("bytes", &self.shared.bytes)
            .finish()
    }
}

/// Pool occupancy, for `/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreUsage {
    pub page_tokens: usize,
    /// Pages per KV slot.
    pub n_pages: usize,
    /// Fewest free pages over the KV slots.
    pub free_pages: usize,
    /// Reserved bytes (all pools).
    pub bytes: Bytes,
    /// Bytes of the pages that have device memory: `bytes`, except on a backend with elastic
    /// memory.
    #[serde(default)]
    pub backed_bytes: Bytes,
}

/// Bytes of one page index across every KV and rows slot of `layout`: each KV slot holds its K
/// and V pools (`n_head_kv × head_dim` values per token, f32, or half the bytes where the device
/// takes f16 pools and the dtype is F16); each rows slot holds `width` values per token (f32, or
/// f16 where the device takes f16 pools and the rows sit on the device).
pub fn pool_page_bytes(layout: &CacheLayout, page_tokens: usize, device: &Device) -> Result<u64> {
    let overflow = || Error::InvalidInput("paged KV pool size overflows".into());
    let half = konyok_ops::tensor::half_kv_pool(device);
    let mut page_bytes: u64 = 0;
    for kind in &layout.layers {
        if let LayerCacheKind::Kv {
            n_head_kv,
            head_dim,
            dtype,
            ..
        } = kind
        {
            check_kv_dtype(*dtype)?;
            if *n_head_kv == 0 || *head_dim == 0 {
                return Err(Error::InvalidInput(format!(
                    "paged KV: layer geometry {n_head_kv} heads × {head_dim}"
                )));
            }
            let element_bytes = if half && *dtype == DType::F16 { 4 } else { 8 };
            let slot_bytes = n_head_kv
                .checked_mul(*head_dim)
                .and_then(|values| values.checked_mul(page_tokens))
                .and_then(|values| values.checked_mul(element_bytes))
                .ok_or_else(overflow)?;
            page_bytes = page_bytes
                .checked_add(slot_bytes as u64)
                .ok_or_else(overflow)?;
        }
        if let LayerCacheKind::Rows { width, elem, place } = kind {
            kind.check_rows()?;
            let narrow = half && *elem == DType::F16 && *place == RowsPlace::Device;
            let slot_bytes = width
                .checked_mul(page_tokens)
                .and_then(|values| values.checked_mul(if narrow { 2 } else { 4 }))
                .ok_or_else(overflow)?;
            page_bytes = page_bytes
                .checked_add(slot_bytes as u64)
                .ok_or_else(overflow)?;
        }
    }
    Ok(page_bytes)
}

impl PagedKvStore {
    /// Reserve (through `mem`, as `owner`) and allocate the pools for every KV and rows slot of
    /// `layout` (host rows count in the same reservation).
    pub fn new(
        layout: &CacheLayout,
        cfg: PagedConfig,
        device: &Device,
        mem: &dyn MemoryReservation,
        owner: &str,
    ) -> Result<PagedKvStore> {
        PagedKvStore::on_memory(layout, cfg, device, mem, owner, elastic(device))
    }

    fn on_memory(
        layout: &CacheLayout,
        cfg: PagedConfig,
        device: &Device,
        mem: &dyn MemoryReservation,
        owner: &str,
        memory: Option<&'static dyn ElasticMemory>,
    ) -> Result<PagedKvStore> {
        if cfg.page_tokens == 0 || cfg.n_pages == 0 {
            return Err(Error::InvalidInput(format!(
                "paged KV: page_tokens {} and n_pages {} must be > 0",
                cfg.page_tokens, cfg.n_pages
            )));
        }
        if u32::try_from(cfg.n_pages).is_err() || i32::try_from(cfg.n_pages).is_err() {
            return Err(Error::InvalidInput(format!(
                "paged KV: {} pages do not fit page ids",
                cfg.n_pages
            )));
        }
        let page_bytes = pool_page_bytes(layout, cfg.page_tokens, device)?;
        let half = konyok_ops::tensor::half_kv_pool(device);
        let overflow = || Error::InvalidInput("paged KV pool size overflows".into());
        let bytes = page_bytes
            .checked_mul(cfg.n_pages as u64)
            .ok_or_else(overflow)?;
        let hold = mem.reserve(owner, Bytes(bytes))?;
        let n = cfg.n_pages;
        let slots = layout
            .layers
            .iter()
            .map(|kind| match kind {
                LayerCacheKind::Kv {
                    n_head_kv,
                    head_dim,
                    dtype,
                    ..
                } => {
                    let shape = [n, *n_head_kv, cfg.page_tokens, *head_dim];
                    let on_demand = || match memory {
                        Some(memory) if !half => {
                            memory.zeros(shape, burn::tensor::DType::F32, device)
                        }
                        _ => Ok(None),
                    };
                    let (k, v, elastic) = match (on_demand()?, on_demand()?) {
                        (Some(k), Some(v)) => (k, v, true),
                        _ => {
                            let zeros = || zero_pool(shape, *dtype, device);
                            (zeros(), zeros(), false)
                        }
                    };
                    let data = PoolData::Kv {
                        k: Some(Box::new(k)),
                        v: Some(Box::new(v)),
                    };
                    Ok(Some(SlotPool::new(data, n, elastic)))
                }
                LayerCacheKind::Rows { width, elem, place } => {
                    let values = n * cfg.page_tokens * width;
                    let data = match (place, elem) {
                        (RowsPlace::Device, _) => {
                            let shape = [n, cfg.page_tokens, *width];
                            PoolData::Rows(Some(Box::new(zero_pool(shape, *elem, device))))
                        }
                        (RowsPlace::Host, DType::U32) => PoolData::HostU32(vec![0; values]),
                        (RowsPlace::Host, _) => PoolData::HostF32(vec![0.0; values]),
                    };
                    Ok(Some(SlotPool::new(data, n, false)))
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let backing = memory
            .filter(|_| slots.iter().flatten().any(|pool| pool.elastic))
            .map(|memory| Backing {
                memory,
                pages: vec![false; n],
            });
        Ok(PagedKvStore {
            shared: Arc::new(StoreShared {
                page_tokens: cfg.page_tokens,
                n_pages: n,
                kinds: layout.layers.clone(),
                bytes: Bytes(bytes),
                page_bytes: Bytes(page_bytes),
                device: device.clone(),
                inner: Mutex::new(StoreInner { slots, backing }),
                _hold: hold,
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, StoreInner> {
        self.shared
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub fn page_tokens(&self) -> usize {
        self.shared.page_tokens
    }

    /// Pages per KV slot.
    pub fn n_pages(&self) -> usize {
        self.shared.n_pages
    }

    /// Bytes reserved for all pools.
    pub fn bytes(&self) -> Bytes {
        self.shared.bytes
    }

    /// Bytes of one page index across every KV (K and V) and rows slot.
    pub fn page_bytes(&self) -> Bytes {
        self.shared.page_bytes
    }

    /// The cache kinds this store was built for.
    pub fn kinds(&self) -> &[LayerCacheKind] {
        &self.shared.kinds
    }

    /// Free pages of each cache slot (`None` for slots without pages).
    pub fn free_pages(&self) -> Vec<Option<usize>> {
        self.lock()
            .slots
            .iter()
            .map(|s| s.as_ref().map(|p| p.free.len()))
            .collect()
    }

    /// Fewest free pages over the paged slots (`n_pages` when the layout has none).
    pub fn min_free_pages(&self) -> usize {
        self.free_pages()
            .into_iter()
            .flatten()
            .min()
            .unwrap_or(self.shared.n_pages)
    }

    pub fn usage(&self) -> StoreUsage {
        StoreUsage {
            page_tokens: self.shared.page_tokens,
            n_pages: self.shared.n_pages,
            free_pages: self.min_free_pages(),
            bytes: self.shared.bytes,
            backed_bytes: self.backed_bytes(),
        }
    }

    /// See [`StoreUsage::backed_bytes`].
    fn backed_bytes(&self) -> Bytes {
        let inner = self.lock();
        inner.backing.as_ref().map_or(self.shared.bytes, |backing| {
            let empty = backing.pages.iter().filter(|has| !**has).count() as u64;
            let page: u64 = inner.elastic_tensors().map(page_bytes).sum();
            Bytes(self.shared.bytes.0.saturating_sub(empty * page))
        })
    }

    /// Return the device memory of the pages nobody holds (elastic pools; elsewhere a no-op).
    /// Waits for the device; must not run while a step is recorded.
    pub fn trim(&self) -> Result<()> {
        if self.lock().idle_runs().is_empty() {
            return Ok(());
        }
        let _capture = konyok_ops::graph::capture_guard(&self.shared.device)?;
        self.lock().trim()
    }

    /// Reference count of `page` in `slot` (tests, invariants).
    pub fn page_refs(&self, slot: usize, page: u32) -> Option<u32> {
        self.lock()
            .slots
            .get(slot)?
            .as_ref()?
            .refs
            .get(page as usize)
            .copied()
    }

    /// Check the pool bookkeeping: every page is either free (0 references, listed once in the
    /// free list) or referenced (not listed). Tests and debug assertions call this.
    pub fn check_invariants(&self) -> Result<()> {
        let g = self.lock();
        for (s, pool) in g.slots.iter().enumerate() {
            let Some(pool) = pool else { continue };
            let mut listed = vec![false; pool.refs.len()];
            for &p in &pool.free {
                let i = p as usize;
                if i >= listed.len() || listed[i] || pool.refs[i] != 0 {
                    return Err(Error::Internal(format!(
                        "slot {s}: free list entry {p} is referenced or duplicated"
                    )));
                }
                listed[i] = true;
            }
            for (i, (&r, &l)) in pool.refs.iter().zip(&listed).enumerate() {
                if r == 0 && !l {
                    return Err(Error::Internal(format!("slot {s}: page {i} leaked")));
                }
            }
        }
        Ok(())
    }

    /// An empty layer of `slot` (an `Err` when the slot holds no KV).
    pub fn layer(&self, slot: usize) -> Result<PagedKvLayer> {
        let Some(LayerCacheKind::Kv {
            n_head_kv: heads,
            head_dim: dim,
            dtype,
            ..
        }) = self.shared.kinds.get(slot)
        else {
            return Err(Error::Internal(format!("cache slot {slot} has no KV pool")));
        };
        Ok(PagedKvLayer {
            run: PageRun::new(self, slot),
            heads: *heads,
            head_dim: *dim,
            dtype: *dtype,
            dev: DeviceTable::default(),
        })
    }

    /// Empty rows of `slot` (an `Err` when the slot holds no rows).
    pub fn rows(&self, slot: usize) -> Result<PagedRows> {
        let Some(LayerCacheKind::Rows { width, elem, .. }) = self.shared.kinds.get(slot) else {
            return Err(Error::Internal(format!("cache slot {slot} has no rows")));
        };
        Ok(PagedRows {
            run: PageRun::new(self, slot),
            width: *width,
            elem: *elem,
        })
    }

    /// Whether `self` and `other` are the same pools.
    pub fn same(&self, other: &PagedKvStore) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }
}

/// The pages of one positional slot of one sequence, in a pool of a [`PagedKvStore`]: the block
/// table, the length and the reference counts, whatever the pages hold. Dropping it releases its
/// page references.
pub struct PageRun {
    store: PagedKvStore,
    slot: usize,
    table: Vec<u32>,
    len: usize,
}

impl fmt::Debug for PageRun {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PageRun")
            .field("slot", &self.slot)
            .field("len", &self.len)
            .field("table", &self.table)
            .finish()
    }
}

impl PageRun {
    fn new(store: &PagedKvStore, slot: usize) -> PageRun {
        PageRun {
            store: store.clone(),
            slot,
            table: Vec::new(),
            len: 0,
        }
    }

    /// The cache slot the pages belong to.
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Tokens (rows) stored.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The block table (pool pages, in token order).
    pub fn block_table(&self) -> &[u32] {
        &self.table
    }

    /// Fresh pages an append of `n_new` tokens takes from the pool: new pages past the table plus
    /// one for copy-on-write when the partially filled last page is shared.
    pub fn pages_needed(&self, n_new: usize) -> usize {
        if n_new == 0 {
            return 0;
        }
        let pt = self.store.page_tokens();
        let grow = (self.len.saturating_add(n_new))
            .div_ceil(pt)
            .saturating_sub(self.table.len());
        grow + usize::from(self.last_page_needs_copy())
    }

    fn last_page_needs_copy(&self) -> bool {
        let pt = self.store.page_tokens();
        if self.len.is_multiple_of(pt) {
            return false;
        }
        match self.table.last() {
            Some(&p) => self.store.page_refs(self.slot, p).is_some_and(|r| r > 1),
            None => false,
        }
    }

    /// A second handle on the first `len` tokens, sharing their pages (prompt cache insert and
    /// restore). `len` must not exceed the length.
    pub fn share(&self, len: usize) -> Result<PageRun> {
        if len > self.len {
            return Err(Error::Internal(format!(
                "share {len} tokens of cache slot {} holding {}",
                self.slot, self.len
            )));
        }
        let pages = len.div_ceil(self.store.page_tokens());
        let table: Vec<u32> = self.table[..pages].to_vec();
        {
            let mut g = self.store.lock();
            let pool = g
                .slots
                .get_mut(self.slot)
                .and_then(Option::as_mut)
                .ok_or_else(|| Error::Internal(format!("slot {} has no pool", self.slot)))?;
            for &p in &table {
                if let Some(r) = pool.refs.get_mut(p as usize) {
                    *r += 1;
                }
            }
        }
        Ok(PageRun {
            store: self.store.clone(),
            slot: self.slot,
            table,
            len,
        })
    }

    /// Forget every token at and after `len` (rollback of a failed step, prompt-cache restore);
    /// pages no longer covered are released, at `len == self.len()` those reserved past the length
    /// ([`KvLayer::reserve`]). A no-op when `len > self.len()`.
    pub fn truncate(&mut self, len: usize) {
        if len > self.len {
            return;
        }
        let keep = len.div_ceil(self.store.page_tokens());
        let dropped: Vec<u32> = self.table.split_off(keep);
        self.len = len;
        if dropped.is_empty() {
            return;
        }
        let mut g = self.store.lock();
        if let Some(Some(pool)) = g.slots.get_mut(self.slot) {
            for p in dropped {
                pool.release(p);
            }
        }
    }

    /// Whether `self` stores into `store`.
    pub fn belongs_to(&self, store: &PagedKvStore) -> bool {
        self.store.same(store)
    }

    /// Take the pages `n_new` more tokens need: copy-on-write of a shared, partially filled last
    /// page (popping the page for the copy cannot fail: the count is checked first), then fresh
    /// pages past the table. Nothing changes on `Err` (`OutOfMemory` when the pool cannot hold
    /// them).
    fn make_room(&mut self, n_new: usize) -> Result<()> {
        let pt = self.store.page_tokens();
        let new_len = self
            .len
            .checked_add(n_new)
            .ok_or_else(|| Error::InvalidInput("kv length overflows".into()))?;
        let grow = new_len.div_ceil(pt).saturating_sub(self.table.len());
        let store = self.store.clone();
        let _capture = (self.pages_needed(n_new) > 0)
            .then(|| konyok_ops::graph::capture_guard(&store.shared.device))
            .transpose()?;
        let mut inner = store.lock();
        let slot = self.slot;
        let n_pages = store.n_pages();
        let StoreInner { slots, backing } = &mut *inner;
        let pool = slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::Internal(format!("slot {slot} has no pool")))?;
        let cow = n_new > 0
            && !self.len.is_multiple_of(pt)
            && self
                .table
                .get(self.len / pt)
                .and_then(|&p| pool.refs.get(p as usize))
                .is_some_and(|&r| r > 1);
        let need = grow + usize::from(cow);
        if pool.free.len() < need {
            return Err(Error::OutOfMemory(format!(
                "KV pages exhausted: cache slot {slot} needs {need} page(s), {} free of {n_pages}",
                pool.free.len(),
            )));
        }
        let mut fresh: Vec<u32> = (0..need)
            .filter_map(|_| pool.take_free(backing.as_ref()))
            .collect();
        let backed = if pool.elastic {
            inner.back(&fresh)
        } else {
            Ok(())
        };
        let pool = inner
            .slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::Internal(format!("slot {slot} has no pool")))?;
        if let Err(error) = backed {
            pool.free.extend(fresh.into_iter().rev());
            return Err(error);
        }
        if cow && let Some(old) = self.table.get(self.len / pt).copied() {
            let copied = pool
                .data
                .copy_page(slot, n_pages, old as usize, fresh[0] as usize);
            if let Err(error) = copied {
                pool.free.extend(fresh.into_iter().rev());
                return Err(error);
            }
            let new = fresh.remove(0);
            pool.release(old);
            pool.refs[new as usize] = 1;
            self.table[self.len / pt] = new;
        }
        for page in fresh {
            pool.refs[page as usize] = 1;
            self.table.push(page);
        }
        Ok(())
    }

    /// Where `count` new rows after the stored ones go, page by page: `(offset in the new rows,
    /// rows, page, row in the page)`. The room must have been made.
    fn targets(&self, count: usize) -> Vec<(usize, usize, usize, usize)> {
        self.spans(self.len..self.len + count)
    }

    /// The pieces of the rows `range`: `(offset in the range, rows, page, row in the page)`.
    fn spans(&self, range: Range<usize>) -> Vec<(usize, usize, usize, usize)> {
        let page_tokens = self.store.page_tokens();
        let (mut spans, mut done) = (Vec::new(), 0);
        while done < range.len() {
            let position = range.start + done;
            let row = position % page_tokens;
            let count = (page_tokens - row).min(range.len() - done);
            let page = self.table[position / page_tokens] as usize;
            spans.push((done, count, page, row));
            done += count;
        }
        spans
    }
}

impl Drop for PageRun {
    fn drop(&mut self) {
        if self.table.is_empty() {
            return;
        }
        let mut g = self.store.lock();
        if let Some(Some(pool)) = g.slots.get_mut(self.slot) {
            for &p in &self.table {
                pool.release(p);
            }
        }
    }
}

/// One KV layer of one sequence, stored in pages of a [`PagedKvStore`].
#[derive(Debug)]
pub struct PagedKvLayer {
    run: PageRun,
    heads: usize,
    head_dim: usize,
    dtype: DType,
    /// The block table on the device (CubeCL devices: `[n_pages]` i32, one buffer for the
    /// layer's lifetime, written in place when the table changes), see [`PagedView::device_table`].
    dev: DeviceTable,
}

/// [`PagedKvLayer`]'s device block table and what it holds.
#[derive(Debug, Default)]
struct DeviceTable {
    table: Option<Tensor<1, Int>>,
    /// the entries the device buffer holds (a prefix of the host table when in sync)
    written: Vec<u32>,
    /// creation was tried (and failed: not a CubeCL device)
    tried: bool,
}

impl PagedKvLayer {
    /// The cache slot this layer belongs to.
    pub fn slot(&self) -> usize {
        self.run.slot
    }

    /// The block table (pool pages, in token order).
    pub fn block_table(&self) -> &[u32] {
        &self.run.table
    }

    /// The layer's pages (what a prompt-cache entry shares).
    pub fn run(&self) -> &PageRun {
        &self.run
    }

    /// See [`PageRun::pages_needed`].
    pub fn pages_needed(&self, more: usize) -> usize {
        self.run.pages_needed(more)
    }

    /// A second handle on the first `len` tokens, sharing their pages ([`PageRun::share`]).
    pub fn share(&self, len: usize) -> Result<PagedKvLayer> {
        let mut shared = self.run.store.layer(self.run.slot)?;
        shared.run = self.run.share(len)?;
        Ok(shared)
    }

    /// Hold the pages of `run` instead (a prompt-cache restore into an empty layer).
    pub(crate) fn adopt(&mut self, run: PageRun) {
        self.run = run;
    }

    /// See [`PageRun::truncate`].
    pub fn truncate(&mut self, len: usize) {
        self.run.truncate(len);
    }

    /// Whether `self` stores into `store`.
    pub fn belongs_to(&self, store: &PagedKvStore) -> bool {
        self.run.belongs_to(store)
    }

    /// Bring the device block table up to the host table (create it on first use on a CubeCL
    /// device; one in-place write when an entry changed). `false` without one.
    fn sync_device_table(&mut self, device: &Device) -> bool {
        if self.dev.table.is_none() {
            if self.dev.tried
                || !konyok_ops::tensor::use_fused(device, konyok_ops::tensor::Fusion::Kv)
            {
                self.dev.tried = true;
                return false;
            }
            self.dev.tried = true;
            let n = self.run.store.n_pages().next_multiple_of(64);
            self.dev.table = Some(Tensor::<1, Int>::from_data(
                TensorData::new(vec![0i32; n], [n]),
                device,
            ));
            self.dev.written = vec![0; n];
        }
        let Some(t) = self.dev.table.as_ref() else {
            return false;
        };
        if self.dev.written.get(..self.run.table.len()) != Some(self.run.table.as_slice()) {
            let mut all = self.dev.written.clone();
            all[..self.run.table.len()].copy_from_slice(&self.run.table);
            let words: Vec<i32> = all.iter().map(|&p| p as i32).collect();
            if !konyok_ops::graph::write_i32(t, &words) {
                if konyok_config::section::<konyok_config::fixed::Exec>().graph_trace {
                    eprintln!(
                        "konyok-cache: device block table write refused ({} words)",
                        words.len()
                    );
                }
                self.dev.table = None;
                return false;
            }
            self.dev.written = all;
        }
        true
    }

    fn check(&self, what: &str, t: &Tensor<3>) -> Result<usize> {
        let [h, n, d] = t.dims();
        if h != self.heads || d != self.head_dim {
            return Err(Error::InvalidInput(format!(
                "kv append ({what}): {:?}, layer stores [{}, _, {}]",
                t.dims(),
                self.heads,
                self.head_dim
            )));
        }
        Ok(n)
    }
}

impl KvLayer for PagedKvLayer {
    fn len(&self) -> usize {
        self.run.len
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        self.run.truncate(len);
        Ok(())
    }

    fn append(&mut self, k: Tensor<3>, v: Tensor<3>) -> Result<()> {
        let n = self.check("k", &k)?;
        if self.check("v", &v)? != n {
            return Err(Error::InvalidInput(format!(
                "kv append: k {:?} vs v {:?}",
                k.dims(),
                v.dims()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let fused = konyok_ops::tensor::use_fused(&k.device(), konyok_ops::tensor::Fusion::Kv);
        let (k, v) = if fused {
            check_kv_dtype(self.dtype)?;
            (k, v)
        } else {
            (
                round_to_storage(k, self.dtype)?,
                round_to_storage(v, self.dtype)?,
            )
        };
        let (h, d) = (self.heads, self.head_dim);
        let new_len = self
            .run
            .len
            .checked_add(n)
            .ok_or_else(|| Error::InvalidInput("kv length overflows".into()))?;
        self.run.make_room(n)?;
        let table = if fused && self.sync_device_table(&k.device()) {
            self.dev.table.clone()
        } else {
            None
        };
        let store = self.run.store.clone();
        let mut g = store.lock();
        let slot = self.run.slot;
        let pool = g
            .slots
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| Error::Internal(format!("slot {slot} has no KV pool")))?;
        let PoolData::Kv {
            k: key_pool,
            v: value_pool,
        } = &mut pool.data
        else {
            return Err(SlotPool::lost(slot));
        };
        let (Some(kp), Some(vp)) = (key_pool.take(), value_pool.take()) else {
            return Err(SlotPool::lost(slot));
        };
        let (mut kp, mut vp) = (*kp, *vp);
        for (t, m, page, row) in self.run.targets(n) {
            if fused {
                let stored = konyok_ops::tensor::kv_store_paged(
                    &k,
                    &v,
                    &kp,
                    &vp,
                    t,
                    m,
                    page,
                    row,
                    self.dtype,
                    table.as_ref(),
                );
                match stored {
                    Ok(Some((nk, nv))) => {
                        kp = nk;
                        vp = nv;
                    }
                    other => {
                        *key_pool = Some(Box::new(kp));
                        *value_pool = Some(Box::new(vp));
                        return Err(other.err().unwrap_or_else(|| {
                            Error::Internal("kv append: the fused store declined".into())
                        }));
                    }
                }
                continue;
            }
            let kc = k
                .clone()
                .slice([0..h, t..t + m, 0..d])
                .unsqueeze_dim::<4>(0);
            let vc = v
                .clone()
                .slice([0..h, t..t + m, 0..d])
                .unsqueeze_dim::<4>(0);
            let (kc, vc) = (kc.cast(kp.dtype()), vc.cast(vp.dtype()));
            kp = kp.slice_assign([page..page + 1, 0..h, row..row + m, 0..d], kc);
            vp = vp.slice_assign([page..page + 1, 0..h, row..row + m, 0..d], vc);
        }
        *key_pool = Some(Box::new(kp));
        *value_pool = Some(Box::new(vp));
        self.run.len = new_len;
        Ok(())
    }

    fn view(&self) -> Result<(Tensor<3>, Tensor<3>)> {
        if self.run.len == 0 {
            return Err(Error::InvalidInput("kv view of an empty layer".into()));
        }
        let (kp, vp) = {
            let g = self.run.store.lock();
            let pool = g
                .slots
                .get(self.run.slot)
                .and_then(Option::as_ref)
                .ok_or_else(|| Error::Internal(format!("slot {} has no KV pool", self.run.slot)))?;
            match &pool.data {
                PoolData::Kv {
                    k: Some(k),
                    v: Some(v),
                } => (k.as_ref().clone(), v.as_ref().clone()),
                _ => return Err(SlotPool::lost(self.run.slot)),
            }
        };
        let (h, d, pt) = (self.heads, self.head_dim, self.run.store.page_tokens());
        let n = self.run.table.len();
        let ids: Vec<i32> = self.run.table.iter().map(|&p| p as i32).collect();
        let idx = Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), &kp.device());
        let len = self.run.len;
        let gather = |pool: Tensor<4>| {
            pool.select(0, idx.clone())
                .swap_dims(0, 1)
                .reshape([h, n * pt, d])
                .slice([0..h, 0..len, 0..d])
                .cast(burn::tensor::DType::F32)
        };
        Ok((gather(kp), gather(vp)))
    }

    fn pages(&self) -> Option<PagedView> {
        let g = self.run.store.lock();
        let pool = g.slots.get(self.run.slot)?.as_ref()?;
        let PoolData::Kv { k, v } = &pool.data else {
            return None;
        };
        let need = self.run.len.div_ceil(self.run.store.page_tokens());
        Some(PagedView {
            page_tokens: self.run.store.page_tokens(),
            len: self.run.len,
            block_table: self.run.table[..need.min(self.run.table.len())].to_vec(),
            k_pool: k.as_deref()?.clone(),
            v_pool: v.as_deref()?.clone(),
            device_table: self.dev.table.clone(),
        })
    }

    fn reserve(&mut self, n: usize) -> Result<bool> {
        let device = {
            let g = self.run.store.lock();
            match g
                .slots
                .get(self.run.slot)
                .and_then(Option::as_ref)
                .and_then(|pool| pool.data.device())
            {
                Some(device) => device,
                None => return Ok(false),
            }
        };
        if !konyok_ops::tensor::use_fused(&device, konyok_ops::tensor::Fusion::Kv) {
            return Ok(false);
        }
        self.run.make_room(n)?;
        Ok(self.sync_device_table(&device))
    }

    fn commit_replayed(&mut self, n: usize) -> Result<()> {
        let pt = self.run.store.page_tokens();
        let new_len = self.run.len + n;
        if new_len.div_ceil(pt) > self.run.table.len()
            || self.dev.written.get(..self.run.table.len()) != Some(self.run.table.as_slice())
        {
            return Err(Error::Internal(format!(
                "kv: {n} replayed token(s) without reserved room"
            )));
        }
        self.run.len = new_len;
        Ok(())
    }

    fn rewind(&mut self, len: usize) -> Result<()> {
        self.run.len = self.run.len.min(len);
        Ok(())
    }
}

/// One slot of positional rows of one sequence, stored in pages of a [`PagedKvStore`].
#[derive(Debug)]
pub struct PagedRows {
    run: PageRun,
    width: usize,
    elem: DType,
}

impl PagedRows {
    /// The rows' pages (what a prompt-cache entry shares).
    pub fn run(&self) -> &PageRun {
        &self.run
    }

    /// Hold the pages of `run` instead (a prompt-cache restore into empty rows).
    pub(crate) fn adopt(&mut self, run: PageRun) {
        self.run = run;
    }

    /// See [`PageRun::truncate`].
    pub(crate) fn cut(&mut self, len: usize) {
        self.run.truncate(len);
    }

    /// Rows in `data`; an error when it is not whole rows of this slot's side and type.
    fn count(&self, data: &RowsData) -> Result<usize> {
        rows_count(data, self.width, self.elem, self.place())
            .map_err(|error| Error::InvalidInput(format!("cache slot {}: {error}", self.run.slot)))
    }

    fn place(&self) -> RowsPlace {
        match self.run.store.kinds().get(self.run.slot) {
            Some(LayerCacheKind::Rows { place, .. }) => *place,
            _ => RowsPlace::Host,
        }
    }

    /// The host values of the rows `range`, page by page.
    fn gather<Value: Copy>(&self, pool: &[Value], range: Range<usize>) -> Vec<Value> {
        let page_tokens = self.run.store.page_tokens();
        let mut values = Vec::with_capacity(range.len() * self.width);
        for (_, count, page, row) in self.run.spans(range) {
            let start = (page * page_tokens + row) * self.width;
            values.extend_from_slice(&pool[start..start + count * self.width]);
        }
        values
    }

    /// Write the host `values` of the new rows, page by page.
    fn scatter<Value: Copy>(&self, pool: &mut [Value], values: &[Value]) {
        let page_tokens = self.run.store.page_tokens();
        for (offset, count, page, row) in self.run.targets(values.len() / self.width) {
            let start = (page * page_tokens + row) * self.width;
            let source = offset * self.width;
            pool[start..start + count * self.width]
                .copy_from_slice(&values[source..source + count * self.width]);
        }
    }
}

/// Rows in `data` for a slot of `width` values of `elem` kept in `place`; an error when it is not
/// whole rows of that side and type. Shared with the contiguous cache.
pub(crate) fn rows_count(
    data: &RowsData,
    width: usize,
    elem: DType,
    place: RowsPlace,
) -> Result<usize> {
    let count = match (data, place, elem) {
        (RowsData::HostF32(values), RowsPlace::Host, DType::F32) => {
            (values.len() / width, values.len() % width)
        }
        (RowsData::HostU32(values), RowsPlace::Host, DType::U32) => {
            (values.len() / width, values.len() % width)
        }
        (RowsData::Device(rows), RowsPlace::Device, _) => {
            let [count, values] = rows.dims();
            (count, usize::from(values != width))
        }
        _ => {
            return Err(Error::InvalidInput(format!(
                "rows of another side or type than {elem:?} on the {place:?} side"
            )));
        }
    };
    match count {
        (count, 0) => Ok(count),
        _ => Err(Error::InvalidInput(format!(
            "values that are not whole rows of {width}"
        ))),
    }
}

/// The error of a rows access to a slot of another kind.
pub(crate) fn no_rows(slot: usize) -> Error {
    Error::Internal(format!("cache slot {slot} has no rows"))
}

/// The indices of the slots `wanted` accepts, ascending.
pub(crate) fn slots_where<Slot>(slots: &[Slot], wanted: impl Fn(&Slot) -> bool) -> Vec<usize> {
    let slots = slots.iter().enumerate();
    slots
        .filter(|(_, slot)| wanted(slot))
        .map(|(index, _)| index)
        .collect()
}

/// Refuse a range outside the `len` rows stored.
pub(crate) fn check_range(range: &Range<usize>, len: usize) -> Result<()> {
    if range.start <= range.end && range.end <= len {
        return Ok(());
    }
    Err(Error::InvalidInput(format!("rows {range:?} of {len}")))
}

impl RowsLayer for PagedRows {
    fn len(&self) -> usize {
        self.run.len
    }

    fn shape(&self) -> (usize, DType) {
        (self.width, self.elem)
    }

    fn append(&mut self, rows: RowsData) -> Result<()> {
        let count = self.count(&rows)?;
        if count == 0 {
            return Ok(());
        }
        let rows = match rows {
            RowsData::Device(rows) => {
                RowsData::Device(Box::new(round_to_storage(*rows, self.elem)?))
            }
            host => host,
        };
        self.run.make_room(count)?;
        let (store, slot) = (self.run.store.clone(), self.run.slot);
        let mut inner = store.lock();
        let pool = inner.slots.get_mut(slot).and_then(Option::as_mut);
        match (pool.map(|pool| &mut pool.data), &rows) {
            (Some(PoolData::HostF32(pool)), RowsData::HostF32(values)) => {
                self.scatter(pool, values);
            }
            (Some(PoolData::HostU32(pool)), RowsData::HostU32(values)) => {
                self.scatter(pool, values);
            }
            (Some(PoolData::Rows(held)), RowsData::Device(rows)) => {
                let mut pool = *held.take().ok_or_else(|| SlotPool::lost(slot))?;
                let width = self.width;
                for (offset, count, page, row) in self.run.targets(count) {
                    let piece = rows
                        .as_ref()
                        .clone()
                        .slice([offset..offset + count, 0..width])
                        .unsqueeze_dim::<3>(0)
                        .cast(pool.dtype());
                    pool = pool.slice_assign([page..page + 1, row..row + count, 0..width], piece);
                }
                *held = Some(Box::new(pool));
            }
            _ => return Err(SlotPool::lost(slot)),
        }
        self.run.len += count;
        Ok(())
    }

    fn view(&self, range: Range<usize>) -> Result<RowsData> {
        check_range(&range, self.run.len)?;
        let page_tokens = self.run.store.page_tokens();
        let inner = self.run.store.lock();
        let pool = inner.slots.get(self.run.slot).and_then(Option::as_ref);
        match pool.map(|pool| &pool.data) {
            Some(PoolData::HostF32(pool)) => Ok(RowsData::HostF32(self.gather(pool, range))),
            Some(PoolData::HostU32(pool)) => Ok(RowsData::HostU32(self.gather(pool, range))),
            Some(PoolData::Rows(Some(pool))) if !range.is_empty() => {
                let pool = pool.as_ref().clone();
                drop(inner);
                let (first, last) = (range.start / page_tokens, range.end.div_ceil(page_tokens));
                let pages: Vec<i32> = self.run.table[first..last]
                    .iter()
                    .map(|&page| page as i32)
                    .collect();
                let count = pages.len();
                let pages =
                    Tensor::<1, Int>::from_data(TensorData::new(pages, [count]), &pool.device());
                let start = range.start - first * page_tokens;
                let rows = pool
                    .select(0, pages)
                    .reshape([count * page_tokens, self.width])
                    .slice([start..start + range.len(), 0..self.width])
                    .cast(burn::tensor::DType::F32);
                Ok(RowsData::Device(Box::new(rows)))
            }
            Some(PoolData::Rows(Some(_))) => {
                Err(Error::InvalidInput("a device view of no rows".into()))
            }
            _ => Err(SlotPool::lost(self.run.slot)),
        }
    }

    fn pages(&self) -> Option<RowsView> {
        let inner = self.run.store.lock();
        let PoolData::Rows(pool) = &inner.slots.get(self.run.slot)?.as_ref()?.data else {
            return None;
        };
        let page_tokens = self.run.store.page_tokens();
        let count = self.run.len.div_ceil(page_tokens);
        Some(RowsView {
            page_tokens,
            len: self.run.len,
            block_table: self.run.table[..count].to_vec(),
            pool: pool.as_deref()?.clone(),
        })
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        self.run.truncate(len);
        Ok(())
    }

    fn rewind(&mut self, len: usize) -> Result<()> {
        self.run.len = self.run.len.min(len);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Budget, Unlimited};
    use konyok_core::ErrorKind;

    fn dev() -> Device {
        konyok_backend::open(&"flex".parse().unwrap()).unwrap()
    }

    fn layout(dtype: DType) -> CacheLayout {
        CacheLayout::sequential(vec![
            LayerCacheKind::Kv {
                n_head_kv: 2,
                head_dim: 3,
                dtype,
                rotation: None,
            },
            LayerCacheKind::None,
        ])
    }

    fn cfg(page_tokens: usize, n_pages: usize) -> PagedConfig {
        PagedConfig {
            page_tokens,
            n_pages,
        }
    }

    fn t(n: usize, base: f32, dev: &Device) -> Tensor<3> {
        let v: Vec<f32> = (0..2 * n * 3).map(|i| base + i as f32 * 0.37).collect();
        Tensor::from_data(TensorData::new(v, [2, n, 3]), dev)
    }

    fn host(t: Tensor<3>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    /// Elastic memory over ordinary tensors: which bytes of a pool are committed, at most `limit`
    /// of them at a time.
    #[derive(Debug)]
    struct Recorded {
        committed: Mutex<Vec<Range<u64>>>,
        limit: usize,
    }

    impl ElasticMemory for Recorded {
        fn zeros(
            &self,
            shape: [usize; 4],
            _dtype: burn::tensor::DType,
            device: &Device,
        ) -> Result<Option<Tensor<4>>> {
            Ok(Some(Tensor::zeros(shape, device)))
        }
        fn commit(&self, parts: Parts) -> Result<()> {
            let mut committed = self.committed.lock().unwrap();
            if committed.len() + parts.len() > self.limit {
                return Err(Error::OutOfMemory("full".into()));
            }
            committed.extend(parts.into_iter().map(|(_, bytes)| bytes));
            Ok(())
        }
        fn decommit(&self, parts: Parts) -> Result<()> {
            self.committed.lock().unwrap().retain(|held| {
                !parts
                    .iter()
                    .any(|(_, bytes)| bytes.start <= held.start && held.end <= bytes.end)
            });
            Ok(())
        }
        fn usage(&self, _tensor: Tensor<4>) -> Result<konyok_backend::elastic::ElasticUsage> {
            Err(Error::Unsupported("recorded memory".into()))
        }
    }

    #[test]
    fn elastic_pages_get_memory_when_taken_and_return_it_when_idle() {
        let device = dev();
        let memory: &'static Recorded = Box::leak(Box::new(Recorded {
            committed: Mutex::new(Vec::new()),
            limit: 6,
        }));
        let store = PagedKvStore::on_memory(
            &layout(DType::F32),
            cfg(4, 8),
            &device,
            &Unlimited,
            "elastic",
            Some(memory),
        )
        .unwrap();
        let page = store.page_bytes().0;
        assert_eq!(store.usage().backed_bytes, Bytes(0));
        let mut first = store.layer(0).unwrap();
        first
            .append(t(3, 1.0, &device), t(3, 2.0, &device))
            .unwrap();
        let mut second = store.layer(0).unwrap();
        second
            .append(t(8, 3.0, &device), t(8, 4.0, &device))
            .unwrap();
        assert_eq!(second.block_table(), [1, 2]);
        assert_eq!(store.usage().backed_bytes, Bytes(3 * page));

        let refused = second.append(t(1, 5.0, &device), t(1, 5.0, &device));
        assert_eq!(refused.unwrap_err().kind(), ErrorKind::OutOfMemory);
        assert_eq!((second.len(), store.min_free_pages()), (8, 5));
        assert_eq!(store.usage().backed_bytes, Bytes(3 * page));
        store.check_invariants().unwrap();

        drop(first);
        let mut third = store.layer(0).unwrap();
        third
            .append(t(4, 6.0, &device), t(4, 7.0, &device))
            .unwrap();
        assert_eq!(third.block_table(), [0]);
        drop(second);
        store.trim().unwrap();
        assert_eq!(store.usage().backed_bytes, Bytes(page));
        assert_eq!(
            *memory.committed.lock().unwrap(),
            [0..page / 2, 0..page / 2]
        );
        assert_eq!(host(third.view().unwrap().0), host(t(4, 6.0, &device)));
    }

    #[test]
    fn rows_beside_elastic_pools_neither_take_nor_hold_their_memory() {
        let device = dev();
        let memory: &'static Recorded = Box::leak(Box::new(Recorded {
            committed: Mutex::new(Vec::new()),
            limit: 2,
        }));
        let mut kinds = layout(DType::F32).layers;
        kinds[1] = LayerCacheKind::Rows {
            width: 5,
            elem: DType::F32,
            place: RowsPlace::Host,
        };
        let store = PagedKvStore::on_memory(
            &CacheLayout::sequential(kinds),
            cfg(4, 3),
            &device,
            &Unlimited,
            "mixed",
            Some(memory),
        )
        .unwrap();
        let row_bytes = Bytes(3 * 4 * 5 * 4);
        assert_eq!(store.usage().backed_bytes, row_bytes);

        let mut rows = store.rows(1).unwrap();
        rows.append(RowsData::HostF32(vec![0.5; 60])).unwrap();
        assert_eq!(store.usage().backed_bytes, row_bytes);
        assert!(memory.committed.lock().unwrap().is_empty());

        let mut keys = store.layer(0).unwrap();
        keys.append(t(4, 1.0, &device), t(4, 2.0, &device)).unwrap();
        assert_eq!(memory.committed.lock().unwrap().len(), 2);
        assert_eq!(store.usage().backed_bytes, Bytes(row_bytes.0 + 2 * 96));
        drop(keys);
        store.trim().unwrap();
        assert!(memory.committed.lock().unwrap().is_empty());
        assert_eq!((rows.len(), store.usage().backed_bytes), (12, row_bytes));
        store.check_invariants().unwrap();
    }

    #[test]
    fn f16_rounding_matches_half() {
        let d = dev();
        let xs = vec![0.1f32, 1.0 / 3.0, 65519.0, 1e-8, -2.718_281_7, 1.000_488_3];
        let r = round_to_storage(
            Tensor::<1>::from_data(TensorData::new(xs.clone(), [xs.len()]), &d),
            DType::F16,
        )
        .unwrap();
        let got = r.into_data().try_to_vec::<f32>().unwrap();
        let want: Vec<f32> = xs
            .iter()
            .map(|&x| half::f16::from_f32(x).to_f32())
            .collect();
        assert_eq!(got, want);
        let q = DType::Quant(konyok_core::QuantId::new("q8_0").unwrap());
        assert!(round_to_storage(t(1, 0.0, &d), q).is_err());
    }

    #[test]
    fn append_view_pages_and_release() {
        let d = dev();
        let store = PagedKvStore::new(&layout(DType::F32), cfg(4, 5), &d, &Unlimited, "t").unwrap();
        assert_eq!(store.bytes(), Bytes(5 * 2 * 3 * 4 * 8));
        let mut l = store.layer(0).unwrap();
        assert!(store.layer(1).is_err());
        l.append(t(3, 0.0, &d), t(3, 10.0, &d)).unwrap();
        l.append(t(6, 100.0, &d), t(6, 110.0, &d)).unwrap();
        assert_eq!(l.len(), 9);
        assert_eq!(l.block_table(), &[0, 1, 2]);
        let (k, v) = l.view().unwrap();
        let parts = [
            (0usize, 3usize, host(t(3, 0.0, &d))),
            (3, 6, host(t(6, 100.0, &d))),
        ];
        let k = host(k);
        for h in 0..2 {
            for (off, n, src) in &parts {
                for tok in 0..*n {
                    for x in 0..3 {
                        assert_eq!(k[(h * 9 + off + tok) * 3 + x], src[(h * n + tok) * 3 + x]);
                    }
                }
            }
        }
        assert_eq!(v.dims(), [2, 9, 3]);
        l.pages().unwrap().validate(2, 3).unwrap();
        assert_eq!(store.min_free_pages(), 2);
        let e = l.append(t(12, 0.0, &d), t(12, 0.0, &d)).unwrap_err();
        assert_eq!(e.kind(), konyok_core::ErrorKind::OutOfMemory);
        assert_eq!(l.len(), 9);
        assert_eq!(store.min_free_pages(), 2);
        assert_eq!(l.pages_needed(12), 3);
        assert!(l.append(t(1, 0.0, &d), t(2, 0.0, &d)).is_err());
        store.check_invariants().unwrap();
        drop(l);
        assert_eq!(store.min_free_pages(), 5);
        store.check_invariants().unwrap();
    }

    #[test]
    fn shared_partial_page_is_copied_on_write() {
        let d = dev();
        let store = PagedKvStore::new(&layout(DType::F16), cfg(4, 6), &d, &Unlimited, "t").unwrap();
        let mut a = store.layer(0).unwrap();
        a.append(t(6, 0.0, &d), t(6, 1.0, &d)).unwrap();
        let before = host(a.view().unwrap().0);
        let mut b = a.share(6).unwrap();
        assert_eq!(store.page_refs(0, 1), Some(2));
        assert_eq!(b.pages_needed(1), 1);
        b.append(t(1, 50.0, &d), t(1, 51.0, &d)).unwrap();
        assert_ne!(b.block_table()[1], a.block_table()[1]);
        assert_eq!(b.block_table()[0], a.block_table()[0]);
        assert_eq!(store.page_refs(0, 1), Some(1));
        assert_eq!(host(a.view().unwrap().0), before);
        let bk = host(b.view().unwrap().0);
        for h in 0..2 {
            assert_eq!(&bk[h * 21..h * 21 + 18], &before[h * 18..h * 18 + 18]);
        }
        let mut c = a.share(4).unwrap();
        assert_eq!(c.pages_needed(1), 1);
        c.append(t(1, 9.0, &d), t(1, 9.0, &d)).unwrap();
        assert_eq!(c.block_table()[0], a.block_table()[0]);
        store.check_invariants().unwrap();
        drop((a, b, c));
        assert_eq!(store.min_free_pages(), 6);
        store.check_invariants().unwrap();
    }

    #[test]
    fn truncate_releases_and_the_pool_is_reserved() {
        let d = dev();
        let budget = Budget::new(Bytes(10_000));
        let store = PagedKvStore::new(&layout(DType::F16), cfg(4, 4), &d, &budget, "m/kv").unwrap();
        assert_eq!(budget.used(), store.bytes());
        assert!(PagedKvStore::new(&layout(DType::F16), cfg(4, 100), &d, &budget, "m/kv").is_err());
        let mut l = store.layer(0).unwrap();
        l.append(t(9, 0.0, &d), t(9, 0.0, &d)).unwrap();
        l.truncate(4);
        assert_eq!(l.block_table().len(), 1);
        assert_eq!(store.min_free_pages(), 3);
        drop(l);
        drop(store);
        assert_eq!(budget.used(), Bytes::ZERO);
        let q = DType::Quant(konyok_core::QuantId::new("q4_0").unwrap());
        assert!(PagedKvStore::new(&layout(q), cfg(4, 1), &d, &Unlimited, "x").is_err());
        assert!(PagedKvStore::new(&layout(DType::F16), cfg(0, 1), &d, &Unlimited, "x").is_err());
    }
}
