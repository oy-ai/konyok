// SPDX-License-Identifier: Apache-2.0

//! Per-sequence cache interfaces. L3 (models) *uses* them; L4 (`konyok-cache`) *implements* them with
//! paged KV storage, recurrent-state slots, checkpoints and the prompt cache. Dependency inversion
//! keeps models ignorant of paging, eviction and sharing.

use burn::tensor::{Int, Tensor};
use konyok_core::{DType, Result};
use serde::{Deserialize, Serialize};

/// What one (virtual) layer stores per sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerCacheKind {
    /// Positional K/V: `[n_head_kv, len, head_dim]` each.
    Kv {
        n_head_kv: usize,
        head_dim: usize,
        /// Storage type: `F16` (ggml default) or a block-quant `DType::Quant("q8_0" | "q4_0")`
        /// (production bonsai runs `-ctk q4_0 -ctv q4_0`).
        dtype: DType,
        /// Hadamard block size applied to K/V (and Q) before quantised storage, as ggml's attention
        /// rotation for quantised KV does; `None` for F16 KV.
        #[serde(default)]
        rotation: Option<usize>,
    },
    /// Fixed-size recurrent state (GDN): conv window + SSM state, f32. Not positional: prompt-cache
    /// reuse needs an exact checkpoint at the reuse point.
    Recurrent {
        conv_elems: usize,
        state_elems: usize,
    },
    /// Positional rows, one of `width` values per row of the call (token history, index keys):
    /// cut to a length like K/V, so they never need a checkpoint. See [`RowsLayer`].
    Rows {
        width: usize,
        /// `F32`, `F16` (values rounded at append) or `U32`; the supported pairs with `place` are
        /// [`LayerCacheKind::check_rows`]'s.
        elem: DType,
        place: RowsPlace,
    },
    /// Stateless layer (encoders, or a layer with no cache).
    None,
}

/// Where a `Rows` slot keeps its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowsPlace {
    /// Host memory: read every step without a device round trip (token ids for hashing).
    Host,
    /// The model's device: read by a kernel (index keys).
    Device,
}

impl LayerCacheKind {
    /// Refuse a `Rows` kind no cache stores: a zero width, or an element type its place does not
    /// hold (host: `F32`, `U32`; device: `F32`, `F16`). Other kinds pass.
    pub fn check_rows(&self) -> Result<()> {
        let LayerCacheKind::Rows { width, elem, place } = self else {
            return Ok(());
        };
        let held = matches!(
            (place, elem),
            (RowsPlace::Host, DType::F32 | DType::U32)
                | (RowsPlace::Device, DType::F32 | DType::F16)
        );
        if held && *width > 0 {
            return Ok(());
        }
        Err(konyok_core::Error::Unsupported(format!(
            "rows of {width} {elem:?} values on the {place:?} side"
        )))
    }
}

/// The cache layout of a model *under a schedule*. `layers` are *virtual* layers (cache slots): a
/// schedule that visits a physical layer several times (looped graphs) declares one slot per visit
/// that needs its own state; `slot_layer[s]` is the physical layer slot `s` belongs to. A layer
/// with several states has several slots: its first state in slot = layer, the others after the
/// last layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheLayout {
    pub layers: Vec<LayerCacheKind>,
    /// Physical layer of each slot (`slot_layer.len() == layers.len()`).
    pub slot_layer: Vec<usize>,
}

impl CacheLayout {
    /// The identity layout of a sequential schedule (slot i = layer i).
    pub fn sequential(layers: Vec<LayerCacheKind>) -> CacheLayout {
        let slot_layer = (0..layers.len()).collect();
        CacheLayout { layers, slot_layer }
    }

    /// The layout of `schedule` over a model whose physical layers have the cache kinds `physical`
    /// (what `CausalLm::cache_layout` implementations return).
    pub fn for_schedule(
        physical: &[LayerCacheKind],
        schedule: &dyn crate::schedule::LayerSchedule,
    ) -> Result<CacheLayout> {
        CacheLayout::for_slots(physical, schedule.slot_layers(physical.len()))
    }

    /// Number of virtual slots.
    pub fn n_slots(&self) -> usize {
        self.layers.len()
    }

    /// Build the virtual layout from per-physical-layer kinds and a schedule's slot map
    /// (`slot_layer[s]` = physical layer of slot `s`; every entry must name an existing layer).
    pub fn for_slots(physical: &[LayerCacheKind], slot_layer: Vec<usize>) -> Result<CacheLayout> {
        let mut layers = Vec::with_capacity(slot_layer.len());
        for &l in &slot_layer {
            let kind = physical.get(l).ok_or_else(|| {
                konyok_core::Error::InvalidInput(format!(
                    "schedule slot maps to layer {l}, model has {}",
                    physical.len()
                ))
            })?;
            layers.push(kind.clone());
        }
        Ok(CacheLayout { layers, slot_layer })
    }
}

/// Direct access to a paged KV layer, for attention kernels that read pages in place (flash-decode)
/// instead of gathering a contiguous copy every step.
///
/// Contract (implemented by L4 `konyok-cache`, relied on by L1 attention kernels):
/// * the pools are shared by every sequence of the model and layer; `k_pool`/`v_pool` are
///   `[n_pages_in_pool, n_head_kv, page_tokens, head_dim]`;
/// * `block_table[i]` is the pool page holding this sequence's tokens
///   `i·page_tokens .. (i+1)·page_tokens`; `block_table.len() == ceil(len / page_tokens)`; every
///   entry is `< n_pages_in_pool`; pages of one sequence are distinct;
/// * only the first `len − i·page_tokens` tokens of the last page are valid: kernels mask the rest
///   (their contents are unspecified — a freed page is not zeroed);
/// * F16 storage is exposed as f32 pools (rounded to f16 at append, as ggml stores it); quantised
///   storage (`LayerCacheKind::Kv { dtype: Quant(..) }`) is not exposed here — the cache crate's
///   own API hands out the packed words, and `pages()` returns `None` for it;
/// * the view is a snapshot: valid until the next `append` on this layer (appending may allocate
///   a page and grow `block_table`); a kernel never writes through it;
/// * positions are logical: token `t` of the sequence sits at page `block_table[t / page_tokens]`,
///   row `t % page_tokens`; shared prefix pages (prompt cache) appear in several sequences' tables.
#[derive(Debug, Clone)]
pub struct PagedView {
    pub page_tokens: usize,
    /// Tokens stored for this sequence (the last page may be partial).
    pub len: usize,
    pub block_table: Vec<u32>,
    pub k_pool: Tensor<4>,
    pub v_pool: Tensor<4>,
    /// The block table on the device (`[capacity]` i32, its first `block_table.len()` entries
    /// equal to `block_table`, the rest unspecified), when the storage keeps one: one buffer for
    /// the layer's lifetime, written in place when a page is added, so a recorded decode step
    /// that reads it stays valid across page boundaries. `None`: kernels upload `block_table`.
    pub device_table: Option<Tensor<1, Int>>,
}

impl PagedView {
    /// Check the contract above against the layer's head geometry (kernels call this before
    /// indexing; a violation is an L4 bug reported as `Internal`).
    pub fn validate(&self, n_head_kv: usize, head_dim: usize) -> Result<()> {
        let bad = |m: String| Err(konyok_core::Error::Internal(format!("paged KV view: {m}")));
        if self.page_tokens == 0 {
            return bad("page_tokens is 0".into());
        }
        let k = self.k_pool.dims();
        if k != self.v_pool.dims() {
            return bad(format!("k pool {k:?} != v pool {:?}", self.v_pool.dims()));
        }
        if k[1] != n_head_kv || k[2] != self.page_tokens || k[3] != head_dim {
            return bad(format!(
                "pool {k:?}, expected [_, {n_head_kv}, {}, {head_dim}]",
                self.page_tokens
            ));
        }
        if self.block_table.len() != self.len.div_ceil(self.page_tokens) {
            return bad(format!(
                "{} pages for {} tokens of {} per page",
                self.block_table.len(),
                self.len,
                self.page_tokens
            ));
        }
        let mut seen = self.block_table.clone();
        seen.sort_unstable();
        if let Some(&p) = seen.last()
            && p as usize >= k[0]
        {
            return bad(format!("page {p} outside a pool of {}", k[0]));
        }
        if seen.windows(2).any(|w| w[0] == w[1]) {
            return bad("a page appears twice".into());
        }
        Ok(())
    }
}

/// One KV layer of one sequence.
pub trait KvLayer: Send {
    /// Tokens stored.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append `k`, `v` (`[n_head_kv, n_new, head_dim]`, f32 on the model's device; stored in the
    /// layout's dtype — rounding happens here, as in ggml).
    fn append(&mut self, k: Tensor<3>, v: Tensor<3>) -> Result<()>;

    /// All stored K, V as f32 views `[n_head_kv, len, head_dim]`. A paged implementation gathers
    /// (O(len) per call): fine for the reference path and tests, not for decode at long context.
    fn view(&self) -> Result<(Tensor<3>, Tensor<3>)>;

    /// In-place paged access for kernels that read pages directly; `None` for non-paged storage
    /// (the caller then uses [`view`](KvLayer::view)).
    fn pages(&self) -> Option<PagedView> {
        None
    }

    /// Make room for `n` more tokens without storing them: grow the storage or take the pages
    /// (and write the device block table) now, so that the [`append`](KvLayer::append) of the
    /// next step allocates nothing and its launches only write in place — what a recorded decode
    /// step needs (CUDA-graph replay: the storage a recording captured must stay where it is).
    /// `Ok(false)`: this storage does not support it (the caller keeps the eager path).
    fn reserve(&mut self, n: usize) -> Result<bool> {
        let _ = n;
        Ok(false)
    }

    /// Count `n` tokens a replayed step stored (into room [`reserve`](KvLayer::reserve)d before):
    /// the bookkeeping of an [`append`](KvLayer::append) without its launches.
    fn commit_replayed(&mut self, n: usize) -> Result<()> {
        let _ = n;
        Err(konyok_core::Error::Unsupported(
            "kv layer: replayed appends".into(),
        ))
    }

    /// Forget every token at and after `len` (the bookkeeping of a recorded step whose recording
    /// failed, so its launches never ran). Storage stays reserved.
    fn rewind(&mut self, len: usize) -> Result<()> {
        let _ = len;
        Err(konyok_core::Error::Unsupported("kv layer: rewind".into()))
    }

    /// Forget every token at and after `len` (speculative-decoding rollback). A no-op when
    /// `len >= self.len()`. Default: unsupported.
    fn truncate(&mut self, len: usize) -> Result<()> {
        let _ = len;
        Err(konyok_core::Error::Unsupported(
            "this KV layer cannot truncate".into(),
        ))
    }

    /// Append `n` tokens whose K/V a fused producer kernel rounds and stores itself: the layer
    /// makes room and hands `store` the target ([`KvTarget`]: rows `row .. row + n` of page `page`
    /// of the pools); `store` returns the pools it wrote (`None`: it did not run, nothing
    /// changed). `Ok(false)` when this layer has no single in-place target for the `n` rows, or
    /// `store` declined: the caller then uses [`append`](KvLayer::append).
    #[allow(clippy::type_complexity)]
    fn append_with(
        &mut self,
        _n: usize,
        _store: &mut dyn FnMut(KvTarget) -> Result<Option<(Tensor<4>, Tensor<4>)>>,
    ) -> Result<bool> {
        Ok(false)
    }
}

/// Where [`KvLayer::append_with`]'s producer writes: rows `row ..` of page `page` of the pools
/// (`[pages, n_head_kv, page_tokens, head_dim]`, contiguous, written in place), rounded to `dtype`.
/// `table`: the sequence's device block table where the layer keeps one (a paged layer; entry `i`
/// = the page of tokens `i·page_tokens ..`), so a decode step's producer can take the page on the
/// device (a recorded step then replays across page boundaries); `None` for one fixed page.
#[derive(Debug, Clone)]
pub struct KvTarget {
    pub k_pool: Tensor<4>,
    pub v_pool: Tensor<4>,
    pub page: usize,
    pub row: usize,
    pub dtype: konyok_core::DType,
    pub table: Option<Tensor<1, burn::tensor::Int>>,
}

/// One recurrent layer of one sequence.
pub trait StateLayer: Send {
    /// `(conv_window, ssm_state)` as last `set`, or `None` for a fresh sequence (the model then
    /// starts from zeros of the shapes it knows).
    fn get(&self) -> Result<Option<(Tensor<2>, Tensor<3>)>>;

    fn set(&mut self, conv: Tensor<2>, ssm: Tensor<3>) -> Result<()>;
}

/// Rows on their way into or out of a [`RowsLayer`]: row-major, `rows · width` values.
#[derive(Debug, Clone)]
pub enum RowsData {
    /// A host slot of `F32`.
    HostF32(Vec<f32>),
    /// A host slot of `U32`.
    HostU32(Vec<u32>),
    /// A device slot: `[rows, width]`, f32 (an `F16` slot rounds at append).
    Device(Box<Tensor<2>>),
}

impl RowsData {
    /// Token ids as the values of a host slot of `elem`. An id that `elem` cannot hold exactly is
    /// an error.
    pub fn from_ids(ids: &[u32], elem: DType) -> Result<RowsData> {
        match elem {
            DType::U32 => Ok(RowsData::HostU32(ids.to_vec())),
            DType::F32 => ids
                .iter()
                .map(|&id| {
                    let value = id as f32;
                    (value as u32 == id && id < u32::MAX)
                        .then_some(value)
                        .ok_or_else(|| {
                            konyok_core::Error::InvalidInput(format!("id {id} is not exact in f32"))
                        })
                })
                .collect::<Result<Vec<f32>>>()
                .map(RowsData::HostF32),
            other => Err(konyok_core::Error::Unsupported(format!(
                "ids in rows of {other:?}"
            ))),
        }
    }

    /// The ids [`from_ids`](RowsData::from_ids) stored.
    pub fn into_ids(self) -> Result<Vec<u32>> {
        match self {
            RowsData::HostU32(ids) => Ok(ids),
            RowsData::HostF32(values) => Ok(values.into_iter().map(|value| value as u32).collect()),
            RowsData::Device(_) => Err(konyok_core::Error::Internal(
                "ids of a device slot would need a read-back".into(),
            )),
        }
    }

    /// The `[rows, width]` tensor of a device slot.
    pub fn into_device(self) -> Result<Tensor<2>> {
        match self {
            RowsData::Device(rows) => Ok(*rows),
            _ => Err(konyok_core::Error::Internal(
                "a host slot of rows holds no device tensor".into(),
            )),
        }
    }
}

/// Direct access to a paged device slot of rows, the [`PagedView`] of one tensor: row `t` of the
/// sequence is row `t % page_tokens` of page `block_table[t / page_tokens]` of `pool`
/// (`[n_pages_in_pool, page_tokens, width]`; f32, or f16 for an `F16` slot where the K/V pools are
/// f16 too). A snapshot, valid until the next append.
#[derive(Debug, Clone)]
pub struct RowsView {
    pub page_tokens: usize,
    /// Rows stored for this sequence (the last page may be partial).
    pub len: usize,
    pub block_table: Vec<u32>,
    pub pool: Tensor<3>,
}

/// One slot of positional rows of one sequence ([`LayerCacheKind::Rows`]). The slot owns the
/// history: a kernel reads it here and appends the rows of its call, one per row of the call, and
/// keeps none of it itself.
pub trait RowsLayer: Send {
    /// Rows stored.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Values per row and the slot's element type.
    fn shape(&self) -> (usize, DType);

    /// Values per row.
    fn width(&self) -> usize {
        self.shape().0
    }

    /// The slot's element type.
    fn elem(&self) -> DType {
        self.shape().1
    }

    /// Append whole rows. Data of another side or element type than the slot's is an error.
    fn append(&mut self, rows: RowsData) -> Result<()>;

    /// A copy of rows `range` (within `0..len`). O(rows) per call: a host kernel asks for the few
    /// rows it needs, a device kernel at long context reads [`pages`](RowsLayer::pages).
    fn view(&self, range: std::ops::Range<usize>) -> Result<RowsData>;

    /// In-place access for device kernels; `None` for a host slot.
    fn pages(&self) -> Option<RowsView> {
        None
    }

    /// Forget every row at and after `len` (refused drafts, a failed step). A no-op when
    /// `len >= self.len()`.
    fn truncate(&mut self, len: usize) -> Result<()>;

    /// [`truncate`](RowsLayer::truncate) that keeps the storage reserved (a recorded step whose
    /// recording failed).
    fn rewind(&mut self, len: usize) -> Result<()>;
}

/// All cache state of one sequence. `slot` is a cache slot of the model's [`CacheLayout`]; a call
/// for a slot of another kind is an error that names the slot.
pub trait SequenceCache: Send {
    /// Tokens already processed (= next position).
    fn n_past(&self) -> usize;

    fn kv(&mut self, layer: usize) -> Result<&mut dyn KvLayer>;

    fn state(&mut self, layer: usize) -> Result<&mut dyn StateLayer>;

    /// The positional rows of `slot`. Default: unsupported.
    fn rows(&mut self, slot: usize) -> Result<&mut dyn RowsLayer> {
        Err(konyok_core::Error::Unsupported(format!(
            "cache slot {slot}: this sequence cache stores no rows"
        )))
    }

    /// Every slot that holds recurrent state, ascending: what a partial rewind has to restore
    /// (`konyok_graph::model::rewind_verify` refuses a verify that misses one). `None`: this
    /// cache does not know its layout, so nothing is checked.
    fn recurrent_slots(&self) -> Option<Vec<usize>> {
        None
    }

    /// Called by the model after a successful forward of `n` tokens.
    fn advance(&mut self, n: usize) -> Result<()>;

    /// Rewind to `n_past` tokens (`<= n_past()`): every KV and rows slot is truncated there and
    /// `n_past` set. Recurrent state is NOT touched (the caller restores it from a verify's per-position
    /// states, see `konyok_graph::model::rewind_verify`). Default: unsupported.
    fn truncate(&mut self, n_past: usize) -> Result<()> {
        let _ = n_past;
        Err(konyok_core::Error::Unsupported(
            "this sequence cache cannot rewind".into(),
        ))
    }

    /// Back to `n_past` tokens (the KV layers rewound with [`KvLayer::rewind`], the rows with
    /// [`RowsLayer::rewind`]; recurrent state is the caller's to restore): undoes the bookkeeping of a recorded decode step whose recording
    /// failed. Unsupported by default.
    fn rewind(&mut self, n_past: usize) -> Result<()> {
        let _ = n_past;
        Err(konyok_core::Error::Unsupported(
            "sequence cache: rewind".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tensor;

    fn view(pages: usize, page_tokens: usize, len: usize, table: Vec<u32>) -> PagedView {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let pool = Tensor::<4>::zeros([pages, 2, page_tokens, 8], &dev);
        PagedView {
            page_tokens,
            len,
            block_table: table,
            k_pool: pool.clone(),
            v_pool: pool,
            device_table: None,
        }
    }

    #[test]
    fn paged_view_contract() {
        assert!(view(4, 16, 17, vec![3, 0]).validate(2, 8).is_ok());
        assert!(view(4, 16, 0, vec![]).validate(2, 8).is_ok());
        assert!(view(4, 16, 17, vec![3]).validate(2, 8).is_err());
        assert!(view(4, 16, 17, vec![3, 4]).validate(2, 8).is_err());
        assert!(view(4, 16, 17, vec![1, 1]).validate(2, 8).is_err());
        assert!(view(4, 16, 17, vec![3, 0]).validate(1, 8).is_err());
        assert!(view(4, 16, 17, vec![3, 0]).validate(2, 4).is_err());
    }

    #[test]
    fn layouts_follow_the_slot_map() {
        let kinds = vec![
            LayerCacheKind::None,
            LayerCacheKind::Recurrent {
                conv_elems: 1,
                state_elems: 1,
            },
        ];
        let l = CacheLayout::for_slots(&kinds, vec![0, 1, 1]).unwrap();
        assert_eq!(l.n_slots(), 3);
        assert_eq!(l.layers[2], kinds[1]);
        assert_eq!(
            CacheLayout::sequential(kinds.clone()).slot_layer,
            vec![0, 1]
        );
        assert!(CacheLayout::for_slots(&kinds, vec![2]).is_err());
    }
}
