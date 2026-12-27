// SPDX-License-Identifier: Apache-2.0

//! The simplest correct cache: one growing K and V tensor per layer, recurrent state as-is.
//! No sharing, no paging. Good for tests, golden runs and day-1 model bring-up. Stores exactly the
//! values the paged store does (rounded to the layout dtype on write), so both give identical
//! model outputs (tested in `tests/caches.rs`).
//!
//! Two storages with the same values: on host devices (and with `KONYOK_UNFUSED=1`) the K/V tensors
//! are concatenated per append (O(n)); on CubeCL devices they live in a buffer of doubling
//! capacity (`[1, h, cap, d]`, written in place by one fused round-and-store kernel per append)
//! that is offered to attention kernels as a single page ([`KvLayer::pages`]), so flash attention
//! reads it in place. F16 KV is held in f16 buffers where the paged pools are f16
//! (`konyok_ops::tensor::half_kv_pool`, Vulkan); [`KvLayer::view`] widens a copy to f32.

use crate::paged::{check_range, no_rows, round_to_storage, rows_count, slots_where, zero_pool};
use burn::tensor::{Device, Tensor};
use konyok_core::{DType, Error, Result};
use konyok_graph::cache::{
    CacheLayout, KvLayer, KvTarget, LayerCacheKind, PagedView, RowsData, RowsLayer, RowsPlace,
    RowsView, SequenceCache, StateLayer,
};
use std::ops::Range;

/// One contiguous KV layer.
#[derive(Debug)]
pub struct ContiguousKv {
    dtype: DType,
    kv: Option<(Tensor<3>, Tensor<3>)>,
    buf: Option<Box<KvBuf>>,
    /// Capacity bound of the buffer storage (the sequence's `n_ctx`; growth never goes past it
    /// unless an append needs more).
    max_tokens: usize,
}

/// The CubeCL-device storage: `[1, h, cap, d]` K and V, the first `len` tokens valid.
#[derive(Debug)]
struct KvBuf {
    k: Tensor<4>,
    v: Tensor<4>,
    len: usize,
}

impl KvBuf {
    fn cap(&self) -> usize {
        self.k.dims()[2]
    }
}

impl ContiguousKv {
    /// An empty layer storing `dtype` (`F16` = ggml's default KV type).
    pub fn new(dtype: DType) -> Self {
        ContiguousKv::with_max_tokens(dtype, usize::MAX)
    }

    /// [`new`](Self::new) with a bound on the preallocated capacity (the sequence's `n_ctx`).
    pub fn with_max_tokens(dtype: DType, max_tokens: usize) -> Self {
        ContiguousKv {
            dtype,
            kv: None,
            buf: None,
            max_tokens,
        }
    }

    /// Room for `need` tokens in the buffer (doubling from 256 tokens, then `max_tokens` once
    /// past half of it; the stored rows are copied over).
    fn grow(&mut self, h: usize, d: usize, need: usize, device: &burn::tensor::Device) {
        let len = self.buf.as_ref().map_or(0, |b| b.len);
        if self.buf.as_ref().is_none_or(|b| b.cap() < need) {
            let old = self.buf.as_ref().map_or(0, |b| b.cap());
            let doubled = (old * 2).max(256);
            let grown = if doubled.saturating_mul(2) > self.max_tokens {
                self.max_tokens
            } else {
                doubled
            };
            let cap = grown.min(self.max_tokens).max(need).next_multiple_of(256);
            let zeros = || zero_pool([1, h, cap, d], self.dtype, device);
            let mut nk = zeros();
            let mut nv = zeros();
            if let Some(b) = self.buf.take()
                && b.len > 0
            {
                let r = [0..1, 0..h, 0..b.len, 0..d];
                nk = nk.slice_assign(r.clone(), b.k.slice(r.clone()));
                nv = nv.slice_assign(r.clone(), b.v.slice(r));
            }
            self.buf = Some(Box::new(KvBuf { k: nk, v: nv, len }));
        }
    }

    /// The buffer path: grow when needed (doubling, from 256 tokens, bounded by `max_tokens`),
    /// then round and store the new rows in one kernel. `Ok(false)` when the fused store does not
    /// apply (the caller takes the concatenating path).
    fn append_buffered(&mut self, k: &Tensor<3>, v: &Tensor<3>) -> Result<bool> {
        if self.kv.is_some()
            || !konyok_ops::tensor::use_fused(&k.device(), konyok_ops::tensor::Fusion::Kv)
        {
            return Ok(false);
        }
        let [h, n, d] = k.dims();
        if n == 0 {
            return Ok(true);
        }
        let len = self.buf.as_ref().map_or(0, |b| b.len);
        let need = len + n;
        self.grow(h, d, need, &k.device());
        let Some(b) = self.buf.as_mut() else {
            return Err(Error::Internal("kv buffer missing after growth".into()));
        };
        match konyok_ops::tensor::kv_store(k, v, &b.k, &b.v, 0, n, 0, len, self.dtype)? {
            Some((kp, vp)) => {
                b.k = kp;
                b.v = vp;
                b.len = need;
                Ok(true)
            }
            None if len == 0 => {
                self.buf = None;
                Ok(false)
            }
            None => Err(Error::Internal(
                "kv append: the fused store declined a buffered layer".into(),
            )),
        }
    }
}

impl Default for ContiguousKv {
    fn default() -> Self {
        ContiguousKv::new(DType::F16)
    }
}

impl KvLayer for ContiguousKv {
    fn len(&self) -> usize {
        if let Some(b) = &self.buf {
            return b.len;
        }
        self.kv.as_ref().map_or(0, |(k, _)| k.dims()[1])
    }

    fn append(&mut self, k: Tensor<3>, v: Tensor<3>) -> Result<()> {
        if k.dims() != v.dims() {
            return Err(Error::InvalidInput(format!(
                "kv append: k {:?} vs v {:?}",
                k.dims(),
                v.dims()
            )));
        }
        let held = match (&self.kv, &self.buf) {
            (Some((k0, _)), _) => Some((k0.dims()[0], k0.dims()[2])),
            (None, Some(b)) => Some((b.k.dims()[1], b.k.dims()[3])),
            (None, None) => None,
        };
        if let Some((h0, d0)) = held {
            let [h, _, d] = k.dims();
            if (h, d) != (h0, d0) {
                return Err(Error::InvalidInput(format!(
                    "kv append: {:?} onto a layer of [{h0}, _, {d0}]",
                    k.dims()
                )));
            }
        }
        if self.append_buffered(&k, &v)? {
            return Ok(());
        }
        let k = round_to_storage(k, self.dtype)?;
        let v = round_to_storage(v, self.dtype)?;
        self.kv = Some(match self.kv.take() {
            None => (k, v),
            Some((k0, v0)) => (Tensor::cat(vec![k0, k], 1), Tensor::cat(vec![v0, v], 1)),
        });
        Ok(())
    }

    fn view(&self) -> Result<(Tensor<3>, Tensor<3>)> {
        if let Some(b) = &self.buf
            && b.len > 0
        {
            let [_, h, _, d] = b.k.dims();
            let take = |t: &Tensor<4>| {
                let t = t.clone().narrow(2, 0, b.len).reshape([h, b.len, d]);
                if t.dtype() == burn::tensor::DType::F16 {
                    t.cast(burn::tensor::DType::F32)
                } else {
                    t
                }
            };
            return Ok((take(&b.k), take(&b.v)));
        }
        self.kv
            .clone()
            .ok_or_else(|| Error::InvalidInput("kv view of an empty layer".into()))
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        if let Some(b) = self.buf.as_mut() {
            b.len = b.len.min(len);
            return Ok(());
        }
        if let Some((k, v)) = self.kv.take() {
            let [h, n, d] = k.dims();
            if len >= n {
                self.kv = Some((k, v));
            } else if len > 0 {
                self.kv = Some((k.slice([0..h, 0..len, 0..d]), v.slice([0..h, 0..len, 0..d])));
            }
        }
        Ok(())
    }

    fn append_with(
        &mut self,
        n: usize,
        store: &mut dyn FnMut(KvTarget) -> Result<Option<(Tensor<4>, Tensor<4>)>>,
    ) -> Result<bool> {
        let Some((h, d, len, device)) = self
            .buf
            .as_ref()
            .filter(|b| b.len > 0 && self.kv.is_none())
            .map(|b| (b.k.dims()[1], b.k.dims()[3], b.len, b.k.device()))
        else {
            return Ok(false);
        };
        if n == 0 || !matches!(self.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Ok(false);
        }
        self.grow(h, d, len + n, &device);
        let Some(b) = self.buf.as_mut() else {
            return Err(Error::Internal("kv buffer missing after growth".into()));
        };
        let target = KvTarget {
            k_pool: b.k.clone(),
            v_pool: b.v.clone(),
            page: 0,
            row: len,
            dtype: self.dtype,
            table: None,
        };
        match store(target)? {
            Some((kp, vp)) => {
                b.k = kp;
                b.v = vp;
                b.len = len + n;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn reserve(&mut self, n: usize) -> Result<bool> {
        let Some(b) = self.buf.as_ref().filter(|_| self.kv.is_none()) else {
            return Ok(false);
        };
        let [_, h, _, d] = b.k.dims();
        let device = b.k.device();
        let need = b.len + n;
        self.grow(h, d, need, &device);
        Ok(true)
    }

    fn commit_replayed(&mut self, n: usize) -> Result<()> {
        match self.buf.as_mut() {
            Some(b) if b.len + n <= b.cap() => {
                b.len += n;
                Ok(())
            }
            _ => Err(Error::Internal(format!(
                "kv: {n} replayed token(s) without reserved room"
            ))),
        }
    }

    fn rewind(&mut self, len: usize) -> Result<()> {
        match self.buf.as_mut() {
            Some(b) => {
                b.len = b.len.min(len);
                Ok(())
            }
            None => Err(Error::Unsupported(
                "kv: rewind of the concatenating storage".into(),
            )),
        }
    }

    fn pages(&self) -> Option<PagedView> {
        let b = self.buf.as_ref().filter(|b| b.len > 0)?;
        Some(PagedView {
            page_tokens: b.cap(),
            len: b.len,
            block_table: vec![0],
            k_pool: b.k.clone(),
            v_pool: b.v.clone(),
            device_table: None,
        })
    }
}

/// R03-free: a layer's device buffers are freed under the capture lock
/// (`konyok_ops::graph::capture_guard`): a free on another thread while a model's capture window is
/// open (between its prepared runs and the capture) can make the memory pool release the pages
/// the capture was to reuse ("no page may be added", the R03-why soak's `alloc_in_window`).
impl Drop for ContiguousKv {
    fn drop(&mut self) {
        let device = match (&self.buf, &self.kv) {
            (Some(b), _) => b.k.device(),
            (None, Some((k, _))) => k.device(),
            (None, None) => return,
        };
        let _g = konyok_ops::graph::capture_guard(&device);
        self.buf = None;
        self.kv = None;
    }
}

/// The rows of one [`ContiguousRows`].
#[derive(Debug)]
enum RowsStore {
    HostF32(Vec<f32>),
    HostU32(Vec<u32>),
    /// `[1, capacity, width]`, the first `len` rows valid; `None` before the first append (the
    /// device is not known yet).
    Device {
        buffer: Option<Box<Tensor<3>>>,
        len: usize,
    },
}

/// One slot of positional rows: a host vector, or a device buffer of doubling capacity that is
/// offered as a single page ([`RowsLayer::pages`]).
#[derive(Debug)]
pub struct ContiguousRows {
    width: usize,
    elem: DType,
    place: RowsPlace,
    store: RowsStore,
}

impl ContiguousRows {
    /// Empty rows of `width` values of `elem` kept in `place`.
    pub fn new(width: usize, elem: DType, place: RowsPlace) -> Self {
        let store = match (place, elem) {
            (RowsPlace::Device, _) => RowsStore::Device {
                buffer: None,
                len: 0,
            },
            (RowsPlace::Host, DType::U32) => RowsStore::HostU32(Vec::new()),
            (RowsPlace::Host, _) => RowsStore::HostF32(Vec::new()),
        };
        ContiguousRows {
            width,
            elem,
            place,
            store,
        }
    }

    /// `held` with room for `need` rows (doubling from 256; the first `len` rows copied over).
    fn grown(
        &self,
        held: Option<Tensor<3>>,
        len: usize,
        need: usize,
        device: &Device,
    ) -> Tensor<3> {
        let capacity = held.as_ref().map_or(0, |buffer| buffer.dims()[1]);
        if let Some(buffer) = held.as_ref().filter(|_| capacity >= need) {
            return buffer.clone();
        }
        let capacity = (capacity * 2).max(need).next_multiple_of(256);
        let grown = zero_pool([1, capacity, self.width], self.elem, device);
        match held {
            Some(buffer) if len > 0 => {
                let stored = [0..1, 0..len, 0..self.width];
                grown.slice_assign(stored.clone(), buffer.slice(stored))
            }
            _ => grown,
        }
    }
}

impl RowsLayer for ContiguousRows {
    fn len(&self) -> usize {
        match &self.store {
            RowsStore::HostF32(values) => values.len() / self.width,
            RowsStore::HostU32(values) => values.len() / self.width,
            RowsStore::Device { len, .. } => *len,
        }
    }

    fn shape(&self) -> (usize, DType) {
        (self.width, self.elem)
    }

    fn append(&mut self, rows: RowsData) -> Result<()> {
        let count = rows_count(&rows, self.width, self.elem, self.place)?;
        match (&mut self.store, rows) {
            (RowsStore::HostF32(held), RowsData::HostF32(values)) => held.extend(values),
            (RowsStore::HostU32(held), RowsData::HostU32(values)) => held.extend(values),
            (RowsStore::Device { buffer, len }, RowsData::Device(rows)) if count > 0 => {
                let (held, len) = (buffer.take().map(|held| *held), *len);
                let rows = round_to_storage(*rows, self.elem)?;
                let buffer = self.grown(held, len, len + count, &rows.device());
                let rows = rows.unsqueeze_dim::<3>(0).cast(buffer.dtype());
                let target = [0..1, len..len + count, 0..self.width];
                self.store = RowsStore::Device {
                    buffer: Some(Box::new(buffer.slice_assign(target, rows))),
                    len: len + count,
                };
            }
            _ => {}
        }
        Ok(())
    }

    fn view(&self, range: Range<usize>) -> Result<RowsData> {
        check_range(&range, self.len())?;
        let values = range.start * self.width..range.end * self.width;
        match &self.store {
            RowsStore::HostF32(held) => Ok(RowsData::HostF32(held[values].to_vec())),
            RowsStore::HostU32(held) => Ok(RowsData::HostU32(held[values].to_vec())),
            RowsStore::Device {
                buffer: Some(buffer),
                ..
            } if !range.is_empty() => Ok(RowsData::Device(Box::new(
                buffer
                    .as_ref()
                    .clone()
                    .slice([0..1, range.clone(), 0..self.width])
                    .reshape([range.len(), self.width])
                    .cast(burn::tensor::DType::F32),
            ))),
            RowsStore::Device { .. } => Err(Error::InvalidInput("a device view of no rows".into())),
        }
    }

    fn pages(&self) -> Option<RowsView> {
        let RowsStore::Device {
            buffer: Some(buffer),
            len,
        } = &self.store
        else {
            return None;
        };
        Some(RowsView {
            page_tokens: buffer.dims()[1],
            len: *len,
            block_table: vec![0],
            pool: buffer.as_ref().clone(),
        })
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        let values = len.saturating_mul(self.width);
        match &mut self.store {
            RowsStore::HostF32(held) => held.truncate(values),
            RowsStore::HostU32(held) => held.truncate(values),
            RowsStore::Device { len: held, .. } => *held = len.min(*held),
        }
        Ok(())
    }

    fn rewind(&mut self, len: usize) -> Result<()> {
        self.truncate(len)
    }
}

/// The device buffer is freed under the capture lock (see `ContiguousKv`'s `Drop`).
impl Drop for ContiguousRows {
    fn drop(&mut self) {
        let RowsStore::Device { buffer, .. } = &mut self.store else {
            return;
        };
        if let Some(buffer) = buffer.take() {
            let _guard = konyok_ops::graph::capture_guard(&buffer.device());
            drop(buffer);
        }
    }
}

/// One recurrent-state layer.
#[derive(Debug, Default)]
pub struct ContiguousState {
    state: Option<(Tensor<2>, Tensor<3>)>,
}

/// R03-free: the state buffers are freed under the capture lock (see `ContiguousKv`'s `Drop`).
impl Drop for ContiguousState {
    fn drop(&mut self) {
        let Some((conv, _)) = &self.state else {
            return;
        };
        let device = conv.device();
        let _g = konyok_ops::graph::capture_guard(&device);
        self.state = None;
    }
}

impl StateLayer for ContiguousState {
    fn get(&self) -> Result<Option<(Tensor<2>, Tensor<3>)>> {
        Ok(self.state.clone())
    }

    fn set(&mut self, conv: Tensor<2>, ssm: Tensor<3>) -> Result<()> {
        self.state = Some((conv, ssm));
        Ok(())
    }
}

#[derive(Debug)]
enum Layer {
    Kv(ContiguousKv),
    Rows(ContiguousRows),
    State(ContiguousState),
    None,
}

/// A whole sequence.
#[derive(Debug)]
pub struct ContiguousSequenceCache {
    layers: Vec<Layer>,
    n_past: usize,
    n_ctx: usize,
}

impl ContiguousSequenceCache {
    pub fn new(layout: &CacheLayout, n_ctx: usize) -> Self {
        let layers = layout
            .layers
            .iter()
            .map(|l| match l {
                LayerCacheKind::Kv { dtype, .. } => {
                    Layer::Kv(ContiguousKv::with_max_tokens(*dtype, n_ctx))
                }
                LayerCacheKind::Rows { width, elem, place } => {
                    Layer::Rows(ContiguousRows::new(*width, *elem, *place))
                }
                LayerCacheKind::Recurrent { .. } => Layer::State(ContiguousState::default()),
                LayerCacheKind::None => Layer::None,
            })
            .collect();
        ContiguousSequenceCache {
            layers,
            n_past: 0,
            n_ctx,
        }
    }
}

impl SequenceCache for ContiguousSequenceCache {
    fn n_past(&self) -> usize {
        self.n_past
    }

    fn kv(&mut self, layer: usize) -> Result<&mut dyn KvLayer> {
        match self.layers.get_mut(layer) {
            Some(Layer::Kv(kv)) => Ok(kv),
            _ => Err(Error::Internal(format!("layer {layer} has no KV cache"))),
        }
    }

    fn state(&mut self, layer: usize) -> Result<&mut dyn StateLayer> {
        match self.layers.get_mut(layer) {
            Some(Layer::State(s)) => Ok(s),
            _ => Err(Error::Internal(format!(
                "layer {layer} has no recurrent state"
            ))),
        }
    }

    fn rows(&mut self, slot: usize) -> Result<&mut dyn RowsLayer> {
        let Some(Layer::Rows(rows)) = self.layers.get_mut(slot) else {
            return Err(no_rows(slot));
        };
        Ok(rows)
    }

    fn recurrent_slots(&self) -> Option<Vec<usize>> {
        Some(slots_where(&self.layers, |layer| {
            matches!(layer, Layer::State(_))
        }))
    }

    fn advance(&mut self, n: usize) -> Result<()> {
        let next = self.n_past + n;
        if next > self.n_ctx {
            return Err(Error::InvalidInput(format!(
                "context overflow: {next} > n_ctx {}",
                self.n_ctx
            )));
        }
        self.n_past = next;
        Ok(())
    }

    fn truncate(&mut self, n_past: usize) -> Result<()> {
        if n_past > self.n_past {
            return Err(Error::InvalidInput(format!(
                "rewind to {n_past} of a sequence at {}",
                self.n_past
            )));
        }
        for l in &mut self.layers {
            match l {
                Layer::Kv(kv) => kv.truncate(n_past)?,
                Layer::Rows(rows) => rows.truncate(n_past)?,
                Layer::State(_) | Layer::None => {}
            }
        }
        self.n_past = n_past;
        Ok(())
    }

    fn rewind(&mut self, n_past: usize) -> Result<()> {
        for l in &mut self.layers {
            match l {
                Layer::Kv(kv) => kv.rewind(n_past)?,
                Layer::Rows(rows) => rows.rewind(n_past)?,
                Layer::State(_) | Layer::None => {}
            }
        }
        self.n_past = self.n_past.min(n_past);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn kv_grows_rounds_and_state_roundtrips() {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let layout = CacheLayout::sequential(vec![
            LayerCacheKind::Recurrent {
                conv_elems: 4,
                state_elems: 4,
            },
            LayerCacheKind::Kv {
                n_head_kv: 1,
                head_dim: 2,
                dtype: DType::F16,
                rotation: None,
            },
        ]);
        let mut c = ContiguousSequenceCache::new(&layout, 8);
        let t = |n: usize| {
            Tensor::<3>::from_data(TensorData::new(vec![0.1f32; 2 * n], [1, n, 2]), &dev)
        };
        c.kv(1).unwrap().append(t(3), t(3)).unwrap();
        c.kv(1).unwrap().append(t(1), t(1)).unwrap();
        assert_eq!(c.kv(1).unwrap().len(), 4);
        let (k, _) = c.kv(1).unwrap().view().unwrap();
        let k = k.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(k[0], half::f16::from_f32(0.1).to_f32());
        let wrong = Tensor::<3>::from_data(TensorData::new(vec![0.0f32; 3], [1, 1, 3]), &dev);
        assert!(c.kv(1).unwrap().append(wrong.clone(), wrong).is_err());
        assert!(c.kv(0).is_err());
        assert!(c.state(0).unwrap().get().unwrap().is_none());
        c.advance(4).unwrap();
        assert!(c.advance(5).is_err());
    }
}
