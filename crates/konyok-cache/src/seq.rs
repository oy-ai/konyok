// SPDX-License-Identifier: Apache-2.0

//! One sequence's cache over the paged store: paged K/V and rows slots, recurrent-state slots,
//! on-device state checkpoints, and the snapshot / rollback the scheduler uses to undo a failed step.
//!
//! **Recurrent state** (GDN) is a fixed-size `(conv window, ssm state)` pair per slot. Checkpoints
//! are on-device snapshots: burn tensors are immutable values and the GDN kernels return new state
//! tensors instead of writing their inputs (konyok-gdn's `GdnCheckpoint` contract), so keeping a clone
//! of the handles is an exact snapshot at no copy and no host round-trip. Its memory becomes real
//! as soon as the live state moves on, which is why every checkpoint reserves its full size
//! ([`StateCheckpoint::bytes`]) when it is taken.

use crate::memory::{Hold, MemoryReservation};
use crate::paged::{PageRun, PagedKvLayer, PagedKvStore, PagedRows, no_rows, slots_where};
use burn::tensor::Tensor;
use konyok_core::{Bytes, Error, Result};
use konyok_graph::cache::{
    CacheLayout, KvLayer, LayerCacheKind, RowsLayer, SequenceCache, StateLayer,
};
use std::fmt;

/// One recurrent-state slot of one sequence.
#[derive(Debug, Clone)]
pub struct StateSlot {
    conv_elems: usize,
    state_elems: usize,
    value: Option<(Tensor<2>, Tensor<3>)>,
}

impl StateSlot {
    pub fn new(conv_elems: usize, state_elems: usize) -> StateSlot {
        StateSlot {
            conv_elems,
            state_elems,
            value: None,
        }
    }

    /// f32 bytes of one stored state.
    pub fn bytes(&self) -> Bytes {
        Bytes(((self.conv_elems + self.state_elems) * 4) as u64)
    }
}

impl StateLayer for StateSlot {
    fn get(&self) -> Result<Option<(Tensor<2>, Tensor<3>)>> {
        Ok(self.value.clone())
    }

    /// The element counts must be the layout's `conv_elems` / `state_elems` (one sequence's state).
    fn set(&mut self, conv: Tensor<2>, ssm: Tensor<3>) -> Result<()> {
        let (c, s) = (conv.shape().num_elements(), ssm.shape().num_elements());
        if c != self.conv_elems || s != self.state_elems {
            return Err(Error::InvalidInput(format!(
                "recurrent state: conv {:?} / ssm {:?} for a slot of {} + {} elements",
                conv.dims(),
                ssm.dims(),
                self.conv_elems,
                self.state_elems
            )));
        }
        self.value = Some((conv, ssm));
        Ok(())
    }
}

#[allow(clippy::large_enum_variant)]
enum Slot {
    Kv(PagedKvLayer),
    Rows(PagedRows),
    State(Box<StateSlot>),
    None,
}

impl Slot {
    /// The pages of a positional slot (K/V or rows).
    fn run(&self) -> Option<&PageRun> {
        match self {
            Slot::Kv(layer) => Some(layer.run()),
            Slot::Rows(rows) => Some(rows.run()),
            Slot::State(_) | Slot::None => None,
        }
    }

    /// Cut a positional slot to `len`, releasing the pages past it.
    fn cut(&mut self, len: usize) -> Result<()> {
        match self {
            Slot::Kv(layer) => KvLayer::truncate(layer, len),
            Slot::Rows(rows) => rows.truncate(len),
            Slot::State(_) | Slot::None => Ok(()),
        }
    }
}

/// The exact recurrent state of a sequence after `pos` tokens (every recurrent slot), on device.
pub struct StateCheckpoint {
    pos: usize,
    states: Vec<Option<(Tensor<2>, Tensor<3>)>>,
    bytes: Bytes,
    _hold: Option<Hold>,
}

impl fmt::Debug for StateCheckpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateCheckpoint")
            .field("pos", &self.pos)
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl StateCheckpoint {
    /// Tokens consumed when it was taken.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Bytes it pins (reserved when taken).
    pub fn bytes(&self) -> Bytes {
        self.bytes
    }
}

/// What a failed step must undo: K/V and rows lengths, state handles, `n_past`.
#[derive(Debug, Clone)]
pub struct CacheSnapshot {
    n_past: usize,
    lens: Vec<usize>,
    states: Vec<Option<(Tensor<2>, Tensor<3>)>>,
}

/// A sequence cache over a [`PagedKvStore`].
pub struct PagedSequenceCache {
    store: PagedKvStore,
    slots: Vec<Slot>,
    n_past: usize,
    n_ctx: usize,
}

impl fmt::Debug for PagedSequenceCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PagedSequenceCache")
            .field("n_past", &self.n_past)
            .field("n_ctx", &self.n_ctx)
            .field("slots", &self.slots.len())
            .finish()
    }
}

impl PagedSequenceCache {
    /// An empty sequence of at most `n_ctx` tokens. `layout` must be the one `store` was built
    /// for.
    pub fn new(store: &PagedKvStore, layout: &CacheLayout, n_ctx: usize) -> Result<Self> {
        if store.kinds() != layout.layers.as_slice() {
            return Err(Error::Internal(
                "paged sequence cache: layout differs from the store's".into(),
            ));
        }
        let slots = layout
            .layers
            .iter()
            .enumerate()
            .map(|(i, k)| {
                Ok(match k {
                    LayerCacheKind::Kv { .. } => Slot::Kv(store.layer(i)?),
                    LayerCacheKind::Rows { .. } => Slot::Rows(store.rows(i)?),
                    LayerCacheKind::Recurrent {
                        conv_elems,
                        state_elems,
                    } => Slot::State(Box::new(StateSlot::new(*conv_elems, *state_elems))),
                    LayerCacheKind::None => Slot::None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(PagedSequenceCache {
            store: store.clone(),
            slots,
            n_past: 0,
            n_ctx,
        })
    }

    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    pub fn store(&self) -> &PagedKvStore {
        &self.store
    }

    /// Whether any slot holds recurrent state (prompt-cache restores then need a checkpoint).
    pub fn has_recurrent(&self) -> bool {
        self.slots.iter().any(|s| matches!(s, Slot::State(_)))
    }

    /// Whether any slot holds KV.
    pub fn has_kv(&self) -> bool {
        self.slots.iter().any(|s| matches!(s, Slot::Kv(_)))
    }

    /// Fresh pages each K/V and rows slot needs to append `n_new` tokens: `(slot, pages)`.
    pub fn pages_needed(&self, n_new: usize) -> Vec<(usize, usize)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| Some((i, s.run()?.pages_needed(n_new))))
            .collect()
    }

    /// The KV layer of `slot`, if it is one.
    pub fn kv_layer(&self, slot: usize) -> Option<&PagedKvLayer> {
        match self.slots.get(slot) {
            Some(Slot::Kv(l)) => Some(l),
            _ => None,
        }
    }

    /// Bytes one checkpoint of this sequence takes.
    pub fn checkpoint_bytes(&self) -> Bytes {
        self.slots.iter().fold(Bytes::ZERO, |a, s| match s {
            Slot::State(st) => a.saturating_add(st.bytes()),
            _ => a,
        })
    }

    /// Snapshot the recurrent state now (at `n_past`), reserving its size through `mem` as
    /// `owner`. `Err(OutOfMemory)` when the reservation is refused.
    pub fn checkpoint(&self, mem: &dyn MemoryReservation, owner: &str) -> Result<StateCheckpoint> {
        let bytes = self.checkpoint_bytes();
        let hold = mem.reserve(owner, bytes)?;
        Ok(StateCheckpoint {
            pos: self.n_past,
            states: self.state_handles(),
            bytes,
            _hold: Some(hold),
        })
    }

    fn state_handles(&self) -> Vec<Option<(Tensor<2>, Tensor<3>)>> {
        self.slots
            .iter()
            .map(|s| match s {
                Slot::State(st) => st.value.clone(),
                _ => None,
            })
            .collect()
    }

    pub fn snapshot(&self) -> CacheSnapshot {
        CacheSnapshot {
            n_past: self.n_past,
            lens: self
                .slots
                .iter()
                .map(|slot| slot.run().map_or(0, PageRun::len))
                .collect(),
            states: self.state_handles(),
        }
    }

    /// Undo everything since `snap` (K/V and rows appended after it are dropped, state handles
    /// restored).
    pub fn rollback(&mut self, snap: &CacheSnapshot) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let len = snap.lens.get(i).copied().unwrap_or(0);
            match slot {
                Slot::Kv(l) => l.truncate(len),
                Slot::Rows(rows) => rows.cut(len),
                Slot::State(st) => st.value = snap.states.get(i).cloned().flatten(),
                Slot::None => {}
            }
        }
        self.n_past = snap.n_past;
    }

    /// Share the first `len` tokens of every K/V and rows slot (prompt-cache insert): one handle
    /// per slot, `None` for slots without pages.
    pub fn share_kv(&self, len: usize) -> Result<Vec<Option<PageRun>>> {
        if len > self.n_past {
            return Err(Error::Internal(format!(
                "share {len} tokens of a sequence at {}",
                self.n_past
            )));
        }
        self.slots
            .iter()
            .map(|slot| slot.run().map(|run| run.share(len)).transpose())
            .collect()
    }

    /// A new sequence at position `pos` whose K/V and rows share the first `pos` tokens of `kv`
    /// ([`share_kv`](Self::share_kv)) and whose recurrent state is `checkpoint`'s (which must be at `pos`). A model without recurrent
    /// layers passes `None`.
    pub fn restore(
        store: &PagedKvStore,
        layout: &CacheLayout,
        n_ctx: usize,
        kv: &[Option<PageRun>],
        checkpoint: Option<&StateCheckpoint>,
        pos: usize,
    ) -> Result<PagedSequenceCache> {
        let mut c = PagedSequenceCache::new(store, layout, n_ctx)?;
        if pos > n_ctx {
            return Err(Error::Internal(format!("restore at {pos} > n_ctx {n_ctx}")));
        }
        if c.has_recurrent() {
            match checkpoint {
                Some(ck) if ck.pos == pos && ck.states.len() == c.slots.len() => {}
                _ => {
                    return Err(Error::Internal(format!(
                        "restore at {pos} needs a recurrent checkpoint at exactly {pos}"
                    )));
                }
            }
        }
        let shared = |i: usize| {
            let src = kv
                .get(i)
                .and_then(Option::as_ref)
                .ok_or_else(|| Error::Internal(format!("restore: no pages for cache slot {i}")))?;
            if !src.belongs_to(store) || src.slot() != i || src.len() < pos {
                return Err(Error::Internal(format!(
                    "restore: cache slot {i} holds {} tokens of another store or slot, or fewer than {pos}",
                    src.len()
                )));
            }
            src.share(pos)
        };
        for (i, slot) in c.slots.iter_mut().enumerate() {
            match slot {
                Slot::Kv(l) => l.adopt(shared(i)?),
                Slot::Rows(rows) => rows.adopt(shared(i)?),
                Slot::State(st) => {
                    st.value = checkpoint.and_then(|ck| ck.states.get(i).cloned().flatten());
                }
                Slot::None => {}
            }
        }
        c.n_past = pos;
        Ok(c)
    }
}

impl SequenceCache for PagedSequenceCache {
    fn n_past(&self) -> usize {
        self.n_past
    }

    fn kv(&mut self, layer: usize) -> Result<&mut dyn KvLayer> {
        match self.slots.get_mut(layer) {
            Some(Slot::Kv(kv)) => Ok(kv),
            _ => Err(Error::Internal(format!("cache slot {layer} has no KV"))),
        }
    }

    fn state(&mut self, layer: usize) -> Result<&mut dyn StateLayer> {
        match self.slots.get_mut(layer) {
            Some(Slot::State(s)) => Ok(s.as_mut()),
            _ => Err(Error::Internal(format!(
                "cache slot {layer} has no recurrent state"
            ))),
        }
    }

    fn rows(&mut self, slot: usize) -> Result<&mut dyn RowsLayer> {
        match self.slots.get_mut(slot) {
            Some(Slot::Rows(rows)) => Ok(rows),
            _ => Err(no_rows(slot)),
        }
    }

    fn recurrent_slots(&self) -> Option<Vec<usize>> {
        Some(slots_where(&self.slots, |slot| {
            matches!(slot, Slot::State(_))
        }))
    }

    fn advance(&mut self, n: usize) -> Result<()> {
        let next = self
            .n_past
            .checked_add(n)
            .filter(|&x| x <= self.n_ctx)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "context overflow: {} + {n} > n_ctx {}",
                    self.n_past, self.n_ctx
                ))
            })?;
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
        for slot in &mut self.slots {
            slot.cut(n_past)?;
        }
        self.n_past = n_past;
        Ok(())
    }

    fn rewind(&mut self, n_past: usize) -> Result<()> {
        for slot in &mut self.slots {
            match slot {
                Slot::Kv(layer) => layer.rewind(n_past)?,
                Slot::Rows(rows) => rows.rewind(n_past)?,
                Slot::State(_) | Slot::None => {}
            }
        }
        self.n_past = self.n_past.min(n_past);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Budget, Unlimited};
    use crate::paged::PagedConfig;
    use burn::tensor::{Device, TensorData};
    use konyok_core::DType;

    fn dev() -> Device {
        konyok_backend::open(&"flex".parse().unwrap()).unwrap()
    }

    fn layout() -> CacheLayout {
        CacheLayout::sequential(vec![
            LayerCacheKind::Kv {
                n_head_kv: 1,
                head_dim: 2,
                dtype: DType::F16,
                rotation: None,
            },
            LayerCacheKind::Recurrent {
                conv_elems: 2,
                state_elems: 4,
            },
        ])
    }

    fn kv(n: usize, x: f32, d: &Device) -> Tensor<3> {
        Tensor::from_data(TensorData::new(vec![x; 2 * n], [1, n, 2]), d)
    }

    fn state(x: f32, d: &Device) -> (Tensor<2>, Tensor<3>) {
        (
            Tensor::from_data(TensorData::new(vec![x; 2], [1, 2]), d),
            Tensor::from_data(TensorData::new(vec![x; 4], [1, 2, 2]), d),
        )
    }

    #[test]
    fn snapshot_rollback_checkpoint_restore() {
        let d = dev();
        let store = PagedKvStore::new(
            &layout(),
            PagedConfig {
                page_tokens: 4,
                n_pages: 8,
            },
            &d,
            &Unlimited,
            "t",
        )
        .unwrap();
        let mut c = PagedSequenceCache::new(&store, &layout(), 16).unwrap();
        assert!(c.has_recurrent() && c.has_kv());
        c.kv(0)
            .unwrap()
            .append(kv(5, 1.0, &d), kv(5, 1.0, &d))
            .unwrap();
        let (a, b) = state(1.0, &d);
        c.state(1).unwrap().set(a, b).unwrap();
        c.advance(5).unwrap();
        let budget = Budget::new(Bytes(24));
        let ck = c.checkpoint(&budget, "t/pc").unwrap();
        assert_eq!(
            (ck.pos(), ck.bytes(), budget.used()),
            (5, Bytes(24), Bytes(24))
        );
        assert!(c.checkpoint(&budget, "t/pc").is_err());
        let snap = c.snapshot();
        c.kv(0)
            .unwrap()
            .append(kv(4, 2.0, &d), kv(4, 2.0, &d))
            .unwrap();
        let (a, b) = state(2.0, &d);
        c.state(1).unwrap().set(a, b).unwrap();
        c.advance(4).unwrap();
        c.rollback(&snap);
        assert_eq!(c.n_past(), 5);
        assert_eq!(c.kv(0).unwrap().len(), 5);
        let st = c.state(1).unwrap().get().unwrap().unwrap().0;
        assert_eq!(st.into_data().try_to_vec::<f32>().unwrap(), vec![1.0, 1.0]);
        let bad = Tensor::<2>::from_data(TensorData::new(vec![0.0f32; 3], [1, 3]), &d);
        assert!(c.state(1).unwrap().set(bad, state(0.0, &d).1).is_err());
        let shared = c.share_kv(5).unwrap();
        let mut r =
            PagedSequenceCache::restore(&store, &layout(), 16, &shared, Some(&ck), 5).unwrap();
        assert_eq!(r.n_past(), 5);
        assert_eq!(
            r.kv(0)
                .unwrap()
                .view()
                .unwrap()
                .0
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![1.0; 10]
        );
        assert!(PagedSequenceCache::restore(&store, &layout(), 16, &shared, Some(&ck), 4).is_err());
        assert!(PagedSequenceCache::restore(&store, &layout(), 16, &shared, None, 5).is_err());
        assert!(c.advance(100).is_err());
        drop((c, r, shared));
        assert_eq!(store.min_free_pages(), 8);
        store.check_invariants().unwrap();
        drop(ck);
        assert_eq!(budget.used(), Bytes::ZERO);
    }
}
