// SPDX-License-Identifier: Apache-2.0

//! Task S-q-10 (S, T-S;  §3.6, open question Q2 answered with the default: in
//! M3, as a host job after `route`): the q family's SSD expert streaming (qwen4-small, the friend
//! build) at the plan's seams. Sources: `Engine::start_streaming` (`@m 2294–2479`), the sync
//! points `sync_decode`, `sync_prefill`, `encode_sync`, `stream_check` (`@m 2616–2857`) and the
//! optimistic decode of `forward_chunk_mode`, `layer_state`, `restore_backup` (`@m 4760–4962`) of
//! `plugins/konyok-model-qwen4exp/src/metal/mod.rs`.
//!
//! The engine's sync point (signal an event after routing, a handler thread makes the selected
//! experts resident and fills the layer's pointer table, the GPU waits or the command buffer is
//! held) becomes a host island ([`konyok_ir::kernel::Encoder::host`]: commit, run, continue) after
//! the layer's `route`: [`sync_decode`] (the routed ids of the call's rows, `act.ids`) and
//! [`sync_prefill`] (the expert buckets, `act.tab`). The job reads the ids through
//! [`konyok_ir::kernel::HostIo`] and calls the cache, `q_stream::resident` (F-q-26, the file move of
//! `q:metal/stream.rs`), which writes the layer's pointer table [`StreamW::ptab`]; the `_ep`
//! kernel variants read the experts through it (F-q-16 / F-q-18 take `c.l.stream`'s table in
//! place of the banks, as the engine takes `ep`).
//!
//! Not in M3 (Q2: M7 generalises streaming): pre-gating (`router_route_pre`), the held command
//! buffers, the optimistic forward with its backup / partial rerun (`backup` dispatches,
//! `layer_state`, `restore_backup`) and the lossy skip mode. A plan streams a layer only when the
//! load asks for a memory budget (`Knobs::mem_budget`); without one (every M3 row) every layer is
//! resident, [`StreamW::of`] is `None` and nothing here emits.
//!

use super::q::{Cx, Hp, Knobs, QEnc};
use super::q_ffn::MoeW;
use super::q_stream;
use crate::plan::cx::{B, PlanLoad};
use konyok_core::{Error, Result};

/// One streamed layer: its pointer table `[n_expert] {gate, up, down, pad}` of device addresses
/// (`stream::EP_BYTES` each) and whether the layer is pinned resident (no sync point).
#[derive(Clone, Debug)]
pub(crate) struct StreamW {
    pub ptab: B,
    pub pinned: bool,
    pub layer: usize,
}

impl StreamW {
    /// `start_streaming` for layer `il`: `None` unless the load has a memory budget (the banks are
    /// then mapped, not streamed). F-q-26b (after F-q-26a): `@m 2294–2479` of
    /// `q:metal/mod.rs` (`Engine::start_streaming`) for one layer: the expert sources of layer
    /// `il` (`ExpertSrc` per bank: file, offset, stride, from `ld`'s weight places), the cache built
    /// once per load (keep it in the load's state; `StreamOpts::from_env(budget)` sizing), its
    /// pointer table as `ptab` (a shared scratch of `n_expert * q_stream::EP_BYTES`), `pinned`
    /// from `pin_layers`. Accept: O-runbook of the F-q-26b plan row.
    pub fn of(ld: &mut PlanLoad, hp: &Hp, il: usize) -> Result<Option<StreamW>> {
        if Knobs::of(ld).mem_budget.is_none() || hp.n_expert == 0 {
            return Ok(None);
        }
        let _ = il;
        Err(Error::not_yet("F-q-26b"))
    }
}

/// The host island that makes the experts resident which `need` reads in the first `count` words of
/// `from`, and fills the layer's pointer table.
fn island<T: 'static>(
    e: &mut QEnc<'_>,
    stream: &StreamW,
    from: &B,
    count: usize,
    word: fn([u8; 4]) -> T,
    need: fn(Vec<T>) -> q_stream::Need,
) -> Result<()> {
    let (from, table, layer) = (from.0, stream.ptab.0, stream.layer);
    e.host(Box::new(move |io| {
        let words = io.bytes(from)[..count * 4].as_chunks().0;
        let need = need(words.iter().map(|&b| word(b)).collect());
        q_stream::resident(layer, &need, io.bytes(table))
    }))
}

/// `sync_decode`: after layer `il`'s routing of `nt` rows, the selected experts (`act.ids`,
/// `nt * n_used` i32) made resident and the layer's table filled, as a host island. Nothing for a
/// resident or pinned layer.
pub(crate) fn sync_decode(c: &mut Cx<MoeW>, e: &mut QEnc<'_>) -> Result<()> {
    let Some(st) = c.l.stream.clone().filter(|s| !s.pinned) else {
        return Ok(());
    };
    let count = c.st.nt * c.hp.n_used;
    let word = i32::from_le_bytes;
    island(e, &st, &c.a.ids, count, word, q_stream::Need::Ids)
}

/// `sync_prefill`: every expert with rows in this chunk (the bucket table `act.tab`, `3 n_expert`
/// u32 after `moe_map`) made resident, as a host island. Called by F-q-18 where the engine calls
/// `self.sync_prefill(e, il, nt)`; `Some(table)` replaces the banks (`ep`).
#[allow(dead_code)]
pub(crate) fn sync_prefill(c: &mut Cx<MoeW>, e: &mut QEnc<'_>) -> Result<Option<B>> {
    let Some(st) = c.l.stream.clone() else {
        return Ok(None);
    };
    if st.pinned {
        return Ok(Some(st.ptab));
    }
    let word = u32::from_le_bytes;
    island(e, &st, &c.a.tab, c.hp.n_expert, word, q_stream::Need::Tab)?;
    Ok(Some(st.ptab))
}

/// The layer's pointer table for the `_ep` kernels (F-q-16: `ep`), `None` when resident.
pub(crate) fn ep(c: &Cx<MoeW>) -> Option<B> {
    c.l.stream.as_ref().map(|s| s.ptab.clone())
}
