// SPDX-License-Identifier: Apache-2.0

//! Task R03 (S): the entry and the cache bookkeeping ← `graph.rs:134–179` (`forward`) and
//! `384–391` (`commit`) at `4c1df10`.

use crate::eager::lightops::OpsMode;
use crate::model::GraphModel;
use konyok_core::Result;
use konyok_graph::{
    CacheLayout, ForwardBatch, ForwardCtx, ForwardOutput, LayerCacheKind, SequenceCache,
};
use konyok_ops::graph as hg;

/// R03. `graph.rs::forward`: `Some` when the step was replayed (or recorded), `None` = run it
/// eagerly (replay off, a batch the runner does not drive, a device that cannot record, or the
/// runner off). A device records when it is a CUDA device (CUDA graphs) or a wgpu device (the
/// software graph of the vendored `cubecl-wgpu`).
pub fn forward(
    m: &GraphModel,
    batch: &ForwardBatch,
    caches: &mut [&mut dyn SequenceCache],
    ctx: &mut ForwardCtx<'_>,
) -> Result<Option<ForwardOutput>> {
    if !super::on(&m.device) || !hg::mode() || !commits(&m.layout) {
        return Ok(None);
    }
    let ([s], [_]) = (batch.seqs.as_slice(), &*caches) else {
        return Ok(None);
    };
    if s.tokens.len() != 1
        || s.adapter.is_some()
        || ctx.tap.is_some()
        || ctx.schedule.id() != "sequential"
        || m.ops.mode != OpsMode::Tensor
        || !(hg::is_cuda(&m.device) || hg::is_wgpu(&m.device))
        || !konyok_ops::step::enabled()
    {
        return Ok(None);
    }
    let mut r = m
        .replay
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if r.off {
        return Ok(None);
    }
    if !super::allowed(&m.info.arch) {
        if !r.unlisted_noted {
            r.unlisted_noted = true;
            eprintln!(
                "konyok: info: decode graph replay off for model={}: arch not on the verified list ({:?}), eager decode",
                m.info.arch,
                super::VERIFIED
            );
        }
        return Ok(None);
    }
    if s.pos0 != caches[0].n_past() || s.pos0 == 0 {
        return Ok(None);
    }
    let out = super::step::step(m, &mut r, batch, caches, ctx);
    hg::set_persistent(false);
    konyok_ops::step::end();
    match out {
        Ok(v) => Ok(v),
        Err(e) => {
            let reason = hg::refusal_reason(&e);
            *r.refused.entry(reason).or_default() += 1;
            eprintln!(
                "konyok: warning: decode graph off for this model: model={} reason={reason} pos={} thread={}: {}",
                m.info.arch,
                s.pos0,
                hg::thread_label(),
                hg::refusal_detail(&e)
            );
            r.off = true;
            r.rec = None;
            Err(e)
        }
    }
}

/// Whether [`commit`] can do the bookkeeping of a replayed step for every slot of `layout`: a rows
/// slot takes values its kernel makes per step, which a replayed launch does not append.
pub(super) fn commits(layout: &CacheLayout) -> bool {
    !layout
        .layers
        .iter()
        .any(|kind| matches!(kind, LayerCacheKind::Rows { .. }))
}

/// `graph.rs::commit`: the bookkeeping of a replayed step: one token in every KV layer, one
/// position further.
pub(super) fn commit(m: &GraphModel, caches: &mut [&mut dyn SequenceCache]) -> Result<()> {
    for (slot, k) in m.layout.layers.iter().enumerate() {
        if let LayerCacheKind::Kv { .. } = k {
            caches[0].kv(slot)?.commit_replayed(1)?;
        }
    }
    caches[0].advance(1)
}
