// SPDX-License-Identifier: Apache-2.0

//! Task R02 (S): one replayed or recorded step ← `graph.rs:180–383` at `4c1df10`.
//!
//! The layers come from the graph, not from a model struct: an attention layer is a slot whose
//! cache kind is `Kv`, a recurrent one a slot whose kind is `Recurrent`
//! ([`GraphModel::layout`]); the RoPE tables are those of the graph's `rope` nodes (one per
//! distinct parameter set: `device_table` shares a table per `(params, convention, device)`);
//! the input row is the lookup of the graph's one `embed` node (`k_embed`'s
//! `konyok_graph::Embedding`), and the eager step reads it through [`GraphModel::run_staged`].
//!
//! Task R03-mt3 (S, CUDA;, after R03-mt2;: in-call fallback):
//! a refused capture costs that one step: what its window wrote in place is put back
//! ([`Saved`]), the decode scratch it wrote is dropped, and the step reruns eagerly in the same
//! call (eager bits); the runner records again later, and [`REFUSALS_BEFORE_OFF`] refusals in a
//! row turn replay off for that model (a warning). Spec: the `R03-mt3` row in `konyok-m2b.md`
//!.

use super::commit::commit;
use super::{Key, Recorded, Runner, prep_steps, trace, warmup};
use crate::model::GraphModel;
use burn::tensor::Tensor;
use konyok_attn::rope::{FreqConvention, RopeParams};
use konyok_core::{Error, Result};
use konyok_graph::{
    Embedding, ForwardBatch, ForwardCtx, ForwardOutput, LayerCacheKind, SequenceCache,
};
use konyok_ir::kernel::Prep;
use konyok_ops::graph as hg;
use std::sync::{Arc, PoisonError};

/// The prepared `konyok_graph::Embedding` of the graph's one `embed` node when `k_embed` covers it
/// alone; `None` otherwise (no replay).
fn embedding(m: &GraphModel) -> Option<Arc<Prep>> {
    let mut ids =
        m.g.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.op == "embed");
    let (Some((id, _)), None) = (ids.next(), ids.next()) else {
        return None;
    };
    let id = u32::try_from(id).ok()?;
    let preps = m.preps.lock().unwrap_or_else(PoisonError::into_inner);
    let p = preps.get(&("k_embed", id))?.clone();
    p.0.downcast_ref::<Embedding>().is_some().then_some(p)
}

/// R03-mt3: refused captures in a row before replay goes off for the model.
pub(crate) const REFUSALS_BEFORE_OFF: u32 = 3;

/// R03-mt3: room for what a capture window writes in place and outlives the step (the recurrent
/// state, the KV pools), so a refused capture can put it back: CubeCL claims every buffer a
/// refused window wrote ("The bytes were never written"); a covering write or a fresh buffer
/// carries no claim. Allocated before `graph_prepare` ([`Saved::alloc`]): an allocation between
/// `graph_prepare` and the capture changes what the recording may reuse, and the capture is
/// refused ("no page may be added"); filled right before `hg::start` by copies only
/// ([`Saved::fill`]).
#[derive(Debug)]
pub(crate) struct Saved {
    /// `(slot, conv, ssm)` per recurrent slot
    state: Vec<(usize, Tensor<2>, Tensor<3>)>,
    /// The last page of every KV slot whose pools can be copied (F32).
    kv: Vec<SavedPage>,
}

/// The page of a KV slot that holds its last tokens. A step writes its row there, or into a page
/// that holds no token yet, so nothing else in the pools needs saving.
#[derive(Debug)]
struct SavedPage {
    slot: usize,
    page: usize,
    k: Tensor<4>,
    v: Tensor<4>,
}

impl SavedPage {
    fn copy(&self, caches: &mut [&mut dyn SequenceCache], back: bool) -> Result<bool> {
        let Some(view) = caches[0].kv(self.slot)?.pages() else {
            return Ok(false);
        };
        let copied = [(&view.k_pool, &self.k), (&view.v_pool, &self.v)].map(|(pool, saved)| {
            if back {
                hg::copy_page(saved, 0, pool, self.page)
            } else {
                hg::copy_page(pool, self.page, saved, 0)
            }
        });
        Ok(copied == [true, true])
    }
}

impl Saved {
    /// Buffers shaped like the live state and pages (`None` where the state cannot be copied:
    /// no snapshot, a refusal then only drops the scratch).
    fn alloc(
        caches: &mut [&mut dyn SequenceCache],
        rec_slots: &[usize],
        kv_slots: &[usize],
    ) -> Result<Option<Saved>> {
        let mut state = Vec::with_capacity(rec_slots.len());
        for &slot in rec_slots {
            let Some((w, ssm)) = caches[0].state(slot)?.get()? else {
                return Ok(None);
            };
            let (Some(w), Some(s)) = (hg::deep_copy(&w), hg::deep_copy(&ssm)) else {
                return Ok(None);
            };
            state.push((slot, w, s));
        }
        let mut kv = Vec::with_capacity(kv_slots.len());
        for &slot in kv_slots {
            let Some(pv) = caches[0].kv(slot)?.pages() else {
                continue;
            };
            let Some(&page) = pv.block_table.last() else {
                return Ok(None);
            };
            let page = page as usize;
            let [_, h, tokens, d] = pv.k_pool.dims();
            let copy = |pool: Tensor<4>| {
                hg::deep_copy(&pool.slice([page..page + 1, 0..h, 0..tokens, 0..d]))
            };
            if let (Some(k), Some(v)) = (copy(pv.k_pool), copy(pv.v_pool)) {
                kv.push(SavedPage { slot, page, k, v });
            }
        }
        Ok(Some(Saved { state, kv }))
    }

    /// Copy the live state and pools in (no allocation); `false` when one no longer fits.
    fn fill(&self, caches: &mut [&mut dyn SequenceCache]) -> Result<bool> {
        for (slot, w, s) in &self.state {
            let Some((lw, ls)) = caches[0].state(*slot)?.get()? else {
                return Ok(false);
            };
            if !hg::copy_into(&lw, w) || !hg::copy_into(&ls, s) {
                return Ok(false);
            }
        }
        for saved in &self.kv {
            if !saved.copy(caches, false)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Copy the snapshot back over the live state and pools in place (the buffers keep their
    /// identities, so the key holds): undoes a prepared eager run. `false` when one no longer fits.
    fn put_back(&self, caches: &mut [&mut dyn SequenceCache]) -> Result<bool> {
        for (slot, w, s) in &self.state {
            let Some((lw, ls)) = caches[0].state(*slot)?.get()? else {
                return Ok(false);
            };
            if !hg::copy_into(w, &lw) || !hg::copy_into(s, &ls) {
                return Ok(false);
            }
        }
        for saved in &self.kv {
            if !saved.copy(caches, true)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn restore(self, caches: &mut [&mut dyn SequenceCache], r: &mut Runner) -> Result<()> {
        for (slot, w, ssm) in self.state {
            caches[0].state(slot)?.set(w, ssm)?;
        }
        r.owned.clear();
        for saved in &self.kv {
            if !saved.copy(caches, true)? {
                return Err(Error::Internal(
                    "graph: KV pages not restored after a refused capture".into(),
                ));
            }
        }
        Ok(())
    }
}

/// R03-why: count a refused capture (or `graph_prepare`) by reason and say so on one line.
fn note_refusal(m: &GraphModel, r: &mut Runner, why: &Error, pos: usize, what: &str) {
    let reason = hg::refusal_reason(why);
    *r.refused.entry(reason).or_default() += 1;
    eprintln!(
        "konyok: warning: graph {what} refused: model={} reason={reason} pos={pos} thread={} strike={}/{REFUSALS_BEFORE_OFF}: {}",
        m.info.arch,
        hg::thread_label(),
        r.fails + 1,
        hg::refusal_detail(why)
    );
}

/// R02. `graph.rs::step`: the step replayed, recorded, or run eagerly with the persistent kernels
/// (warm-up); `Ok(None)` when it is not replayable (the eager forward runs it). The caller
/// (`forward`, R03) has checked the batch (one sequence, one token at `n_past > 0`, no adapter,
/// no tap, sequential schedule, a CUDA device, `konyok_ops::step` on, the runner not off), and ends
/// the step afterwards (`set_persistent(false)`, `konyok_ops::step::end`).
pub(crate) fn step(
    m: &GraphModel,
    r: &mut Runner,
    batch: &ForwardBatch,
    caches: &mut [&mut dyn SequenceCache],
    ctx: &mut ForwardCtx<'_>,
) -> Result<Option<ForwardOutput>> {
    let (Some(s), false) = (batch.seqs.first(), caches.is_empty()) else {
        return Ok(None);
    };
    let pos = s.pos0;
    hg::take_baked();
    let Some(prep) = embedding(m) else {
        return Ok(None);
    };
    let Some(embed) = prep.0.downcast_ref::<Embedding>() else {
        return Ok(None);
    };
    let row = match embed.host_rows(&s.tokens)? {
        Some(r) => Ok(r),
        None => match embed.device_rows(&s.tokens)? {
            Some(t) => Err(t),
            None => return Ok(None),
        },
    };
    let dev = &m.device;
    let kinds = &m.layout.layers;
    let kv_slots: Vec<usize> = (0..kinds.len())
        .filter(|&i| matches!(kinds[i], LayerCacheKind::Kv { .. }))
        .collect();
    let rec_slots: Vec<usize> = (0..kinds.len())
        .filter(|&i| matches!(kinds[i], LayerCacheKind::Recurrent { .. }))
        .collect();
    for &slot in &kv_slots {
        if !caches[0].kv(slot)?.reserve(1)? {
            return Ok(None);
        }
    }
    konyok_attn::rope::reserve_positions(m.kv_cells.max(pos + 1));
    let mut kv_key: Key = Vec::new();
    for &slot in &kv_slots {
        let Some(pv) = caches[0].kv(slot)?.pages() else {
            return Ok(None);
        };
        let (Some(kk), Some(kv)) = (hg::buffer_key(&pv.k_pool), hg::buffer_key(&pv.v_pool)) else {
            return Ok(None);
        };
        kv_key.extend([kk, kv]);
        match &pv.device_table {
            Some(t) => {
                let Some(kt) = hg::buffer_key_int(t) else {
                    return Ok(None);
                };
                kv_key.extend([kt, (pv.page_tokens, t.dims()[0] as u64)]);
            }
            None => kv_key.push((pv.page_tokens, pv.block_table.len() as u64)),
        }
    }
    if r.kv_key != kv_key {
        r.owned.clear();
        r.kv_key = kv_key.clone();
    }
    let mut state_keys = Vec::new();
    for &slot in &rec_slots {
        let st = caches[0].state(slot)?;
        let Some((w, ssm)) = st.get()? else {
            return Ok(None);
        };
        let (Some(kw), Some(ks)) = (hg::buffer_key(&w), hg::buffer_key(&ssm)) else {
            return Ok(None);
        };
        if r.owned.contains(&kw) && r.owned.contains(&ks) {
            state_keys.extend([kw, ks]);
            continue;
        }
        let (Some(w2), Some(s2)) = (hg::deep_copy(&w), hg::deep_copy(&ssm)) else {
            return Ok(None);
        };
        let (Some(kw), Some(ks)) = (hg::buffer_key(&w2), hg::buffer_key(&s2)) else {
            return Ok(None);
        };
        st.set(w2, s2)?;
        r.owned.retain(|k| *k != kw && *k != ks);
        r.owned.extend([kw, ks]);
        state_keys.extend([kw, ks]);
    }
    r.owned.retain(|k| state_keys.contains(k));
    let n_embd = embed.width();
    if r.input.as_ref().is_none_or(|t| t.dims() != [1, n_embd]) {
        r.input = Some(Tensor::<2>::zeros([1, n_embd], dev));
    }
    let Some(input) = r.input.clone() else {
        return Ok(None);
    };
    let staged = match &row {
        Ok(r) => hg::write_f32(&input, r),
        Err(t) => hg::copy_into(t, &input),
    };
    if !staged || !konyok_ops::step::begin(dev, pos) {
        return Ok(None);
    }
    let mut key: Key = Vec::new();
    let push = |key: &mut Key, k: Option<(usize, u64)>| -> Result<()> {
        key.push(k.ok_or_else(|| Error::Internal("graph key: not a CubeCL buffer".into()))?);
        Ok(())
    };
    push(&mut key, hg::buffer_key(&input))?;
    push(&mut key, hg::buffer_key_int(&konyok_ops::step::buffer(dev)))?;
    let generation = m
        .plans
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .generation();
    key.push((usize::MAX, generation));
    let conv = FreqConvention::for_profile(m.ops.profile);
    key.extend(kv_key);
    let mut ropes: Vec<RopeParams> = Vec::new();
    for n in m.g.nodes.iter().filter(|n| n.op == "rope") {
        let p = crate::k::rope::rope_params(&n.attrs)?;
        if ropes.contains(&p) {
            continue;
        }
        let (c, sn) = konyok_attn::rope::device_table(&p, conv, pos + 1, dev)?;
        push(&mut key, hg::buffer_key(&c))?;
        push(&mut key, hg::buffer_key(&sn))?;
        ropes.push(p);
    }
    let n_state = state_keys.len();
    key.extend(state_keys);
    hg::set_persistent(true);

    if let Some(rec) = r.rec.as_ref().filter(|rec| rec.key == key) {
        rec.graph.replay()?;
        let logits = hg::deep_copy(&rec.logits)
            .ok_or_else(|| Error::Internal("graph: logits copy".into()))?;
        commit(m, caches)?;
        r.replays += 1;
        return Ok(Some(ForwardOutput {
            logits: vec![logits],
        }));
    }
    if r.key == key && r.warm >= warmup() {
        if trace() {
            eprintln!(
                "konyok graph: recording at pos {pos} (key {} buffers)",
                key.len()
            );
        }
        let saved = match Saved::alloc(caches, &rec_slots, &kv_slots)? {
            Some(sv) if sv.fill(caches)? => Some(sv),
            _ => None,
        };
        let Some(saved) = saved else {
            r.key.clear();
            return Ok(None);
        };
        if let Err(e) = hg::prepare(dev) {
            note_refusal(m, r, &e, pos, "prepare");
            r.fails += 1;
            r.off = r.fails >= REFUSALS_BEFORE_OFF;
            r.key.clear();
            r.warm = 0;
            return Ok(None);
        }
        for _ in 0..prep_steps() {
            let ran = m
                .run_staged(batch, caches, ctx, &input)
                .and_then(|_| caches[0].rewind(pos))
                .and_then(|()| saved.put_back(caches));
            match ran {
                Ok(true) => {}
                Ok(false) | Err(_) => {
                    let _ = hg::stop(dev);
                    let e = match ran {
                        Err(e) => e,
                        _ => Error::Internal("graph: snapshot put back".into()),
                    };
                    return Err(e);
                }
            }
        }
        if hg::take_baked() {
            let _ = hg::stop(dev);
            r.key.clear();
            r.warm = 0;
            return Ok(None);
        }
        let saved = Some(saved);
        hg::start(dev)?;
        let rec_out = m.run_staged(batch, caches, ctx, &input);
        let sealed = hg::stop(dev);
        let (out, graph) = match (rec_out, sealed) {
            (Ok(out), Ok(graph)) => {
                r.fails = 0;
                (out, graph)
            }
            (out, sealed) => {
                caches[0].rewind(pos)?;
                let why = match (out, sealed) {
                    (Err(e), _) | (_, Err(e)) => e,
                    _ => Error::Internal("graph capture".into()),
                };
                r.rec = None;
                hg::release_thread_scratch();
                konyok_gdn::cube_kernels::release_block_counters(dev);
                note_refusal(m, r, &why, pos, "capture");
                let Some(sv) = saved else {
                    return Err(Error::Backend(format!(
                        "decode graph capture at pos {pos} refused (no snapshot): {why}"
                    )));
                };
                sv.restore(caches, r)?;
                r.fails += 1;
                r.key.clear();
                r.warm = 0;
                r.since_prep = 0;
                if r.fails >= REFUSALS_BEFORE_OFF {
                    eprintln!(
                        "konyok: warning: decode graph off for this model ({} refused captures in a row; last at pos {pos}: {why})",
                        r.fails
                    );
                    r.off = true;
                }
                return Ok(None);
            }
        };
        let [logits] = <[Tensor<2>; 1]>::try_from(out.logits)
            .map_err(|_| Error::Internal("graph: one sequence, one logits row".into()))?;
        graph.replay()?;
        let copy =
            hg::deep_copy(&logits).ok_or_else(|| Error::Internal("graph: logits copy".into()))?;
        if hg::take_baked() {
            r.rec = None;
            r.key.clear();
            r.warm = 0;
            return Ok(Some(ForwardOutput { logits: vec![copy] }));
        }
        r.rec = Some(Recorded { graph, logits, key });
        return Ok(Some(ForwardOutput { logits: vec![copy] }));
    }
    if r.key == key {
        r.warm += 1;
    } else {
        if trace() && r.rec.is_some() {
            eprintln!(
                "konyok graph: new key at pos {pos} after {} replays",
                r.replays
            );
        } else if trace() && !r.key.is_empty() {
            let diff: Vec<usize> = (0..key.len().max(r.key.len()))
                .filter(|&i| key.get(i) != r.key.get(i))
                .collect();
            eprintln!("konyok graph: new key at pos {pos}, entries {diff:?} changed");
            if n_state > 0 && !diff.is_empty() && diff.iter().all(|&i| i + n_state >= key.len()) {
                eprintln!(
                    "konyok graph: only the recurrent state buffers change every step, so nothing is recorded: \
                     the fused GDN decode declined and its state is not written in place (CUDA: head dim a multiple of \
                     32 and at most 256, 32-lane planes; `konyok_gdn` `decode_planes`)"
                );
            }
        }
        r.rec = None;
        r.key = key;
        r.warm = 1;
        r.since_prep = 0;
    }
    let out = m.run_staged(batch, caches, ctx, &input)?;
    if hg::take_baked() {
        r.key.clear();
        r.warm = 0;
    }
    Ok(Some(out))
}
