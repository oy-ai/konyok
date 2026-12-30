// SPDX-License-Identifier: Apache-2.0

//! Task W2-15 (S): [`PlanModel`] (resolve → graph → tile → `konyok_plan::plan::build` per class →
//! emit; chunking `ds 1101–1113`), [`PlanLm`] (its `Model`), and the `GraphArch` rule: Metal
//! cover → plan ([`try_load`]), else eager, else reference with a size guard.

use super::attach::{Attached, Part};
use super::cx::PlanLoad;
use super::load::Entry;
use super::opts::{AUTO_SLOTS, Opts};
use super::state::{Seq, Tail};
use super::vision::PlanVision;
use konyok_cache::kvpool::RegionPool;
use konyok_core::{DType, Error, MemoryUsage, Result};
use konyok_graph::{
    CacheLayout, CausalLm, DeviceDecode, EstimateRequest, ForwardBatch, ForwardCtx, ForwardOutput,
    LayerSchedule, LoadRequest, Model, ModelInfo, SequenceCache, VerifyOutput,
};
use konyok_ir::kernel::{Backend, BufId, Encoder, Launch, LoadCx, Numerics, SelectCx};
use konyok_ir::ty::Dim;
use konyok_ir::{CallClass, Graph, Kernel, KernelRegistry, SeqBucket, TBucket};
use konyok_loader::arch::ModelFamily;
use konyok_loader::source::WeightSource;
use konyok_mdf::Resolved;
use konyok_mdf::resolved::Val;
use konyok_plan::plan::{Bytes, Decls, Plan};
use konyok_quant::cube::tensor_ops::{self, TopsSelect};
use konyok_tokenizer::{TokenId, Tokenizer};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

/// Pool regions start at multiples of this (the index pool's `kpool` block,
///  §4).
pub const POOL_ALIGN: usize = 256;
/// Per-call register: the call runs embedding rows (`mk/ds.rs` `REG_CALL`).
const REG_CALL: &str = "ds_call";
/// Per-call register: the target call encodes the drafter's features (`mk/dsp.rs` `REG_FEAT`).
const REG_FEAT: &str = "dsp_feat";

/// `r` as a typed graph: [`konyok_ir::build::{types, weights, states}`], as the eager executor and
/// the M3 harness build it.
fn graph(r: &Resolved) -> Result<Graph> {
    let mut g = konyok_ir::build::types(r)?;
    konyok_ir::build::weights(&mut g, r)?;
    konyok_ir::build::states(&mut g)?;
    Ok(g)
}

/// The registered Metal kernels of the documented order (the eager executor's kernel list, on
/// Metal).
fn metal_kernels() -> Vec<&'static dyn Kernel> {
    KernelRegistry::all()
        .into_iter()
        .filter(|k| k.decl().backend == Backend::Metal && k.decl().numerics == Numerics::Exact)
        .collect()
}

/// A resolved MDF planned for the Metal executor: one [`Plan`] per call class, its sequences
/// (one per slot, BAT-04).
#[derive(Debug)]
#[allow(dead_code)]
pub struct PlanModel {
    pub(crate) r: Arc<Resolved>,
    pub(crate) g: Arc<Graph>,
    pub(crate) ld: PlanLoad,
    pub(crate) plans: Vec<Plan>,
    /// One per slot ([`PlanModel::with_slots`]); one sequence alone holds the whole context.
    pub(crate) seqs: Vec<Seq>,
    /// What the fixed tails of the state parts hold (`super::state::Seq::with_tails`).
    pub(crate) tails: Vec<(u32, u8, Tail)>,
    /// The slot the [`konyok_graph::DeviceDecode`] methods act on.
    pub(crate) cur: usize,
    /// The slots' regions of the unified state pool (`None`: one sequence, no pool).
    pub(crate) pool: Option<RegionPool>,
    pub(crate) opts: Opts,
    pub(crate) att: Attached,
    /// The device side (W2-17; header only: no device).
    pub(crate) dev: super::device::DevState,
}

impl PlanModel {
    /// W2-15. No device: plans over `src`'s header (the trace tests).
    pub fn header(
        r: Resolved,
        src: Arc<dyn WeightSource>,
        max_t: usize,
        max_ctx: usize,
    ) -> Result<PlanModel> {
        let g = Arc::new(graph(&r)?);
        let r = Arc::new(r);
        let ld = PlanLoad::header(r.clone(), g.clone(), src, max_t, max_ctx)?;
        let mut m = PlanModel {
            r,
            g,
            ld,
            plans: Vec::new(),
            seqs: vec![Seq::new(&Decls::default(), max_ctx, 1, max_ctx)],
            tails: Vec::new(),
            cur: 0,
            pool: None,
            opts: Opts {
                n_ctx: max_ctx,
                ubatch: max_t,
                ..Opts::default()
            },
            att: Attached::default(),
            dev: Default::default(),
        };
        super::attach::open_self(&mut m)?;
        m.ld.set_headless(m.att.kind(konyok_mdf::schema::AttachKind::Mtp).is_none());
        Ok(m)
    }
    /// FIX-plan-tops. Plan for Metal 4 tensor ops (`on`; [`PlanLoad::set_tops`]); before the
    /// first plan is built (the M3 harness: rows recorded with tensor ops).
    pub fn set_tops(&mut self, on: bool) {
        self.retarget(|load| load.set_tops(on));
    }
    /// Changes what the plans are built for, those of the attachments too.
    fn retarget(&mut self, change: impl FnOnce(&mut PlanLoad)) {
        change(&mut self.ld);
        for part in &mut self.att.parts {
            part.ld.set_target(self.ld.target());
        }
    }
    /// Decode calls of several slots may have `rows` rows ([`PlanLoad::set_call_rows`]); before the
    /// first plan is built.
    pub fn set_call_rows(&mut self, rows: usize) {
        self.retarget(|load| load.set_call_rows(rows));
    }
    /// W2-15. On the Metal device. BAT-04/07: the decode and prefill plans are built here, so
    /// the sequence holds the state parts the kernels declared ([`PlanModel::set_state`]), and
    /// with `slots > 1` the slots share one pool of `pool_ctx` positions
    /// ([`PlanModel::with_slots`], regions aligned to [`POOL_ALIGN`]). A model the kernels do not
    /// take ([`Error::Unsupported`]) is refused. One sequence whose plans do not build for another
    /// reason keeps the lazy path (the first call reports the error); slots need them.
    /// `mtp = "<path>"` attaches that file's MTP head before the plans are built, so every
    /// sequence holds its state parts. Without [`Opts::mtp`] the head in the model's own file is
    /// dropped before anything of it is mapped or allocated; a model without a head plans no rows
    /// for drafts.
    /// The buffers hold a decode call of [`Opts::call_rows`] rows also when a prefill call has fewer.
    /// A second draft nobody asked for is left out where its states do not fit well ([`second_fits`]).
    pub fn load(r: Resolved, src: Arc<dyn WeightSource>, o: Opts) -> Result<PlanModel> {
        let room = guarded_room();
        let one = Opts {
            one_draft: true,
            ..o.clone()
        };
        match Self::load_for(r.clone(), src.clone(), o) {
            Ok(model) if model.keeps_drafts(room) => Ok(model),
            Ok(_) | Err(Error::OutOfMemory(_)) => Self::load_for(r, src, one),
            Err(other) => Err(other),
        }
    }
    /// Whether the states of the drafts this model was planned for may stay, with `room` bytes left.
    fn keeps_drafts(&self, room: Option<u64>) -> bool {
        let asked = self.opts.one_draft || self.opts.draft_max.is_some();
        if asked || self.r.spec.mode != konyok_mdf::schema::SpecMode::Off {
            return true;
        }
        let kept = |state: u32, part: u8| {
            let mut tails = self.tails.iter();
            tails.any(|&(s, p, tail)| (s, p) == (state, part) && tail == Tail::Verify)
        };
        let parts = self.seqs[0].parts().iter();
        let states: u64 = parts
            .filter(|part| kept(part.0, part.1))
            .map(|part| part.3)
            .sum();
        second_fits(states, self.seqs.len(), room)
    }
    fn load_for(r: Resolved, src: Arc<dyn WeightSource>, o: Opts) -> Result<PlanModel> {
        let call_rows = o.call_rows();
        let mut m = Self::header(r, src, o.ubatch.max(call_rows), o.n_ctx)?;
        m.opts = o;
        if !m.opts.mtp {
            super::attach::close(&mut m, konyok_mdf::schema::AttachKind::Mtp);
        } else if let Some(file) = m.opts.mtp_file.clone() {
            let src: Arc<dyn WeightSource> = Arc::from(konyok_loader::open_weights(&file)?);
            super::attach::open(&mut m, konyok_mdf::schema::AttachKind::Mtp, src)?;
        }
        let head = m.att.kind(konyok_mdf::schema::AttachKind::Mtp).is_some();
        m.opts.mtp = head;
        m.set_call_rows(m.opts.call_rows());
        let drafts = m.opts.speculation(m.r.spec, head).map_or(0, |s| s.n_max);
        m.set_undo_rows(1 + drafts as usize);
        #[cfg(target_vendor = "apple")]
        m.set_tops(crate::metal::ctx::tensor_ops_available());
        let mut slots = m.opts.slots.max(1);
        match m.plan_state() {
            Ok(()) => {}
            Err(e) if matches!(e, Error::Unsupported(_)) => return Err(e),
            Err(e) if slots > 1 && !m.opts.auto_slots => return Err(e),
            Err(_) => return Ok(m),
        }
        if m.opts.auto_slots {
            slots = m.auto_slots(slots)?;
            m.opts.slots = slots;
            m.opts.pool_ctx = m.opts.pool_ctx.min(slots * m.opts.n_ctx);
        }
        if slots > 1 {
            let cap = pool_positions(m.opts.pool_ctx, slots, m.opts.n_ctx);
            m.with_slots(slots, cap, POOL_ALIGN)?;
        }
        Ok(m)
    }
    /// [`PlanModel::load`] on the system's Metal device ([`crate::metal::plan_dev::PlanDev`]):
    /// the weights mapped and the plans' buffers allocated now, not on the first call.
    pub fn open_metal(r: Resolved, src: Arc<dyn WeightSource>, o: Opts) -> Result<PlanModel> {
        let mut m = Self::load(r, src, o)?;
        let dev = crate::metal::plan_dev::PlanDev::new(&m.ld, m.state_buffers(), m.opts.residency)?;
        m.set_device(Box::new(dev));
        m.prepare_all()?;
        Ok(m)
    }
    /// BAT-04/07. Build the decode and prefill plans and set the sequence's state parts to what
    /// their kernels declared on the load context. The state of an attached drafter or MTP head
    /// rides in every sequence under ids offset per part (`state::PART_STATE`); a part whose
    /// plans do not build is left out (its draft call reports the error).
    fn plan_state(&mut self) -> Result<()> {
        let (max_rows, context_len) = (self.ld.max_t(), self.opts.n_ctx);
        for t in [TBucket::One, TBucket::Many] {
            let class = CallClass {
                t,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            };
            self.own_plan(class)?;
        }
        let mut state = self.ld.decls().state.clone();
        let mut tails = self.ld.tails().to_vec();
        for (pi, p) in self.att.parts.iter_mut().enumerate() {
            use konyok_mdf::schema::AttachKind;
            if !matches!(p.plan.kind, AttachKind::Mtp | AttachKind::Drafter) {
                continue;
            }
            let built = [TBucket::One, TBucket::Few].into_iter().try_for_each(|t| {
                let class = CallClass {
                    t,
                    seqs: SeqBucket::One,
                    tapped: false,
                    adapters: false,
                    chain: false,
                    replay: false,
                };
                plan_of(&p.g, &mut p.ld, &mut p.plans, max_rows, context_len, class).map(|_| ())
            });
            if built.is_ok() {
                state.extend(super::state::part_decls(1 + pi, &p.ld.decls().state));
                tails.extend(super::state::part_tails(1 + pi, p.ld.tails()));
            }
        }
        let d = Decls {
            state,
            ..Decls::default()
        };
        let (align, window) = (self.seqs[0].align(), self.seqs[0].window());
        self.set_tails(tails);
        self.set_state(&d, align, window)
    }
    /// The index in [`PlanModel::plans`] of the model's own plan of `class` ([`plan_of`]).
    pub(crate) fn own_plan(&mut self, class: CallClass) -> Result<usize> {
        let (max_rows, context_len) = (self.ld.max_t(), self.opts.n_ctx);
        plan_of(
            &self.g,
            &mut self.ld,
            &mut self.plans,
            max_rows,
            context_len,
            class,
        )
    }
    /// Automatic slots: as many sequences of `n_ctx` positions, at least one and at most `most`,
    /// as fit in half of what the memory guard allows a Metal allocation now (the registry
    /// admitted the weights before the load). Without a guard budget: one. A model whose single
    /// sequence takes more than the guard leaves does not load.
    fn auto_slots(&self, most: usize) -> Result<usize> {
        let Some(room) = guarded_room() else {
            return Ok(1);
        };
        let context = self.opts.n_ctx.next_multiple_of(POOL_ALIGN);
        slots_in(room, self.seqs[0].parts(), context, most).ok_or_else(|| {
            Error::OutOfMemory(format!(
                "{}: the state of one sequence of n_ctx {} does not fit in the {} MiB the memory \
                 guard leaves; lower n_ctx",
                self.r.id,
                self.opts.n_ctx,
                room >> 20
            ))
        })
    }
    /// BAT-04/07. The device bytes of every state part `(state, part, bytes)`: the slots' pool
    /// ([`Seq::buffers`]), or one sequence's `n_ctx` positions and its tail.
    pub fn state_buffers(&self) -> Vec<(u32, u8, u64)> {
        self.seqs[0].buffers(self.seqs.len())
    }
    /// The device bytes of the plans built so far: the weights, the states of every slot, the
    /// largest arena and the scratch. Rows that only the host reads stay in the file.
    pub(crate) fn planned_bytes(&self) -> Result<u64> {
        let attached = self.att.parts.iter().map(|part| (&part.ld, &part.plans));
        let parts = std::iter::once((&self.ld, &self.plans)).chain(attached);
        let (mut weights, mut scratch) = (BTreeMap::new(), BTreeMap::new());
        let mut arena = 0;
        for (load, plans) in parts {
            for (entry, _) in &load.0.table {
                let (from, name, wide) = match entry {
                    Entry::File { src, name } => (src, name, false),
                    Entry::F32 { src, name } => (src, name, true),
                    Entry::Rows { .. } | Entry::Made { .. } => continue,
                };
                let source = load.source(from).ok_or_else(|| {
                    Error::Internal(format!("weight source {from:?} is not open"))
                })?;
                let tensor = source.tensor(name)?;
                let bytes = if wide {
                    4 * tensor.shape.iter().product::<usize>()
                } else {
                    tensor.bytes.len()
                };
                weights.insert((from.clone(), name.clone(), wide), bytes as u64);
            }
            for &(name, bytes) in &load.decls().scratch {
                let most: &mut u64 = scratch.entry(name).or_default();
                *most = bytes.max(*most);
            }
            arena = plans
                .iter()
                .map(|plan| plan.bytes.arena)
                .fold(arena, u64::max);
        }
        let states = self.state_buffers().into_iter().map(|part| part.2);
        let sizes = weights.into_values().chain(scratch.into_values());
        Ok(sizes.chain(states).fold(arena, u64::saturating_add))
    }
    /// BAT-04. Keep `n` sequences (slots) over one pool of `cap` positions whose regions are
    /// aligned to `align` ( §4); each slot's state parts are its view of
    /// the pool ([`Seq::map`]). Only before the first call (every sequence empty); `n = 1`
    /// without a pool is the single-sequence model.
    pub fn with_slots(&mut self, n: usize, cap: usize, align: usize) -> Result<()> {
        if n == 0 {
            return Err(Error::InvalidInput("plan model: 0 slots".into()));
        }
        if self.seqs.iter().any(|s| s.pos() > 0) {
            return Err(Error::InvalidInput(
                "plan model: slots are set before the first call".into(),
            ));
        }
        let s0 = &self.seqs[0];
        let d = Decls {
            state: s0.parts().to_vec(),
            ..Decls::default()
        };
        let (max_ctx, sa, sw) = (s0.max_ctx(), s0.align(), s0.window());
        let pool = RegionPool::new(cap, align, n);
        self.seqs = (0..n)
            .map(|i| Ok(Seq::in_pool(&d, max_ctx, sa, sw, &pool, i)?.with_tails(&self.tails)))
            .collect::<Result<_>>()?;
        self.pool = Some(pool);
        self.cur = 0;
        self.dev.reset_slots(n);
        Ok(())
    }
    /// BAT-04. The state parts of every slot's sequence (`d.state`), restore points every
    /// `align` positions, `window` raw positions per snapshot (the loader's `Decls`; W2-15 builds
    /// the sequence from empty ones). Only before the first call.
    pub fn set_state(&mut self, d: &Decls, align: usize, window: usize) -> Result<()> {
        if self.seqs.iter().any(|s| s.pos() > 0) {
            return Err(Error::InvalidInput(
                "plan model: the state is set before the first call".into(),
            ));
        }
        let max_ctx = self.seqs[0].max_ctx();
        self.seqs = match &self.pool {
            Some(pool) => (0..self.seqs.len())
                .map(|i| {
                    Ok(Seq::in_pool(d, max_ctx, align, window, pool, i)?.with_tails(&self.tails))
                })
                .collect::<Result<_>>()?,
            None => vec![Seq::new(d, max_ctx, align, window).with_tails(&self.tails)],
        };
        Ok(())
    }
    /// What the fixed tails of the state parts hold (`(state, part, tail)`; a part that is not
    /// named is a state), for the sequences [`PlanModel::set_state`] and
    /// [`PlanModel::with_slots`] make afterwards.
    pub fn set_tails(&mut self, tails: Vec<(u32, u8, Tail)>) {
        self.tails = tails;
    }
    /// Calls of at most `rows` rows of a sequence keep the recurrent states behind each of them, so
    /// that the sequence can go back into the call ([`PlanLoad::set_undo_rows`];
    /// [`PlanModel::load`] sets a row and the most drafts of a verify). Before the first plan.
    pub fn set_undo_rows(&mut self, rows: usize) {
        self.retarget(|load| load.set_undo_rows(rows));
    }
    /// Resume requests only where the output is the bits of a fresh prefill (`true`, the default)
    /// or at every position the state allows ([`Opts::resume_after_decode`]).
    pub fn set_exact_resume(&mut self, exact: bool) {
        self.opts.resume_after_decode = !exact;
    }
    /// BAT-04. The selected slot's sequence.
    pub fn seq(&self) -> &Seq {
        &self.seqs[self.cur]
    }
    pub(crate) fn seq_mut(&mut self) -> &mut Seq {
        &mut self.seqs[self.cur]
    }
    /// BAT-04. The slots' pool (`None`: one sequence).
    pub fn pool(&self) -> Option<&RegionPool> {
        self.pool.as_ref()
    }
    /// W2-15. The plans built so far.
    pub fn plans(&self) -> &[Plan] {
        &self.plans
    }
    /// Name the buffers of `launches` (a target call of `class`) by the value that owns the memory:
    /// an output written in place over its input ([`PlanLoad::in_place`]) takes the input's name
    /// where the plan's arena did give both one slot. The call may skip the kernel that writes
    /// the output (a ds Engram gate on embedding rows); its readers then read the input.
    pub fn name_in_place(&self, class: CallClass, launches: &mut [Launch]) {
        let Some(plan) = self.plans.iter().find(|p| p.class == class) else {
            return;
        };
        let slot = |(value, part): (u32, u8)| {
            let slots = plan.arena.slot.get(value as usize)?;
            slots
                .get(usize::from(part))
                .copied()
                .filter(|&s| s != u32::MAX)
        };
        let owner = |(value, part): (u32, u8)| {
            let ties = self.ld.ties().iter();
            ties.filter(|(out, input)| *out == (value, part) && slot(*out) == slot(*input))
                .find_map(|&(out, input)| slot(out).map(|_| input))
        };
        for buf in launches.iter_mut().flat_map(|l| &mut l.bufs) {
            while let BufId::Val(value, part) = buf.id
                && let Some((value, part)) = owner((value, part))
            {
                buf.id = BufId::Val(value, part);
            }
        }
    }
    /// Name the buffers of `launches` (an MTP pass) apart from the target's: the head has its own
    /// weight, value and state tables, and shares the target's scratch by name (`q.mtp.h`).
    pub fn name_head(&self, launches: &mut [Launch]) {
        const HEAD: u32 = 1 << 24;
        let Some(part) = self.att.kind(konyok_mdf::schema::AttachKind::Mtp) else {
            return;
        };
        let scratch = &part.ld.decls().scratch;
        for buf in launches.iter_mut().flat_map(|l| &mut l.bufs) {
            buf.id = match buf.id {
                BufId::Val(value, piece) => BufId::Val(value + HEAD, piece),
                BufId::W(entry) => BufId::W(entry + HEAD),
                BufId::State(state, piece) => BufId::State(state + HEAD, piece),
                BufId::Scratch(index) => scratch
                    .get(index as usize)
                    .and_then(|(name, _)| self.ld.scratch_ref(name))
                    .map_or(BufId::Scratch(index + HEAD), |shared| shared.id),
                BufId::Io(io) => BufId::Io(io),
            };
        }
    }
    /// W2-15. One call of `k`: the plan of `e.step().class` (built on first use), every step
    /// emitted.
    pub fn emit(&mut self, k: CallKind, e: &mut dyn Encoder) -> Result<()> {
        let (max_rows, context_len) = (self.ld.max_t(), self.opts.n_ctx);
        match k {
            CallKind::Tokens | CallKind::Embd => {
                if k == CallKind::Embd {
                    e.regs(REG_CALL)[0] = 1;
                }
                emit_on(
                    &self.g,
                    &mut self.ld,
                    &mut self.plans,
                    (max_rows, context_len),
                    self.opts.exact_layers,
                    e,
                )?;
                self.feat(max_rows, context_len, e)
            }
            CallKind::Draft | CallKind::Vision => {
                let why = self.att.why(k);
                let p = self.att.of(k).ok_or(Error::Unsupported(why))?;
                if k == CallKind::Draft && crate::mk::q_mtp::fills(e) {
                    return emit_fill(p, max_rows, context_len, e);
                }
                emit_on(&p.g, &mut p.ld, &mut p.plans, (max_rows, context_len), 0, e)
            }
        }
    }
    /// W2-18 hook: after a target call, an attached DSpark drafter takes the call's features
    /// (`dsp_feat`: `fc`, `dsp_enc_norm`, one `dsp_kv` per stage): its plan's `dsp_feat` steps
    /// run with register `dsp_feat` word 0 set (`mk/dsp.rs` `REG_FEAT`); nothing without a
    /// drafter or when its plan has no `dsp_feat` step.
    fn feat(&mut self, ubatch: usize, n_ctx: usize, e: &mut dyn Encoder) -> Result<()> {
        let Some(p) = self
            .att
            .parts
            .iter_mut()
            .find(|p| p.plan.kind == konyok_mdf::schema::AttachKind::Drafter)
        else {
            return Ok(());
        };
        let i = plan_of(&p.g, &mut p.ld, &mut p.plans, ubatch, n_ctx, e.step().class)?;
        let plan = &p.plans[i];
        if !plan.steps.iter().any(|s| s.kernel.id() == "dsp_feat") {
            return Ok(());
        }
        e.regs(REG_FEAT)[0] = 1;
        let r = plan
            .steps
            .iter()
            .zip(&plan.preps)
            .filter(|(s, _)| s.kernel.id() == "dsp_feat")
            .try_for_each(|(s, pp)| s.kernel.emit(&s.m, pp, e));
        e.regs(REG_FEAT)[0] = 0;
        r
    }
}

/// The positions of the pool of `slots` sequences of `context` positions when `asked` are asked
/// for: regions are whole multiples of [`POOL_ALIGN`], so a pool asked to hold every slot at its
/// context, and one that holds a single slot, has room for them rounded up.
fn pool_positions(asked: usize, slots: usize, context: usize) -> usize {
    let region = context.next_multiple_of(POOL_ALIGN);
    if asked >= slots * context {
        asked.max(slots * region)
    } else {
        asked.next_multiple_of(POOL_ALIGN).max(region)
    }
}

/// The bytes the memory guard allows a Metal allocation now; `None` without a guard budget.
fn guarded_room() -> Option<u64> {
    let guard = konyok_memguard::MemGuard::global();
    if !guard.config().enabled {
        return None;
    }
    guard.budget("metal:0").ok().map(|budget| budget.room().0)
}

/// Whether each of `slots` sequences may hold `states` bytes for taking back two drafts: the second
/// draft, about half of them, serves only a request alone, so it may take an eighth of the `room`.
/// Without a known room it may with at most [`AUTO_SLOTS`] slots.
fn second_fits(states: u64, slots: usize, room: Option<u64>) -> bool {
    match room {
        Some(room) => (states / 2).saturating_mul(slots as u64) <= room / 8,
        None => slots <= AUTO_SLOTS,
    }
}

/// How many sequences of `context` positions fit in half of `room` bytes, `1..=most`: a sequence
/// takes what its state `parts` declare per position and once. `None`: one takes more than `room`.
fn slots_in(
    room: u64,
    parts: &[(u32, u8, u64, u64)],
    context: usize,
    most: usize,
) -> Option<usize> {
    let sequence = parts.iter().fold(0u64, |sum, &(_, _, row, once)| {
        sum.saturating_add(row.saturating_mul(context as u64))
            .saturating_add(once)
    });
    if sequence > room {
        return None;
    }
    let fit = (room / 2)
        .checked_div(sequence)
        .and_then(|count| usize::try_from(count).ok());
    Some(fit.unwrap_or(most).clamp(1, most.max(1)))
}

/// Add the declarations of `from` that `to` lacks.
fn merge(to: &mut Decls, from: &Decls) {
    for h in &from.hints {
        if !to.hints.contains(h) {
            to.hints.push(*h);
        }
    }
    for limit in &from.most_rows {
        if !to.most_rows.contains(limit) {
            to.most_rows.push(*limit);
        }
    }
    for s in &from.scratch {
        if !to.scratch.contains(s) {
            to.scratch.push(*s);
        }
    }
    for s in &from.state {
        if !to.state.contains(s) {
            to.state.push(*s);
        }
    }
}

/// One call on the graph `g`: the plan of `e.step().class` (tiled with the Metal kernels and
/// built on `ld` on first use), every step emitted. The first `exact_layers` layers never round.
pub(crate) fn emit_on(
    g: &Graph,
    ld: &mut PlanLoad,
    plans: &mut Vec<Plan>,
    (ubatch, n_ctx): (usize, usize),
    exact_layers: u32,
    e: &mut dyn Encoder,
) -> Result<()> {
    let i = plan_of(g, ld, plans, ubatch, n_ctx, e.step().class)?;
    let plan = &plans[i];
    for (s, p) in plan.steps.iter().zip(&plan.preps) {
        let layer = g.nodes[s.m.root as usize].layer;
        e.allow_rounding(layer.is_none_or(|layer| layer >= exact_layers));
        s.kernel.emit(&s.m, p, e)?;
    }
    Ok(())
}

/// One fill pass of an MTP head: its plan's steps up to the attention block, which stores the
/// rows' keys and values and stops; no later row reads what the rest would compute.
fn emit_fill(p: &mut Part, max_rows: usize, context: usize, e: &mut dyn Encoder) -> Result<()> {
    let i = plan_of(
        &p.g,
        &mut p.ld,
        &mut p.plans,
        max_rows,
        context,
        e.step().class,
    )?;
    let plan = &p.plans[i];
    let block = plan
        .steps
        .iter()
        .position(|s| matches!(s.kernel.id(), "q_attn" | "q_attn_d"))
        .ok_or_else(|| Error::Internal("MTP head: no attention block to fill".into()))?;
    plan.steps
        .iter()
        .zip(&plan.preps)
        .take(block + 1)
        .try_for_each(|(s, p)| s.kernel.emit(&s.m, p, e))
}

/// The index in `plans` of the plan of `class` on `g`, tiled with the Metal kernels and built on
/// `ld` on first use. `konyok_plan::plan::build` derives only the row bucket, so the plan takes
/// its whole class here and the next call of the class finds it. Its buffers hold the bucket's bound
/// of rows, for calls of several sequences all the rows they may have ([`PlanLoad::call_rows`]).
pub(crate) fn plan_of(
    g: &Graph,
    ld: &mut PlanLoad,
    plans: &mut Vec<Plan>,
    ubatch: usize,
    n_ctx: usize,
    class: CallClass,
) -> Result<usize> {
    if let Some(i) = plans.iter().position(|p| p.class == class) {
        return Ok(i);
    }
    let steps = konyok_plan::fuse::tile(
        g,
        &metal_kernels(),
        &SelectCx {
            g,
            class,
            numerics: Numerics::Exact,
            backend: Backend::Metal,
            caps: None,
        },
        &BTreeSet::new(),
    )?;
    let bound = match class.t {
        TBucket::One => 1,
        TBucket::Few if class.seqs == SeqBucket::Many => ld.call_rows(),
        TBucket::Few => 8,
        TBucket::Many => ubatch.max(9),
    };
    let mut plan = konyok_plan::plan::build(g, steps, &mut LoadCx { g, x: ld }, bound, n_ctx)?;
    plan.class = class;
    merge(&mut plan.decl, ld.decls());
    plan.arena = konyok_plan::plan::layout(g, &plan.steps, &plan.decl, bound, ld.ties());
    plan.bytes = konyok_plan::mem::totals(&plan.decl, &plan.arena, &[], n_ctx);
    plans.push(plan);
    Ok(plans.len() - 1)
}

/// What one call runs (the `calls.jsonl` kinds; a stretch is `Tokens` steps with
/// `StepCx.pipe`, [`super::pipeline::steps`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallKind {
    /// prefill, decode, verify.
    Tokens,
    /// Embedding rows (an image's) at the tokens' positions.
    Embd,
    /// The attached drafter or MTP head.
    Draft,
    /// The attached vision encoder.
    Vision,
}

/// What [`try_load`] did with a model file.
pub(crate) enum Tried {
    /// The Metal kernels cover the graph: the plan executor's model.
    Loaded(Box<dyn Model>),
    /// A part of the graph no Metal kernel covers.
    NotCovered(String),
    /// The device is not a Metal one.
    OtherDevice,
}

/// The compiled-in definition `id` with the weights of `source`.
fn resolved(id: &str, source: &dyn WeightSource) -> Result<Resolved> {
    let definition = konyok_mdf::MdfRegistry::require(id)?.def();
    let limits = konyok_mdf::Limits::DEFAULT;
    let document = konyok_mdf::yaml::parse(definition.yaml, &limits)?;
    let sources = konyok_mdf::resolved::Sources::main(
        source.metadata().clone(),
        konyok_mdf::tensors::index(source)?,
    );
    konyok_mdf::resolve::resolve(document, &sources, &[], &limits)
}

/// What a load of `request` takes on the device, from the file's header alone. `None` with automatic
/// slots: the load picks as many as fit in the memory that is free then ([`PlanModel::load`]). Nor with
/// `mem_budget` or `elastic`: such a load holds less than its plans.
pub(crate) fn planned_size(request: &EstimateRequest<'_>) -> Result<Option<u64>> {
    let options = Opts::of(request.options)?;
    if options.auto_slots || options.elastic || options.mem_budget.is_some() {
        return Ok(None);
    }
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let resolved = resolved(&request.resolved.id, request.source)?;
    let model = PlanModel::load(resolved, crate::arch::reopen(request.source)?, options)?;
    model.planned_bytes().map(Some)
}

/// W2-15. The plan executor's model when the Metal kernels cover the graph.
pub(crate) fn try_load(request: &LoadRequest<'_>) -> Result<Tried> {
    if request.caps.kind != konyok_backend::DeviceKind::Metal {
        return Ok(Tried::OtherDevice);
    }
    std::hint::black_box(konyok_models::__konyok_plugin_anchor());
    let r = resolved(&request.resolved.id, request.source.as_ref())?;
    let g = graph(&r)?;
    let ks = metal_kernels();
    for t in [TBucket::One, TBucket::Many] {
        let cx = SelectCx {
            g: &g,
            class: CallClass {
                t,
                seqs: SeqBucket::One,
                tapped: false,
                adapters: false,
                chain: false,
                replay: false,
            },
            numerics: Numerics::Exact,
            backend: Backend::Metal,
            caps: None,
        };
        if let Err(why) = konyok_plan::fuse::tile(&g, &ks, &cx, &BTreeSet::new()) {
            return Ok(Tried::NotCovered(why.to_string()));
        }
    }
    refuse_unused_precision(tensor_ops::selected())
        .map_err(|why| Error::InvalidInput(format!("{}: {why}", request.path.display())))?;
    let vocab = match g.logits.and_then(|v| g.vals[v as usize].ty.dims.last()) {
        Some(Dim::C(v)) => *v as usize,
        _ => return Err(Error::Format("graph: no logits of a fixed width".into())),
    };
    let info = ModelInfo {
        arch: request.resolved.id.clone(),
        family: ModelFamily::CausalLm,
        n_layers: r.kinds.len(),
        vocab_size: Some(vocab),
        n_ctx_train: r
            .hparams
            .get("n_ctx_train")
            .and_then(Val::as_i64)
            .and_then(|n| usize::try_from(n).ok()),
        weights_sha256: Some(request.source.weights_sha256()?),
        numerics: request.options.numerics,
    };
    let m = PlanModel::open_metal(r, request.source.clone(), Opts::of(request.options)?)?;
    let bytes = m.memory();
    Ok(Tried::Loaded(Box::new(PlanLm {
        info,
        tokenizer: konyok_tokenizer::tokenizer_for(request.source.as_ref())?,
        dev: Mutex::new(Box::new(m)),
        g: Arc::new(g),
        kv_dtype: request.options.kv_dtype,
        bytes,
        vision: None,
    })))
}

/// The kernels of this executor multiply a prompt in half precision whatever `quant.gemm.tops`
/// says. A mode that asks for more is refused, so that nobody takes the results for exact.
fn refuse_unused_precision(mode: TopsSelect) -> std::result::Result<(), String> {
    match mode {
        TopsSelect::Int8 | TopsSelect::Half => Ok(()),
        TopsSelect::HiLo | TopsSelect::HalfBig | TopsSelect::Off => Err(format!(
            "the prompt precision `{}` has no effect on this model. It runs on its own Metal kernels (the plan \
             executor), which compute prompts in half precision. Remove the setting: `--prefill-gemm`, \
             KONYOK_QGEMM_TOPS, `tops` in [engine.quant.gemm], or `prefill_gemm` or `precision` in [metal]. For exact \
             decoding set `numerics = \"exact\"` in [engine] or KONYOK__NUMERICS=exact",
            mode.name()
        )),
    }
}

/// A [`PlanModel`] behind the `Model` API: requests run through [`CausalLm::device`].
#[allow(dead_code)]
pub struct PlanLm {
    pub(crate) info: ModelInfo,
    pub(crate) tokenizer: Box<dyn Tokenizer>,
    pub(crate) dev: Mutex<Box<dyn DeviceDecode>>,
    pub(crate) g: Arc<Graph>,
    pub(crate) kv_dtype: DType,
    pub(crate) bytes: Bytes,
    pub(crate) vision: Option<PlanVision>,
}

impl std::fmt::Debug for PlanLm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PlanLm({})", self.info.arch)
    }
}

impl Model for PlanLm {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn route(&self) -> Option<konyok_graph::Route> {
        Some(konyok_graph::Route {
            executor: "metal-plan".into(),
            reason: None,
        })
    }
    fn memory(&self) -> MemoryUsage {
        super::mem::usage(&self.bytes)
    }
    fn as_causal_lm(&self) -> Option<&dyn CausalLm> {
        Some(self)
    }
    fn as_vision(&self) -> Option<&dyn konyok_media::VisionEncoder> {
        self.vision.as_ref().map(|v| v as _)
    }
    fn trim_caches(&self) -> konyok_core::Bytes {
        super::mem::trim(self)
    }
    fn mem_status(&self) -> Option<serde_json::Value> {
        Some(super::mem::status(&self.bytes))
    }
}

impl CausalLm for PlanLm {
    fn device(&self) -> Option<&Mutex<Box<dyn DeviceDecode>>> {
        Some(&self.dev)
    }
    fn cache_layout(&self, schedule: &dyn LayerSchedule) -> Result<CacheLayout> {
        CacheLayout::for_schedule(
            &konyok_ir::build::cache_kinds(&self.g, self.kv_dtype),
            schedule,
        )
    }
    fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.as_ref()
    }
    fn forward(
        &self,
        batch: &ForwardBatch,
        caches: &mut [&mut dyn SequenceCache],
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<ForwardOutput> {
        let _ = (batch, caches, ctx);
        Err(Error::Unsupported(
            "PlanLm: requests run through CausalLm::device; the batched forward needs the device \
             encode layer (W2-13, W2-17)"
                .into(),
        ))
    }
    fn forward_verify(
        &self,
        tokens: &[TokenId],
        cache: &mut dyn SequenceCache,
        ctx: &mut ForwardCtx<'_>,
    ) -> Result<VerifyOutput> {
        let _ = (tokens, cache, ctx);
        Err(Error::Unsupported(
            "PlanLm: requests run through CausalLm::device; verification needs the device encode \
             layer (W2-13, W2-17)"
                .into(),
        ))
    }
}

#[cfg(test)]
#[path = "../../tests/it/common/plugged.rs"]
mod plugged;

#[cfg(test)]
mod tests {
    use super::{
        AUTO_SLOTS, Opts, POOL_ALIGN, PlanModel, TopsSelect, plugged, pool_positions,
        refuse_unused_precision, second_fits, slots_in,
    };
    use konyok_cache::kvpool::RegionPool;
    use konyok_mdf::{Limits, MdfRegistry, resolved::Sources};

    /// An open head is planned for what the model learns after opening it.
    #[test]
    fn a_precision_without_effect_is_refused() {
        for mode in [TopsSelect::Int8, TopsSelect::Half] {
            assert_eq!(refuse_unused_precision(mode), Ok(()));
        }
        for mode in [TopsSelect::HiLo, TopsSelect::HalfBig, TopsSelect::Off] {
            let why = refuse_unused_precision(mode).unwrap_err();
            assert!(
                why.contains(mode.name()) && why.contains("plan executor"),
                "{why}"
            );
        }
    }

    #[test]
    fn attachments_are_planned_for_what_the_model_is() {
        std::hint::black_box(konyok_models::__konyok_plugin_anchor());
        let source = plugged::header();
        let architecture = source.metadata().str("general.architecture").unwrap();
        let definition = MdfRegistry::require(architecture).unwrap().def();
        let document = konyok_mdf::yaml::parse(definition.yaml, &Limits::DEFAULT).unwrap();
        let tensors = konyok_mdf::tensors::index(source.as_ref()).unwrap();
        let sources = Sources::main(source.metadata().clone(), tensors);
        let resolved =
            konyok_mdf::resolve::resolve(document, &sources, &[], &Limits::DEFAULT).unwrap();
        let mut model = PlanModel::header(resolved, source, 64, 512).unwrap();
        let changes: [fn(&mut PlanModel); 3] = [
            |model| model.set_tops(true),
            |model| model.set_undo_rows(8),
            |model| model.set_call_rows(32),
        ];
        for change in changes {
            let old = model.ld.target();
            change(&mut model);
            assert_ne!(model.ld.target(), old);
            assert_eq!(model.att.parts.len(), 1);
            assert_eq!(model.att.parts[0].ld.target(), model.ld.target());
        }
    }

    #[test]
    fn slots_by_room() {
        let parts = [(0, 0, 4, 100), (0, 1, 0, 60), (3, 0, 6, 0)];
        let sequence = 10 * 32 + 160;
        assert!(second_fits(128 << 20, 64, Some(32 << 30)));
        assert!(!second_fits(128 << 20, 65, Some(32 << 30)));
        assert!(second_fits(128 << 20, AUTO_SLOTS, None));
        assert!(!second_fits(128 << 20, AUTO_SLOTS + 1, None));
        assert!(second_fits(0, 64, Some(0)), "no recurrent state");
        assert_eq!(slots_in(16 * sequence, &parts, 32, 8), Some(8));
        assert_eq!(slots_in(16 * sequence - 1, &parts, 32, 8), Some(7));
        assert_eq!(slots_in(u64::MAX, &parts, 32, 8), Some(8));
        assert_eq!(
            slots_in(sequence, &parts, 32, 8),
            Some(1),
            "all of the room"
        );
        assert_eq!(
            slots_in(sequence - 1, &parts, 32, 8),
            None,
            "no room for one"
        );
        assert_eq!(slots_in(0, &[], 32, 3), Some(3), "no state");
        assert_eq!(slots_in(u64::MAX, &[(0, 0, u64::MAX, 1)], 32, 8), Some(1));
    }

    fn planned(context: usize, slots: usize) -> PlanModel {
        std::hint::black_box(konyok_models::__konyok_plugin_anchor());
        let source = plugged::header();
        let options = Opts {
            n_ctx: context,
            slots,
            pool_ctx: slots * context,
            ..Opts::default()
        };
        let architecture = source.metadata().str("general.architecture").unwrap();
        let resolved = super::resolved(architecture, source.as_ref()).unwrap();
        PlanModel::load(resolved, source, options).unwrap()
    }

    /// The planned size grows with the context and the slots by the states they add.
    #[test]
    fn the_planned_size_holds_the_states() {
        let states =
            |model: &PlanModel| model.state_buffers().iter().map(|part| part.2).sum::<u64>();
        let small = planned(4096, 1);
        let rest = small.planned_bytes().unwrap() - states(&small);
        assert!(rest > 0);
        for (context, slots) in [(65_536, 1), (262_144, 1), (65_536, 3)] {
            let model = planned(context, slots);
            assert!(states(&model) >= (context * slots) as u64);
            let other = model.planned_bytes().unwrap() - states(&model);
            assert!(other >= rest, "{context} x {slots}: {other}, {rest}");
        }
    }

    /// Loads that choose their own size keep the estimate of the file. The size of fixed slots is
    /// planned, which needs the file itself: the header alone is an error, not `None`.
    #[test]
    fn only_fixed_slots_are_planned() {
        std::hint::black_box(konyok_models::__konyok_plugin_anchor());
        let source = plugged::header();
        let resolved = konyok_loader::arch::ResolvedArch {
            id: source
                .metadata()
                .str("general.architecture")
                .unwrap()
                .into(),
            family: konyok_loader::arch::ModelFamily::CausalLm,
            hparams: Default::default(),
            tensors: Default::default(),
            layers: Vec::new(),
        };
        let planned = |extra: serde_json::Value| {
            let options = konyok_graph::LoadOptions {
                n_ctx: 65_536,
                extra,
                ..Default::default()
            };
            super::planned_size(&konyok_graph::EstimateRequest {
                path: source.path(),
                source: source.as_ref(),
                resolved: &resolved,
                options: &options,
            })
        };
        for extra in [
            serde_json::Value::Null,
            serde_json::json!({"slots": "auto"}),
            serde_json::json!({"mem_budget": "24G"}),
            serde_json::json!({"slots": 1, "elastic": true}),
        ] {
            assert!(matches!(planned(extra.clone()), Ok(None)), "{extra}");
        }
        assert!(!matches!(
            planned(serde_json::json!({"slots": 1})),
            Ok(None)
        ));
    }

    /// Automatic slots on a Mac of 48 or 64 GB, with the sizes of Qwen4-35B-A3B: the load reserves the
    /// file's size, at least one slot fits in what that leaves, and all that was chosen fits together.
    #[test]
    fn automatic_slots_fit_a_small_mac() {
        const GIB: u64 = 1 << 30;
        let (file, in_memory, scratch) = (34 * GIB, 24 * GIB, 4 * GIB);
        let one = planned(65_536, 1);
        for (memory, free) in [(48, 44), (64, 46), (64, 56)] {
            let allowed = (free - memory / 8).min(memory * 3 / 4) * GIB;
            let slots = slots_in(allowed - file, one.seqs[0].parts(), 65_536, 8).unwrap();
            assert!(slots >= 1);
            let parts = planned(65_536, slots).state_buffers();
            let states: u64 = parts.iter().map(|part| part.2).sum();
            assert!(
                in_memory + scratch + states <= allowed,
                "{memory} GB, {slots} slots"
            );
        }
    }

    /// Every slot of a default pool grows to its context, and one slot does in the smallest pool.
    #[test]
    fn pools_hold_whole_regions() {
        for (asked, slots, context, full) in [
            (600, 2, 300, 2),
            (4096, 8, 512, 8),
            (700, 2, 300, 2),
            (300, 2, 300, 1),
            (1, 3, 1000, 1),
        ] {
            let cap = pool_positions(asked, slots, context);
            let mut pool = RegionPool::new(cap, POOL_ALIGN, slots);
            assert!(pool.cap() >= asked.min(cap), "{asked} asked");
            for slot in 0..full {
                assert!(pool.grow(slot, context).is_ok(), "{asked}: slot {slot}");
            }
        }
    }
}
