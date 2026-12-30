// SPDX-License-Identifier: Apache-2.0

//! W2-12 (device half) + W2-17 wiring: [`PlanDev`], the Metal device of a
//! [`crate::plan::PlanModel`] built from its [`PlanLoad`]s.
//!
//! Every reference a plan's kernels emit resolves against tables this device builds as the plans
//! come ([`CallDev::prepare`] before each call):
//!
//! * `W(i)`: entry `i` of the part's weight table, mapped no-copy over the weight files
//!   ([`super::map::map_weights`]), converted to `f32` (`Entry::F32`) or uploaded (`Entry::Made`);
//! * `Val(v, p)`: the plan's arena slot of the value part, laid out in one shared arena buffer
//!   that grows to the largest plan (plans run one at a time; no value outlives its call);
//! * `State(st, p)`: one table for every part (an attached part's ids offset,
//!   `crate::plan::state::PART_STATE`), sized by the caller (`PlanModel::state_buffers`: one
//!   sequence or the slots' pool, attached parts included), else at the part's `max_ctx`;
//! * `Scratch(i)`: the scratch buffer of the part's declaration `i` **by name**, shared by every
//!   part (the MTP head reads the trunk's `q.mtp.h`), grown to the largest declaration;
//! * `Io(io)`: the per-call host buffers, shared.
//!
//! The MSL library of each flavor the kernels asked formats of (`PlanLoad::fmts`) is assembled
//! ([`crate::plan::lib::assemble`]) and compiled, again when a later plan adds formats. Every
//! allocation joins one residency set. A call runs in an autorelease pool of its own: what Metal
//! hands out that way would otherwise stay until the thread ends.

use super::buf::{Buf, SharedEvent};
use super::ctx::{Ctx, Residency};
use super::enc::Enc;
use super::enc_dev::{Call, Held, encode, encode_ahead, host_bytes, host_slice};
use crate::plan::cx::PlanLoad;
use crate::plan::device::{CallDev, Hint, RegEntry};
use crate::plan::load::Entry;
use konyok_core::{Error, GgmlType, Result};
use konyok_ir::kernel::{BufId, BufRef, Encoder, Io, StepCx};
use konyok_ir::ty::SeqRows;
use konyok_plan::plan::Plan;
use objc2::rc::autoreleasepool;
use std::collections::{BTreeMap, HashMap};
use std::sync::PoisonError;

/// Arena slots start at multiples of this.
const ARENA_ALIGN: u64 = 256;
/// Shared events of the token pipeline (the kernels' `wait` / `signal` ids).
const EVENTS: usize = 4;

/// One part's tables (the model itself, or an attached part).
#[derive(Default)]
struct PartBufs {
    /// `W(i)`, mapped so far.
    w: Vec<Buf>,
    /// The selected plan's value parts: `(offset, bytes)` in the arena by value and part.
    vals: Vec<[(u64, u64); 2]>,
    /// Hinted value parts the selected plan's arena gives no slot (a value a host job or a
    /// later call reads): a buffer of their own.
    own: HashMap<(u32, u8), Buf>,
    /// The part's scratch declarations by index: their names.
    scratch: Vec<&'static str>,
}

/// What the references of the selected part resolve to.
#[derive(Default)]
struct Tables {
    parts: Vec<PartBufs>,
    cur: usize,
    arena: Option<Buf>,
    /// Every part's state, attached parts' ids offset (`crate::plan::state::PART_STATE`).
    state: HashMap<(u32, u8), Buf>,
    scratch: HashMap<&'static str, Buf>,
    io: HashMap<Io, Buf>,
    /// What a zero-length reference (an absent optional buffer) binds.
    none: Option<Buf>,
}

/// `b`'s range of `buf`: the reference's length clipped to the buffer (a value reference spans
/// the plan's widest row count; a plan of fewer rows has a smaller slot).
fn range(buf: &Buf, b: BufRef, cap: u64) -> Result<Buf> {
    let cap = cap.min(buf.len as u64);
    if b.off > cap {
        return Err(Error::Internal(format!(
            "{b:?}: offset past its {cap}-byte buffer"
        )));
    }
    let len = b.len.min(cap - b.off);
    Ok(buf.at(b.off as usize, len as usize))
}

impl Tables {
    fn part(&self) -> Result<&PartBufs> {
        self.parts
            .get(self.cur)
            .ok_or_else(|| Error::Internal(format!("plan device: part {} not prepared", self.cur)))
    }

    fn get(&self, b: BufRef) -> Result<Buf> {
        let r = self.lookup(b);
        match (&r, &self.none) {
            (Err(_), Some(none)) if b.len == 0 => Ok(none.at(0, 0)),
            _ => r,
        }
    }

    fn lookup(&self, b: BufRef) -> Result<Buf> {
        let p = self.part()?;
        match b.id {
            BufId::W(i) => {
                let w = p.w.get(i as usize).ok_or_else(|| {
                    Error::Internal(format!("{b:?}: weight {i} of {} mapped", p.w.len()))
                })?;
                range(w, b, u64::MAX)
            }
            BufId::Val(v, part) if p.own.contains_key(&(v, part)) => {
                range(&p.own[&(v, part)], b, u64::MAX)
            }
            BufId::Val(v, part) => {
                let &(off, bytes) = p
                    .vals
                    .get(v as usize)
                    .and_then(|x| x.get(part as usize))
                    .filter(|x| x.1 > 0)
                    .ok_or_else(|| {
                        let slot = p.vals.get(v as usize).map(|x| x[part as usize]);
                        Error::Internal(format!(
                            "{b:?}: no arena slot in the selected plan (offset, bytes: {slot:?}; \
                             not hinted by any kernel of the part)"
                        ))
                    })?;
                let a = self
                    .arena
                    .as_ref()
                    .ok_or_else(|| Error::Internal("plan device: no arena".into()))?;
                range(&a.at(off as usize, bytes as usize), b, bytes)
            }
            BufId::State(..) => {
                let BufId::State(st, part) = crate::plan::state::part_ref(self.cur, b).id else {
                    unreachable!("part_ref keeps the kind")
                };
                let s = self
                    .state
                    .get(&(st, part))
                    .ok_or_else(|| Error::Internal(format!("{b:?}: state not allocated")))?;
                range(s, b, u64::MAX)
            }
            BufId::Scratch(i) => {
                let name = p
                    .scratch
                    .get(i as usize)
                    .ok_or_else(|| Error::Internal(format!("{b:?}: scratch {i} not declared")))?;
                let s = self
                    .scratch
                    .get(name)
                    .ok_or_else(|| Error::Internal(format!("scratch {name}: not allocated")))?;
                range(s, b, u64::MAX)
            }
            BufId::Io(io) => {
                let s = self
                    .io
                    .get(&io)
                    .ok_or_else(|| Error::Internal(format!("{b:?}: io not allocated")))?;
                range(s, b, u64::MAX)
            }
        }
    }
}

/// Dispatches per command buffer of a call: the GPU starts on the first part while the host
/// encodes the rest.
const COMMIT_EVERY: usize = 64;

/// The Metal device of a plan model (see the module docs).
pub struct PlanDev {
    ctx: Ctx,
    events: Vec<SharedEvent>,
    t: Tables,
    /// The model's own state buffers `(state, part, bytes)`.
    initial_state: Vec<(u32, u8, u64)>,
    /// The library source compiled per flavor.
    libs: BTreeMap<&'static str, String>,
    /// The kept registers the next call starts from, and those the last call left.
    regs_in: Vec<RegEntry>,
    regs_out: Vec<RegEntry>,
    /// The next [`CallDev::run_seqs`] only encodes ([`CallDev::hold_next`]).
    hold: bool,
    held: Option<Held>,
    /// The committed encode-ahead, until [`CallDev::wait`].
    running: Option<Enc>,
    /// The stream the calls of a chain go to ([`CallDev::chain_begin`]).
    open: Option<Enc>,
    /// The formats of each flavor over every part prepared so far (a part's own load context
    /// holds only its own: the drafter's next to the trunk's in one library).
    fmts: BTreeMap<&'static str, crate::plan::cx::LibFmts>,
    /// Every allocation, kept resident (`None`: the load asked for none).
    residency: Option<Residency>,
    /// Bytes allocated (not mapped): arena, scratch, state, io, converted weights.
    pub allocated: u64,
    /// Bytes of weights mapped no-copy.
    pub mapped: u64,
    /// The weights made at load, by key: a part that makes the same weight (an attached
    /// drafter's copy of the trunk's embedding) shares the buffer when the bytes are equal.
    made: HashMap<String, Buf>,
}

// SAFETY: a `PlanDev` is used by one thread at a time (the model's device sits behind a `Mutex`, `PlanLm::dev`); Metal buffers and residency sets may be used from any thread, and the host views it hands out live only while that thread holds the device.
unsafe impl Send for PlanDev {}

impl std::fmt::Debug for PlanDev {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PlanDev({:?}, {} parts, {} MB allocated, {} MB mapped)",
            self.ctx,
            self.t.parts.len(),
            self.allocated >> 20,
            self.mapped >> 20
        )
    }
}

/// `f32` values of a vector weight stored as F32, F16 or BF16.
fn to_f32(t: &konyok_loader::source::RawTensor) -> Result<Vec<u8>> {
    let b = t.bytes.as_ref();
    let ty = t
        .ggml_type
        .ok_or_else(|| Error::Format(format!("{}: not a GGUF tensor (no ggml type)", t.name)))?;
    let v: Vec<f32> = if ty == GgmlType::F32 {
        return Ok(b.to_vec());
    } else if ty == GgmlType::F16 {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect()
    } else if ty == GgmlType::BF16 {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect()
    } else {
        return Err(Error::Unsupported(format!(
            "{}: a vector weight of ggml type {} is not converted to f32",
            t.name, ty.0
        )));
    };
    Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
}

impl PlanDev {
    /// The system's Metal device with the io buffers of `load` and the model's own state buffers
    /// `initial_state` (`PlanModel::state_buffers`); `residency`: every allocation stays resident.
    pub fn new(
        load: &PlanLoad,
        initial_state: Vec<(u32, u8, u64)>,
        residency: bool,
    ) -> Result<PlanDev> {
        let ctx = Ctx::new()?;
        let events = (0..EVENTS)
            .map(|_| ctx.event())
            .collect::<Result<Vec<_>>>()?;
        let mut d = PlanDev {
            ctx,
            events,
            t: Tables::default(),
            initial_state,
            libs: BTreeMap::new(),
            regs_in: Vec::new(),
            regs_out: Vec::new(),
            hold: false,
            held: None,
            running: None,
            open: None,
            fmts: BTreeMap::new(),
            residency: residency.then(Residency::default),
            allocated: 0,
            mapped: 0,
            made: HashMap::new(),
        };
        d.t.none = Some(d.alloc(16)?);
        for io in [Io::Tokens, Io::Uniforms, Io::Drafts, Io::Kept, Io::Chosen] {
            let b = d.alloc(load.io(io).len())?;
            d.t.io.insert(io, b);
        }
        d.commit_residency()?;
        Ok(d)
    }

    /// A zeroed shared buffer of `len` bytes, counted and made resident.
    fn alloc(&mut self, len: usize) -> Result<Buf> {
        let b = self.ctx.shared(len)?;
        self.allocated += b.len as u64;
        self.keep_resident(&b);
        Ok(b)
    }

    /// `old` (replaced by a larger buffer) is no longer kept resident.
    fn release(&mut self, old: &Buf) {
        self.allocated = self.allocated.saturating_sub(old.len as u64);
        if let Some(residency) = &mut self.residency {
            residency.remove(old);
        }
    }

    fn keep_resident(&mut self, b: &Buf) {
        if let Some(residency) = &mut self.residency {
            residency.add(b);
        }
    }

    fn commit_residency(&mut self) -> Result<()> {
        match &mut self.residency {
            Some(residency) => residency.commit(&self.ctx),
            None => Ok(()),
        }
    }

    /// Map, convert or upload the entries of `load`'s weight table that `part` has not yet.
    fn weights(&mut self, part: usize, load: &PlanLoad) -> Result<bool> {
        let table = &load.0.table;
        let from = self.t.parts[part].w.len();
        if from >= table.len() {
            return Ok(false);
        }
        let mut bufs: Vec<Option<Buf>> = vec![None; table.len() - from];
        let mut by_src: BTreeMap<&str, Vec<(usize, &str)>> = BTreeMap::new();
        for (i, (e, _)) in table.iter().enumerate().skip(from) {
            if let Entry::File { src, name } = e {
                by_src.entry(src).or_default().push((i, name));
            }
        }
        for (src, list) in by_src {
            let s = load.source(src).ok_or_else(|| {
                Error::Internal(format!("plan device: weight source {src:?} is not open"))
            })?;
            let names: Vec<String> = list.iter().map(|(_, n)| n.to_string()).collect();
            let mut m = super::map::map_weights(&self.ctx, s.as_ref(), &names, false)?;
            for (i, n) in list {
                let b = m
                    .remove(n)
                    .ok_or_else(|| Error::Internal(format!("weight {n}: not mapped")))?;
                self.mapped += b.len as u64;
                self.keep_resident(&b);
                bufs[i - from] = Some(b);
            }
        }
        for (i, (e, _)) in table.iter().enumerate().skip(from) {
            let bytes = match e {
                Entry::File { .. } => continue,
                Entry::Rows { src, name } => {
                    let s = load.source(src).ok_or_else(|| {
                        Error::Internal(format!("plan device: weight source {src:?} is not open"))
                    })?;
                    let table = super::map::map_rows(&self.ctx, s.as_ref(), name)?;
                    bufs[i - from] = Some(table);
                    continue;
                }
                Entry::F32 { src, name } => {
                    let s = load.source(src).ok_or_else(|| {
                        Error::Internal(format!("plan device: weight source {src:?} is not open"))
                    })?;
                    to_f32(&s.tensor(name)?)?
                }
                Entry::Made { key, bytes } => {
                    let made = bytes
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                        .ok_or_else(|| {
                            Error::Internal(format!("derived weight {key}: uploaded before"))
                        })?;
                    if made.is_empty() {
                        return Err(Error::Internal(format!(
                            "derived weight {key}: no bytes (planned header-only)"
                        )));
                    }
                    if let Some(b) = self.made.get(key).filter(|b| host_slice(b)[..] == made[..]) {
                        bufs[i - from] = Some(b.clone());
                        continue;
                    }
                    made
                }
            };
            let b = self.alloc(bytes.len())?;
            b.write(&bytes);
            if let Entry::Made { key, .. } = e {
                self.made.insert(key.clone(), b.clone());
            }
            bufs[i - from] = Some(b);
        }
        let w = &mut self.t.parts[part].w;
        for b in bufs {
            w.push(b.ok_or_else(|| Error::Internal("weight entry left unmapped".into()))?);
        }
        Ok(true)
    }

    /// The scratch buffers `load` declared, by name, at least as large as declared.
    fn scratch(&mut self, part: usize, load: &PlanLoad) -> Result<bool> {
        let declared = &load.decls().scratch;
        let mut grew = false;
        for &(name, bytes) in declared {
            let have = self.t.scratch.get(name).map_or(0, |b| b.len as u64);
            if have >= bytes.max(1) {
                continue;
            }
            let b = self.alloc(bytes as usize)?;
            if let Some(old) = self.t.scratch.remove(name) {
                b.write(&host_slice(&old)[..old.len.min(b.len)]);
                self.release(&old);
            }
            self.t.scratch.insert(name, b);
            grew = true;
        }
        self.t.parts[part].scratch = declared.iter().map(|d| d.0).collect();
        Ok(grew)
    }

    /// The state parts of `part` not allocated yet (an attached part's ids offset): sized by
    /// `initial_state` (the model's sequence or the slots' pool, attached parts included when they
    /// planned at load), else at the part's `max_ctx`.
    fn state(&mut self, part: usize, load: &PlanLoad) -> Result<bool> {
        let mut grew = false;
        for (st, p, per, fixed) in crate::plan::state::part_decls(part, &load.decls().state) {
            if self.t.state.contains_key(&(st, p)) {
                continue;
            }
            let bytes = match self.initial_state.iter().find(|s| (s.0, s.1) == (st, p)) {
                Some(s) => s.2,
                None if part == 0 => {
                    return Err(Error::Internal(format!(
                        "state {st} part {p}: declared after the model's state was sized"
                    )));
                }
                None => per
                    .checked_mul(load.max_ctx() as u64)
                    .and_then(|x| x.checked_add(fixed))
                    .ok_or_else(|| Error::Internal("state size overflows".into()))?,
            };
            let b = self.alloc(bytes as usize)?;
            self.t.state.insert((st, p), b);
            grew = true;
        }
        Ok(grew)
    }

    /// `plan`'s value parts laid out in the arena (grown when the plan needs more).
    fn arena(&mut self, part: usize, plan: &Plan, load: &PlanLoad) -> Result<bool> {
        let a = &plan.arena;
        let mut offs = Vec::with_capacity(a.bytes.len());
        let mut total = 0u64;
        for &b in &a.bytes {
            offs.push(total);
            total = total
                .checked_add(b.div_ceil(ARENA_ALIGN) * ARENA_ALIGN)
                .ok_or_else(|| Error::Internal("arena size overflows".into()))?;
        }
        let vals = a
            .slot
            .iter()
            .map(|s| {
                s.map(|i| match (offs.get(i as usize), a.bytes.get(i as usize)) {
                    (Some(&o), Some(&b)) => (o, b),
                    _ => (0, 0),
                })
            })
            .collect();
        self.t.parts[part].vals = vals;
        let mut grew = false;
        for &(v, p, _, rb) in &load.decls().hints {
            let slotted = a
                .slot
                .get(v as usize)
                .and_then(|s| s.get(p as usize))
                .is_some_and(|&i| i != u32::MAX);
            let rows = load.decls().rows_of(v, p, load.max_t());
            let want = rb.saturating_mul(rows).max(1);
            let have = self.t.parts[part]
                .own
                .get(&(v, p))
                .map_or(0, |b| b.len as u64);
            if slotted || have >= want {
                continue;
            }
            let b = self.alloc(want as usize)?;
            if let Some(old) = self.t.parts[part].own.insert((v, p), b) {
                self.release(&old);
            }
            grew = true;
        }
        let have = self.t.arena.as_ref().map_or(0, |b| b.len as u64);
        if have >= total {
            return Ok(grew);
        }
        let b = self.alloc(total as usize)?;
        if let Some(old) = self.t.arena.replace(b) {
            self.release(&old);
        }
        Ok(true)
    }

    /// The library of every flavor `load` holds formats of, compiled again when they changed.
    fn libraries(&mut self, load: &PlanLoad) -> Result<()> {
        for (flavor, f) in &load.0.fmts {
            let all = self.fmts.entry(flavor).or_default();
            /// Adds `from`'s new entries to `to`; whether any was new.
            fn union<T: PartialEq + Copy>(to: &mut Vec<T>, from: &[T]) -> bool {
                let n = to.len();
                for x in from {
                    if !to.contains(x) {
                        to.push(*x);
                    }
                }
                to.len() > n
            }
            let grew = union(&mut all.gemv, &f.gemv)
                | union(&mut all.glu, &f.glu)
                | union(&mut all.glu2, &f.glu2)
                | union(&mut all.down, &f.down);
            if !grew && self.libs.contains_key(flavor) {
                continue;
            }
            let src = crate::plan::lib::assemble(flavor, all);
            if self.libs.get(flavor) == Some(&src) {
                continue;
            }
            self.ctx.set_library(flavor, &src)?;
            self.libs.insert(flavor, src);
        }
        Ok(())
    }
}

/// A slot's reference of the pool for a sequence's own state reference.
type SlotMap<'a> = dyn Fn(usize, BufRef) -> Result<BufRef> + 'a;
/// Encodes one call's kernels.
type Emit<'a> = dyn FnMut(&mut dyn Encoder) -> Result<()> + 'a;

impl CallDev for PlanDev {
    /// The kernels are those of the plan, for this GPU; no tuner is asked.
    fn fixed_kernels(&self) -> Option<String> {
        Some(self.ctx.gpu())
    }
    fn memory(&self) -> konyok_plan::plan::Bytes {
        let state = self.t.state.values().map(|b| b.len as u64).sum();
        let arena = self.t.arena.as_ref().map_or(0, |b| b.len as u64);
        konyok_plan::plan::Bytes {
            mapped: self.mapped,
            copied: 0,
            arena,
            scratch: self.allocated.saturating_sub(arena).saturating_sub(state),
            state,
        }
    }
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        host_bytes(|b| self.t.get(b), b)
    }

    fn wants_plans(&self) -> bool {
        true
    }
    fn prepare(&mut self, part: usize, plan: &Plan, load: &PlanLoad) -> Result<()> {
        if self.t.parts.len() <= part {
            self.t.parts.resize_with(part + 1, PartBufs::default);
        }
        let mut grew = self.weights(part, load)?;
        grew |= self.scratch(part, load)?;
        grew |= self.state(part, load)?;
        grew |= self.arena(part, plan, load)?;
        self.libraries(load)?;
        for entry in &load.0.kernels {
            self.ctx.pso(entry)?;
        }
        if grew {
            self.commit_residency()?;
        }
        self.t.cur = part;
        Ok(())
    }

    fn select_part(&mut self, part: usize) {
        self.t.cur = part;
    }

    fn put_regs(&mut self, r: Vec<RegEntry>) {
        self.regs_in = r;
    }

    fn take_regs(&mut self) -> Vec<RegEntry> {
        std::mem::take(&mut self.regs_out)
    }

    fn run(&mut self, step: StepCx, hist: &[u32], emit: &mut Emit<'_>) -> Result<()> {
        self.run_slot(step, hist, &|b| Ok(b), emit)
    }

    fn batches(&self) -> bool {
        true
    }

    fn run_seqs(
        &mut self,
        step: StepCx,
        seqs: &[SeqRows],
        hists: &[&[u32]],
        hints: &[Hint],
        state: &SlotMap<'_>,
        emit: &mut Emit<'_>,
    ) -> Result<()> {
        let hold = std::mem::take(&mut self.hold);
        self.ahead_drop();
        super::enc_dev::check_seqs(seqs, hists)?;
        if !hold {
            self.wait()?;
        }
        let t = &self.t;
        let slot_map = |slot: usize, b: BufRef| t.get(state(slot, b)?);
        let call = Call::seqs(seqs, hints, &slot_map, hists);
        if hold {
            let call = call.regs(std::mem::take(&mut self.regs_in));
            let (ctx, events) = (&mut self.ctx, &self.events);
            self.held =
                autoreleasepool(|_| encode_ahead(ctx, events, step, &|b| t.get(b), call, emit))?;
            return Ok(());
        }
        self.regs_out = autoreleasepool(|_| {
            encode(
                &mut self.ctx,
                COMMIT_EVERY,
                &self.events,
                step,
                &|b| t.get(b),
                call.regs(std::mem::take(&mut self.regs_in)),
                self.open.as_mut(),
                emit,
            )
        })?;
        Ok(())
    }

    fn chain_begin(&mut self) -> Result<bool> {
        self.ahead_drop();
        self.wait()?;
        self.open = Some(Enc::new(&self.ctx, COMMIT_EVERY));
        Ok(true)
    }

    fn chain_end(&mut self) -> Result<()> {
        match self.open.take() {
            Some(mut enc) => autoreleasepool(|_| enc.finish()).map(|_| ()),
            None => Ok(()),
        }
    }

    fn hold_next(&mut self) -> bool {
        self.hold = true;
        true
    }

    fn held(&self) -> bool {
        self.held.is_some()
    }

    fn ahead_commit(&mut self) -> Result<Vec<RegEntry>> {
        self.wait()?;
        let Some(Held {
            mut enc,
            host,
            regs,
        }) = self.held.take()
        else {
            return Err(Error::Internal("plan device: no held call".into()));
        };
        if let Err(e) = host.run() {
            enc.discard();
            return Err(e);
        }
        autoreleasepool(|_| enc.commit());
        self.running = Some(enc);
        Ok(regs)
    }

    fn ahead_drop(&mut self) {
        if let Some(mut held) = self.held.take() {
            autoreleasepool(|_| held.enc.discard());
        }
    }

    fn wait(&mut self) -> Result<()> {
        match self.running.take() {
            Some(mut enc) => autoreleasepool(|_| enc.finish()).map(|_| ()),
            None => Ok(()),
        }
    }

    fn run_slot(
        &mut self,
        step: StepCx,
        hist: &[u32],
        map: &dyn Fn(BufRef) -> Result<BufRef>,
        emit: &mut Emit<'_>,
    ) -> Result<()> {
        self.ahead_drop();
        self.wait()?;
        let t = &self.t;
        let call = Call::of(hist).regs(std::mem::take(&mut self.regs_in));
        self.regs_out = autoreleasepool(|_| {
            encode(
                &mut self.ctx,
                COMMIT_EVERY,
                &self.events,
                step,
                &|b| t.get(map(b)?),
                call,
                self.open.as_mut(),
                emit,
            )
        })?;
        Ok(())
    }
}
