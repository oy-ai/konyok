// SPDX-License-Identifier: Apache-2.0

//! Task W2-17 (S): [`DeviceDecode`] for [`PlanModel`] (`ds 1256–1302`: uniforms, drafts, kept
//! rows, `verify_cap`).
//!
//! A call writes its host inputs (`Io::Tokens`: one `u32` per row; `Io::Uniforms`: two `f32`
//! per row or pipelined step, at most [`UNI_MAX`] rows; `Io::Drafts`: one `i32` per row, the
//! draft row `j` checks, `-1` none), runs the plan of its class on the [`CallDev`], and reads
//! the outputs of its wanted rows in `want` order (`Io::Chosen`: the device-chosen token,
//! `i32`; `Io::Kept`: whether the row kept its draft, `i32`; the logits value's part 0: `f32`
//! rows of the vocabulary). Slots (BAT-04,  §3): after
//! [`PlanModel::with_slots`] every slot is a whole sequence ([`DeviceDecode::select`]) whose
//! state is its region of one pool; a call of a slot grows the region first
//! ([`RegionPool::grow`], the moves applied while the device is idle) and runs through
//! [`CallDev::run_slot`]. One sequence keeps [`CallDev::run`] and its bytes. BAT-07:
//! [`DeviceDecode::verify_many`] runs the verifies of several slots of one sampling chain as one
//! plan call ([`verify_batch`], [`CallDev::run_seqs`], [`verify_split`]); `draft_many` keeps its
//! serial default.

use super::cx::PlanLoad;
use super::run::{CallKind, PlanModel, plan_of};
use super::state::StatesOf;
#[cfg(doc)]
use konyok_cache::kvpool::RegionPool;
use konyok_core::{Bytes, Error, ErrorKind, Result};
use konyok_graph::{
    DeviceDecode, DeviceSampling, DraftSrc, ResumeCounters, SectionLayout, Snap, Verified,
    VerifyCall,
};
use konyok_ir::kernel::{BufId, BufRef, Encoder, HostIo, Io, RowChains, StepCx};
use konyok_ir::ty::{Dim, SeqRows};
use konyok_ir::{CallClass, SeqBucket, TBucket};
use konyok_mdf::resolved::AttrVal;
use konyok_mdf::schema::AttachKind;
use konyok_plan::plan::Plan;
use konyok_tokenizer::TokenId;
use std::collections::BTreeMap;

/// Rows of a forward whose kernels take the per-token GEMV path (`ds GEMV_T`): a verify of more
/// rows would not compute what one-token steps compute.
pub const GEMV_T: usize = 8;
/// Rows (or pipelined steps) the uniforms buffer holds (`ds UNI_MAX`).
pub const UNI_MAX: usize = 4096;
/// Rows the drafts buffer holds (`ds set_drafts`).
pub const DRAFTS_MAX: usize = 64;

/// A value part's bytes per row (`Decls.hints`: value, part, hint, bytes per row).
pub type Hint = (konyok_ir::ty::ValId, u8, &'static str, u64);

/// The device a [`PlanModel`] runs its calls on: host views of the plan's buffers between
/// calls, and one encoded, committed and finished call (`crate::metal::plan_dev::PlanDev`; a
/// test may use a host twin).
pub trait CallDev: Send + std::fmt::Debug {
    /// The host bytes of `b` (shared storage; the device is idle between calls). Panics on a
    /// reference the plan's tables do not hold.
    fn bytes(&mut self, b: BufRef) -> &mut [u8];
    /// Encode one call of `step` (`emit` gets the device's encoder; `hist` is the sequence's
    /// token history, the current rows included), commit it and wait.
    fn run(
        &mut self,
        step: StepCx,
        hist: &[u32],
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()>;
    /// [`DeviceDecode::fixed_kernels`]. Default: a tuner picks them.
    fn fixed_kernels(&self) -> Option<String> {
        None
    }
    /// The memory the device holds for the model. Default: none.
    fn memory(&self) -> konyok_plan::plan::Bytes {
        konyok_plan::plan::Bytes::default()
    }
    /// BAT-07: whether [`CallDev::run_seqs`] runs several sequences in one call (a device that
    /// says no gets its slots' verifies one after the other). Default: no.
    fn batches(&self) -> bool {
        false
    }
    /// BAT-07: one call over the rows of several sequences (`seqs` in row order, `hists[i]`
    /// the token history of `seqs[i]`): the encoder's [`Encoder::seqs`] are `seqs`, a focused
    /// `Val` reference is shifted by its sequence's first row (`hints`: the plan's bytes per
    /// row, `Decls.hints`), and a focused `State` reference is the slot's (`state(slot, r)`, as
    /// [`CallDev::run_slot`]'s map). Default: one sequence through [`CallDev::run_slot`].
    #[allow(clippy::too_many_arguments)]
    fn run_seqs(
        &mut self,
        step: StepCx,
        seqs: &[SeqRows],
        hists: &[&[u32]],
        hints: &[Hint],
        state: &dyn Fn(usize, BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        let _ = hints;
        match (seqs, hists) {
            ([s], [h]) => {
                let slot = s.slot;
                self.run_slot(step, h, &|b| state(slot, b), emit)
            }
            (s, _) => Err(Error::Unsupported(format!(
                "device: one call over {} sequences ({} histories)",
                s.len(),
                hists.len()
            ))),
        }
    }
    /// Encode-ahead ( §9.3b): the next [`CallDev::run_seqs`] only encodes.
    /// Its command stream, kept registers and host writes are held until
    /// [`CallDev::ahead_commit`] or [`CallDev::ahead_drop`], so the host encodes a call while the
    /// device runs the one before. The call's own tokens are placeholders then, in the history
    /// too: a kernel takes them from [`Io::Tokens`], which the commit writes. `false` (the
    /// default): the device cannot hold a call.
    fn hold_next(&mut self) -> bool {
        false
    }
    /// Whether the [`CallDev::run_seqs`] after [`CallDev::hold_next`] is held. `false`: nothing is
    /// held and nothing ran (the call needs the device's results while it encodes).
    fn held(&self) -> bool {
        false
    }
    /// Starts the held call (its host writes, then its commit); its kept registers.
    /// [`CallDev::wait`] waits for it.
    fn ahead_commit(&mut self) -> Result<Vec<RegEntry>> {
        Err(Error::Internal("device: no held call".into()))
    }
    /// Drops the held call unrun.
    fn ahead_drop(&mut self) {}
    /// Waits for the call [`CallDev::ahead_commit`] started, if any.
    fn wait(&mut self) -> Result<()> {
        Ok(())
    }
    /// The calls up to [`CallDev::chain_end`] are encoded one behind the other into one stream and
    /// not waited for: each sees what the ones before it write, the host sees none of it yet.
    /// Everything they need is prepared before the first. `Ok(false)` (the default): the device
    /// runs one call at a time.
    fn chain_begin(&mut self) -> Result<bool> {
        Ok(false)
    }
    /// Runs what the calls since [`CallDev::chain_begin`] encoded, and waits for it.
    fn chain_end(&mut self) -> Result<()> {
        Ok(())
    }
    fn prepare(&mut self, part: usize, plan: &Plan, load: &PlanLoad) -> Result<()> {
        let _ = (part, plan, load);
        Ok(())
    }
    /// The device runs the plans ([`CallDev::prepare`] needs them built before each call).
    /// Default: no (a device that records or replays calls never reads them).
    fn wants_plans(&self) -> bool {
        false
    }
    /// The registers the next call starts from: each sequence's kept registers
    /// ([`SEQ_REG`]; `None`: the call's own sequence when nothing is focused). Default: ignored
    /// (a device whose registers start at zero every call).
    fn put_regs(&mut self, r: Vec<RegEntry>) {
        let _ = r;
    }
    /// The kept registers ([`SEQ_REG`]) as the last call left them.
    fn take_regs(&mut self) -> Vec<RegEntry> {
        Vec::new()
    }
    /// Resolve host views against `part`'s tables (see [`CallDev::prepare`]). Default: nothing.
    fn select_part(&mut self, part: usize) {
        let _ = part;
    }
    /// BAT-04. [`CallDev::run`] for one slot of a pool: every `BufId::State` reference the plan
    /// emits is the sequence's own (rows from 0, its fixed tail after `max_ctx` rows) and
    /// `state` turns it into the pool's ([`super::state::Seq::map`]); everything else as `run`.
    /// Default: a device without slots.
    fn run_slot(
        &mut self,
        step: StepCx,
        hist: &[u32],
        state: &dyn Fn(BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        let _ = (step, hist, state, emit);
        Err(Error::Unsupported(
            "this device keeps one sequence (no slot views)".into(),
        ))
    }
}

/// Registers under this prefix belong to the sequence, not the call: a call starts from the
/// values its sequence's last call left (the q family's conv-history `flip`, a pending
/// rollback), a fresh sequence from zeros. Every other register is zero at call start.
pub const SEQ_REG: &str = "seq.";
/// The pending rollback of a sequence (`[keep, 0, ..]`, 0: none): the driver's truncate into its
/// last call writes it, the next call's prologue restores the recurrent state to the state after
/// row `keep - 1` of that call (snapshots) and clears it.
pub const SEQ_RB: &str = "seq.rb";
/// A kept register: (focused slot or `None`, key, value).
pub type RegEntry = (Option<usize>, &'static str, [u64; 6]);

/// [`Snap::meta`]'s last word when the last section holds the kept registers (`seq.regs`).
const REGS_TAG: u64 = 0x7365_712e_7265_6773;

/// The word of [`Snap::meta`] before the prefill chunk, the positions whole chunks from 0 made
/// (`[tag, chunk, grid]`); the section after the state parts is then the token history.
const TOKENS_TAG: u64 = 0x7365_712e_746f_6b73;

/// The memory pool the checkpoints are charged to ([`konyok_memguard`]).
const HOST_POOL: &str = "host";

/// The kept registers as a snapshot section: per register its key's length (u16), key, value.
fn regs_bytes(r: &BTreeMap<&'static str, [u64; 6]>) -> Vec<u8> {
    let mut b = Vec::new();
    for (k, v) in r {
        b.extend_from_slice(&(k.len() as u16).to_le_bytes());
        b.extend_from_slice(k.as_bytes());
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    b
}

/// [`regs_bytes`] back; keys are interned (a handful per model).
fn regs_of(b: &[u8]) -> Result<BTreeMap<&'static str, [u64; 6]>> {
    static KEYS: std::sync::Mutex<BTreeMap<String, &'static str>> =
        std::sync::Mutex::new(BTreeMap::new());
    let bad = || Error::InvalidInput("snapshot: malformed register section".into());
    let mut out = BTreeMap::new();
    let mut i = 0;
    while i < b.len() {
        let n = u16::from_le_bytes(
            b.get(i..i + 2)
                .ok_or_else(bad)?
                .try_into()
                .map_err(|_| bad())?,
        ) as usize;
        i += 2;
        let k = std::str::from_utf8(b.get(i..i + n).ok_or_else(bad)?).map_err(|_| bad())?;
        if !k.starts_with(SEQ_REG) {
            return Err(bad());
        }
        i += n;
        let mut v = [0u64; 6];
        for x in &mut v {
            *x = u64::from_le_bytes(
                b.get(i..i + 8)
                    .ok_or_else(bad)?
                    .try_into()
                    .map_err(|_| bad())?,
            );
            i += 8;
        }
        let mut keys = KEYS
            .lock()
            .map_err(|_| Error::Internal("register keys".into()))?;
        let k: &'static str = match keys.get(k) {
            Some(&s) => s,
            None => {
                let s: &'static str = Box::leak(k.to_owned().into_boxed_str());
                keys.insert(k.to_owned(), s);
                s
            }
        };
        out.insert(k, v);
    }
    Ok(out)
}

/// The device side of a [`PlanModel`]: its device (`None`: header only) and, per slot, the
/// request's sampling chain, the last chosen token and the token history.
pub(crate) struct DevState {
    pub(crate) dev: Option<Box<dyn CallDev>>,
    pub(super) per: Vec<SlotDev>,
    /// Target forwards run so far (a forward overwrites the trunk rows an MTP draft reads).
    pub(super) epoch: u64,
    /// Checkpoints that were not taken and idle sequences that were dropped.
    counters: ResumeCounters,
    /// Reusable bytes of the token, uniform and draft uploads of a call: the decode loop no
    /// longer allocates a scratch vector per call once the capacity has grown.
    scratch: Vec<u8>,
    /// What the call the device holds was encoded for ([`CallDev::hold_next`]; `None`: nothing
    /// usable is held).
    pub(super) ahead: Option<Ahead>,
    /// The device could not hold a call of this model: do not encode one twice again.
    no_ahead: bool,
}

/// Everything a held call was encoded for that its commit does not write.
#[derive(Debug, PartialEq)]
pub(super) struct Ahead {
    seqs: Vec<AheadSeq>,
    sampling: RowChains,
    fast: bool,
}

/// One sequence of [`Ahead`].
#[derive(Debug, PartialEq)]
struct AheadSeq {
    slot: usize,
    first: usize,
    /// The slot's region: base, positions.
    region: Option<(usize, usize)>,
    /// The kept registers its call starts from.
    regs: BTreeMap<&'static str, [u64; 6]>,
}

/// One slot's side of [`DevState`].
#[derive(Debug, Default)]
pub(super) struct SlotDev {
    samp: Option<DeviceSampling>,
    chosen: TokenId,
    pub(super) hist: Vec<u32>,
    /// The slot's rows of the last target forward that ran them.
    pub(super) fwd: Option<Fwd>,
    /// The sequence's kept registers ([`SEQ_REG`]).
    regs: BTreeMap<&'static str, [u64; 6]>,
    /// The slot's request drafts from the MTP head: its forwards fill the head's state. A
    /// sequence that starts anew does not until it is told to or drafts.
    pub(super) drafts: bool,
    /// The tokens the last forward chose after the slot's last rows in it (the last: after the last).
    pub(super) picks: Vec<TokenId>,
    /// The token after the next prefill's rows ([`DeviceDecode::prefill_next`]).
    next: Option<TokenId>,
    /// Positions `[0, grid)` came from whole prefill chunks from 0: what a prefill of any prompt
    /// that starts with these tokens computes for them, bit for bit.
    grid: usize,
    /// Positions the slot may have written since it was last cleared.
    pub(super) high: usize,
    /// The recurrent states before the last chunk of the slot's prompt.
    checkpoint: Checkpoint,
    /// No request runs on the slot.
    pub(super) idle: bool,
    /// Positions of its region no other slot may take, whether it has written them or not
    /// ([`DeviceDecode::claim`]; 0: only what it holds).
    claim: usize,
}

impl SlotDev {
    /// Whether the sequence may go to make room for another slot's.
    fn droppable(&self) -> bool {
        self.idle && self.claim == 0
    }
}

/// A host copy of a slot's recurrent states at a position its rows still hold: a request whose
/// prompt goes on from there resumes at it, whatever the slot decoded since. One is enough: the
/// next prompt of a conversation holds the whole prompt before it.
#[derive(Debug, Default)]
struct Checkpoint {
    /// 0: none.
    pos: usize,
    states: Vec<Vec<u8>>,
    regs: BTreeMap<&'static str, [u64; 6]>,
    /// The charge of `states`, kept with the buffers.
    ticket: Option<konyok_memguard::Ticket>,
}

/// BAT-07: where a slot's rows sit in a target forward's row-indexed outputs (the MTP trunk rows
/// `q.mtp.h`): the forward (`DevState::epoch`), its first row there, position, rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Fwd {
    pub(super) epoch: u64,
    pub(super) first_row: usize,
    pub(super) start: usize,
    pub(super) nr: usize,
    /// Rows of the slot's forwards before it that still lie right before `first_row`, position by
    /// position ([`PlanModel::pile`]).
    pub(super) behind: usize,
    /// Leading rows, those behind it first, that the MTP head's state holds already, and the token it
    /// paired the last of them with.
    pub(super) filled: usize,
    pub(super) after: TokenId,
}

impl Fwd {
    /// The first position whose row is there.
    pub(super) fn held_from(&self) -> usize {
        self.start - self.behind
    }

    /// The end of the positions whose rows are there.
    pub(super) fn end(&self) -> usize {
        self.start + self.nr
    }

    /// The row of position `at` in the forward's outputs (`None`: not one of the slot's rows).
    pub(super) fn row_of(&self, at: usize) -> Option<usize> {
        let place = at.checked_sub(self.held_from())?;
        (at < self.end()).then_some(self.first_row - self.behind + place)
    }
}

impl Default for DevState {
    fn default() -> Self {
        DevState {
            dev: None,
            per: vec![SlotDev::default()],
            epoch: 0,
            counters: ResumeCounters::default(),
            scratch: Vec::new(),
            ahead: None,
            no_ahead: false,
        }
    }
}

impl DevState {
    /// `n` empty slots.
    pub(crate) fn reset_slots(&mut self, n: usize) {
        self.per = (0..n.max(1)).map(|_| SlotDev::default()).collect();
        self.ahead = None;
    }
    /// A target forward ran (`rows`: each slot's rows in it, as `(slot, first_row, start, nr)`); the
    /// rows of every earlier forward are gone.
    fn forward(&mut self, rows: &[(usize, usize, usize, usize)]) {
        self.epoch += 1;
        for &(slot, first_row, start, nr) in rows {
            if let Some(sd) = self.per.get_mut(slot) {
                sd.fwd = Some(Fwd {
                    epoch: self.epoch,
                    first_row,
                    start,
                    nr,
                    behind: 0,
                    filled: 0,
                    after: 0,
                });
                sd.picks.clear();
            }
        }
    }
}

impl std::fmt::Debug for DevState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DevState")
            .field("dev", &self.dev)
            .field("slots", &self.per.len())
            .field(
                "chosen",
                &self.per.iter().map(|s| s.chosen).collect::<Vec<_>>(),
            )
            .field(
                "hist",
                &self.per.iter().map(|s| s.hist.len()).collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// [`HostIo`] over a [`CallDev`] and the token history (the state snapshots).
struct HostOf<'a> {
    dev: &'a mut dyn CallDev,
    hist: &'a [u32],
}

impl HostIo for HostOf<'_> {
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        self.dev.bytes(b)
    }
    fn history(&self) -> &[u32] {
        self.hist
    }
}

fn io(io: Io, n: usize, elem: usize) -> BufRef {
    BufRef {
        id: BufId::Io(io),
        off: 0,
        len: (n * elem) as u64,
    }
}

pub(super) fn no_dev() -> Error {
    Error::Unsupported("plan model without a device (header only)".into())
}

fn int(a: &AttrVal) -> Option<i64> {
    match a {
        AttrVal::Val(v) => v.as_i64(),
        AttrVal::Lit(_) => None,
    }
}

/// The call class of `nt` rows (`chain`: a verify).
pub fn class_of(nt: usize, chain: bool) -> CallClass {
    CallClass {
        t: match nt {
            0 | 1 => TBucket::One,
            2..=GEMV_T => TBucket::Few,
            _ => TBucket::Many,
        },
        seqs: SeqBucket::One,
        tapped: false,
        adapters: false,
        chain,
        replay: false,
    }
}

impl PlanModel {
    /// Run calls on `dev` from now on (the sequence is not changed).
    pub fn set_device(&mut self, dev: Box<dyn CallDev>) {
        self.dev.dev = Some(dev);
        self.dev.ahead = None;
        self.dev.no_ahead = false;
    }

    /// [`Opts::encode_ahead`](super::opts::Opts::encode_ahead) of the calls from here on.
    pub fn set_encode_ahead(&mut self, enabled: bool) {
        self.opts.encode_ahead = enabled;
        self.dev.ahead = None;
    }

    /// [`Opts::exact`](super::opts::Opts::exact) of the calls from here on.
    pub fn set_exact(&mut self, enabled: bool) {
        self.opts.exact = enabled;
        self.dev.ahead = None;
    }

    /// [`Opts::exact_layers`](super::opts::Opts::exact_layers) of the calls from here on.
    pub fn set_exact_layers(&mut self, layers: u32) {
        self.opts.exact_layers = layers;
        self.dev.ahead = None;
    }

    /// Whether the step after the last one is encoded and held for its tokens.
    pub fn holds_step(&self) -> bool {
        self.dev.ahead.is_some() && self.dev.dev.as_ref().is_some_and(|dev| dev.held())
    }

    /// Hand every plan built so far to the device ([`CallDev::prepare`]: weights mapped,
    /// buffers allocated), the model's own last.
    pub fn prepare_all(&mut self) -> Result<()> {
        let Some(mut dev) = self.dev.dev.take() else {
            return Ok(());
        };
        let r = (|| {
            for (pi, p) in self.att.parts.iter().enumerate() {
                for plan in &p.plans {
                    dev.prepare(1 + pi, plan, &p.ld)?;
                }
            }
            for plan in &self.plans {
                dev.prepare(0, plan, &self.ld)?;
            }
            dev.select_part(0);
            Ok(())
        })();
        self.dev.dev = Some(dev);
        r
    }

    /// The memory the device holds: the weights, the states of every slot, arena and scratch
    /// (nothing without a device).
    pub fn memory(&self) -> konyok_plan::plan::Bytes {
        self.dev
            .dev
            .as_deref()
            .map(CallDev::memory)
            .unwrap_or_default()
    }

    /// The selected slot's device side.
    pub(super) fn sd(&mut self) -> &mut SlotDev {
        &mut self.dev.per[self.cur]
    }

    /// BAT-04. The selected slot's region holds `need` positions: grow it in the pool and apply
    /// the moves to every slot's state on `dev` (idle between calls); every sequence's view
    /// follows its region. Nothing without a pool.
    pub(super) fn reserve(&mut self, dev: &mut dyn CallDev, need: usize) -> Result<()> {
        let Some(pool) = self.pool.as_ref() else {
            return Ok(());
        };
        let view = self.seq().view();
        let ready = |r: &konyok_cache::kvpool::Region| {
            r.len >= need && (r.base, r.len) == (view.base, view.len)
        };
        if pool.region(self.cur).as_ref().is_some_and(ready) {
            return Ok(());
        }
        let before: Vec<Option<konyok_cache::kvpool::Region>> =
            (0..pool.slots()).map(|i| pool.region(i)).collect();
        let grown = self.grow(dev, need);
        let Some(pool) = self.pool.as_ref() else {
            return Ok(());
        };
        let moves = match grown {
            Ok(moves) => moves,
            Err(e) => {
                for (slot, seq) in self.seqs.iter_mut().enumerate() {
                    if let Some(region) = pool.region(slot) {
                        seq.set_region(region);
                    }
                }
                return Err(e);
            }
        };
        let mut io = HostOf { dev, hist: &[] };
        self.seqs[self.cur].apply_moves(&mut io, &moves);
        for (i, s) in self.seqs.iter_mut().enumerate() {
            let Some(r) = pool.region(i) else { continue };
            s.set_region(r);
            let old = before.get(i).copied().flatten();
            if old.is_some_and(|o| o.base == r.base && o.len == r.len) {
                continue;
            }
            let from = if old.is_some_and(|o| o.base == r.base) {
                old.map_or(0, |o| o.len.min(r.len)).max(r.live)
            } else {
                r.live
            };
            s.zero_pool(&mut io, r.base + from, r.base + r.len);
        }
        Ok(())
    }

    /// [`RegionPool::grow`] of the selected slot. When the pool is full, the other slots first
    /// give back the positions they neither use nor claim ([`DeviceDecode::claim`]); then the
    /// sequences of idle slots ([`DeviceDecode::set_idle`]) without a claim are dropped, the least
    /// recently run first, as long as that can make the room.
    fn grow(
        &mut self,
        dev: &mut dyn CallDev,
        need: usize,
    ) -> Result<Vec<konyok_cache::kvpool::Move>> {
        let full = || Error::Internal("the slots' pool is gone".into());
        let pool = self.pool.as_mut().ok_or_else(full)?;
        let refused = match pool.grow(self.cur, need) {
            Err(e) if e.kind() == ErrorKind::OutOfMemory => e,
            done => return done,
        };
        let mut busy = need.next_multiple_of(pool.align());
        for slot in (0..pool.slots()).filter(|&slot| slot != self.cur) {
            pool.shrink(slot, self.dev.per[slot].claim);
            if !self.dev.per[slot].droppable() {
                busy += pool.region(slot).map_or(0, |r| r.len);
            }
        }
        if busy > pool.cap() {
            return Err(refused);
        }
        loop {
            let pool = self.pool.as_mut().ok_or_else(full)?;
            match pool.grow(self.cur, need) {
                Err(e) if e.kind() == ErrorKind::OutOfMemory => {}
                done => return done,
            }
            let oldest = (0..pool.slots())
                .filter(|&slot| slot != self.cur && self.dev.per[slot].droppable())
                .filter(|&slot| pool.region(slot).is_some())
                .min_by_key(|&slot| self.dev.per[slot].fwd.map_or(0, |f| f.epoch));
            let Some(oldest) = oldest else {
                return Err(refused);
            };
            let selected = std::mem::replace(&mut self.cur, oldest);
            self.clear_on(dev);
            self.cur = selected;
            if let Some(pool) = self.pool.as_mut() {
                pool.free(oldest);
            }
            self.seqs[oldest].set_region(konyok_cache::kvpool::Region {
                base: 0,
                len: 0,
                live: 0,
            });
            self.dev.counters.dropped += 1;
        }
    }

    /// Whether the sequence holds a recurrent state ([`super::state::Seq::recurrent`]).
    fn recurrent(&self) -> bool {
        self.seq().recurrent()
    }

    /// The selected slot as a fresh sequence at position 0: every state zero, nothing left of
    /// what a call could read before it writes it, no kept registers, no checkpoint.
    fn clear_state(&mut self) {
        self.dev.ahead = None;
        let mut dev = self.dev.dev.take();
        match dev.as_deref_mut() {
            Some(dev) => self.clear_on(dev),
            None => self.forget(0),
        }
        self.dev.dev = dev;
    }

    /// [`PlanModel::clear_state`] on `dev` (taken out of the model).
    fn clear_on(&mut self, dev: &mut dyn CallDev) {
        dev.select_part(0);
        let written = self.written();
        let mut io = HostOf { dev, hist: &[] };
        if let Err(e) = self.seqs[self.cur].wipe(&mut io, 0, written, true) {
            eprintln!("konyok-exec: slot {}: state not cleared: {e}", self.cur);
        }
        self.sd().regs.clear();
        self.sd().fwd = None;
        self.sd().high = 0;
        self.forget(0);
    }

    /// Positions the selected slot may have written: its calls', and the drafts after them.
    fn written(&self) -> usize {
        (self.dev.per[self.cur].high + DRAFTS_MAX).min(self.opts.n_ctx)
    }

    /// The selected sequence holds positions `[0, pos)` from here on: its history, what it knows
    /// about them and the pool follow.
    fn forget(&mut self, pos: usize) {
        self.seq_mut().truncate(pos);
        let chunk = self.opts.ubatch.max(1);
        let slot = self.sd();
        slot.hist.truncate(pos);
        slot.grid = slot.grid.min(pos / chunk * chunk);
        if let Some(f) = slot.fwd.as_mut() {
            f.filled = f.filled.min(pos.saturating_sub(f.held_from() + 1));
        }
        if slot.checkpoint.pos > pos {
            slot.checkpoint.pos = 0;
        }
        self.sync_live();
    }

    /// Whether the selected sequence's last rows wait for their rollback ([`SEQ_RB`]): its states
    /// are then not those of its end.
    fn rolls_back(&self) -> bool {
        self.dev.per[self.cur]
            .regs
            .get(SEQ_RB)
            .is_some_and(|r| r[0] != 0)
    }

    /// Whether a snapshot at `hi` is of the sequence's end while that waits for its rollback, and
    /// not of the checkpoint.
    fn exports_undo(&self, hi: usize) -> bool {
        hi == self.pos() && self.rolls_back() && self.dev.per[self.cur].checkpoint.pos != hi
    }

    /// Before the last chunk of a prompt: keep the recurrent states of the selected slot when its
    /// position is one a fresh prefill passes through.
    fn take_checkpoint(&mut self) -> Result<()> {
        let pos = self.pos();
        let slot = &self.dev.per[self.cur];
        if pos == 0
            || slot.grid != pos
            || slot.checkpoint.pos == pos
            || !self.recurrent()
            || self.rolls_back()
            || !self.seq().whole_blocks(pos)
        {
            return Ok(());
        }
        let bytes = self.seq().state_bytes();
        let mut kept = std::mem::take(&mut self.sd().checkpoint);
        kept.pos = 0;
        if kept.ticket.is_none() {
            match konyok_memguard::MemGuard::global().admit(
                "prompt checkpoint",
                HOST_POOL,
                Bytes(bytes),
            ) {
                Ok(ticket) => kept.ticket = Some(ticket),
                Err(e) => {
                    self.dev.counters.refused += 1;
                    eprintln!("konyok-exec: prompt checkpoint at {pos} skipped: {e}");
                    return Ok(());
                }
            }
        }
        let dev = self.dev.dev.as_deref_mut().ok_or_else(no_dev)?;
        dev.select_part(0);
        self.seqs[self.cur].save_states(&mut HostOf { dev, hist: &[] }, &mut kept.states)?;
        kept.regs.clone_from(&self.sd().regs);
        kept.pos = pos;
        self.sd().checkpoint = kept;
        Ok(())
    }

    /// The selected slot at its checkpoint when that is at most `pos`, else at 0.
    fn back_to_checkpoint(&mut self, pos: usize) {
        let kept = std::mem::take(&mut self.sd().checkpoint);
        let at = kept.pos;
        let restored = at > 0 && at <= pos && {
            let written = self.written();
            self.dev.dev.as_deref_mut().is_some_and(|dev| {
                dev.select_part(0);
                let mut io = HostOf { dev, hist: &[] };
                let seq = &self.seqs[self.cur];
                seq.load_states(&mut io, &kept.states).is_ok()
                    && seq.wipe(&mut io, at, written, false).is_ok()
            })
        };
        if restored {
            self.sd().regs.clone_from(&kept.regs);
            self.sd().fwd = None;
            self.sd().high = at;
            self.sd().checkpoint = kept;
            self.forget(at);
        } else {
            self.sd().checkpoint = Checkpoint { pos: 0, ..kept };
            self.clear_state();
        }
    }

    /// After a failed call of the selected slot at `pos`: the call may have written some of the
    /// recurrent states, so the sequence goes back to its checkpoint; rows are written before
    /// they are read.
    fn failed_at(&mut self, pos: usize) {
        self.sd().hist.truncate(pos);
        if self.seq().state_bytes() > 0 {
            self.back_to_checkpoint(pos);
        }
    }

    /// BAT-04. The pool's live positions of the selected slot follow its sequence.
    fn sync_live(&mut self) {
        let pos = self.seqs[self.cur].pos();
        if let Some(pool) = self.pool.as_mut()
            && pool.region(self.cur).is_some()
        {
            let _ = pool.set_live(self.cur, pos);
        }
    }

    /// Positions `[0, end)` of the selected slot are in use until its next call: the drafts of a
    /// head lie past the sequence, and a region that moves before their verify takes them along.
    pub(super) fn hold_live(&mut self, end: usize) -> Result<()> {
        match self.pool.as_mut() {
            Some(pool) => pool.set_live(self.cur, end.max(self.seqs[self.cur].pos())),
            None => Ok(()),
        }
    }

    /// The sampling chain of `slot` (`None`: greedy, or a slot it does not hold).
    fn samp_of(&self, slot: usize) -> Option<DeviceSampling> {
        self.dev.per.get(slot).and_then(|s| s.samp)
    }

    /// The device sampling chain `slot` runs: a draw, or a greedy pick with banned tokens
    /// (`None`: the plain greedy pick, which host-sampled slots share).
    fn chain_of(&self, slot: usize) -> Option<DeviceSampling> {
        self.samp_of(slot)
            .filter(|s| s.temperature > 0.0 || s.has_ban())
    }

    /// BAT-07. `calls` (distinct slots, each as [`DeviceDecode::verify`]
    /// checks it alone) as one plan call: [`verify_batch`] lays the rows out, every slot's region
    /// grows first, [`CallDev::run_seqs`] runs them, [`verify_split`] hands each slot its rows.
    /// The selected slot is the last call's afterwards (as the serial default leaves it).
    fn verify_batched(&mut self, calls: &[VerifyCall<'_>]) -> Result<Vec<Verified>> {
        for c in calls {
            self.select(c.slot)?;
            let nt = c.toks.len();
            if nt == 0 || nt > self.verify_cap(nt) || self.pos() + nt > self.opts.n_ctx {
                return Err(Error::InvalidInput(format!(
                    "verify of {nt} rows at {} on slot {} (cap {}, context {})",
                    self.pos(),
                    c.slot,
                    self.verify_cap(nt.max(1)),
                    self.opts.n_ctx
                )));
            }
        }
        let pos: Vec<usize> = self.seqs.iter().map(|s| s.pos()).collect();
        let b = verify_batch(calls, self.call_rows(), &|s| pos[s])?;
        if calls.len() < self.call_rows() || self.piled() {
            let firsts = calls.iter().map(|c| (c.slot, c.toks.first().copied()));
            self.mtp_catch_up_all(&firsts.collect::<Vec<_>>());
        }
        let mut dev = self.dev.dev.take().ok_or_else(no_dev)?;
        let needs: Vec<(usize, usize)> = calls
            .iter()
            .map(|c| (c.slot, pos[c.slot] + c.toks.len()))
            .collect();
        if let Err(e) = self.room_for(dev.as_mut(), &needs) {
            self.dev.dev = Some(dev);
            return Err(e);
        }
        let r = match self.batch_ahead(dev.as_mut(), calls, &b) {
            Ok(false) => self.run_batch(dev.as_mut(), calls, &b, false),
            ran => ran,
        };
        if r.is_err() {
            self.dev.ahead = None;
            dev.ahead_drop();
            let _ = dev.wait();
        }
        self.dev.dev = Some(dev);
        let rows: Vec<_> = if r.is_ok() {
            b.seqs
                .iter()
                .map(|s| (s.slot, s.rows.start, s.pos0, s.rows.len()))
                .collect()
        } else {
            Vec::new()
        };
        self.dev.forward(&rows);
        if let Err(e) = r {
            for c in calls {
                self.cur = c.slot;
                self.failed_at(pos[c.slot]);
            }
            return Err(e);
        }
        for c in calls {
            self.cur = c.slot;
            self.seq_mut().advance(c.toks.len());
            self.sync_live();
        }
        let nt = b.toks.len();
        let chosen: Vec<TokenId> = self
            .read_i32(Io::Chosen, nt)?
            .iter()
            .map(|&x| x.max(0) as TokenId)
            .collect();
        let kept = if b.drafts.is_some() {
            self.read_i32(Io::Kept, nt)?
        } else {
            Vec::new()
        };
        let mut out = verify_split(calls, &b, &chosen, &kept)?;
        for ((c, s), v) in calls.iter().zip(&b.seqs).zip(&mut out) {
            self.dev.per[c.slot].picks.clone_from(&v.chosen);
            if let Some(&l) = v.chosen.last() {
                self.dev.per[c.slot].chosen = l;
            }
            if c.logits {
                v.logits = self.logits_row(s.rows.end - 1)?;
            }
        }
        Ok(out)
    }

    /// Where the state of each of `slots` lies: the map a call of several sequences runs with.
    pub(super) fn slot_state<Slots: Iterator<Item = usize>>(
        &self,
        slots: Slots,
    ) -> impl Fn(usize, BufRef) -> Result<BufRef> + use<Slots> {
        let views: BTreeMap<usize, super::state::Seq> =
            slots.map(|slot| (slot, self.seqs[slot].clone())).collect();
        move |slot, range| {
            views
                .get(&slot)
                .ok_or_else(|| Error::Internal(format!("slot {slot}: not in this call")))?
                .map(range)
        }
    }

    /// Every slot's region holds its positions up to the end `needs` names. The slots claim the room
    /// of the whole call first: the growth of one never takes the rows another is about to write.
    /// `Err`: no slot's sequence has changed.
    pub(super) fn room_for(
        &mut self,
        dev: &mut dyn CallDev,
        needs: &[(usize, usize)],
    ) -> Result<()> {
        let claims: Vec<usize> = needs
            .iter()
            .map(|&(slot, need)| {
                let claim = &mut self.dev.per[slot].claim;
                std::mem::replace(claim, need.max(*claim))
            })
            .collect();
        let grown = needs.iter().try_for_each(|&(slot, need)| {
            self.cur = slot;
            self.reserve(dev, need)
        });
        for (&(slot, need), claim) in needs.iter().zip(claims) {
            let slot = &mut self.dev.per[slot];
            slot.claim = claim;
            if grown.is_ok() {
                slot.high = slot.high.max(need);
            }
        }
        grown
    }

    /// [`PlanModel::verify_batched`] on `dev` (taken out of the model while the plan emits), run
    /// after [`PlanModel::room_for`] and waited for; or (`ahead`) encoded and held, its inputs, histories and registers left to
    /// its commit. `Ok(false)`: the device does not hold it, nothing ran.
    fn run_batch(
        &mut self,
        dev: &mut dyn CallDev,
        calls: &[VerifyCall<'_>],
        b: &VerifyBatch,
        ahead: bool,
    ) -> Result<bool> {
        self.dev.ahead = None;
        let nt = b.toks.len();
        check_head_rows(nt, self.ld.head_rows())?;
        if !ahead {
            self.batch_io(dev, b);
        }
        let class = CallClass {
            seqs: SeqBucket::Many,
            ..class_of(nt.min(GEMV_T), true)
        };
        let step = StepCx {
            class,
            nt,
            p0: b.seqs.first().map_or(0, |s| s.pos0),
            max_t: self.ld.max_t(),
            max_ctx: self.opts.n_ctx,
            want: (0..nt as u32).collect(),
            sampling: self.batch_sampling(calls),
            drafts: b.drafts.is_some(),
            fast: !self.opts.exact && all_fast(calls),
            pipe: None,
            prefix: "",
        };
        let i = self.own_plan(class)?;
        dev.prepare(0, &self.plans[i], &self.ld)?;
        let hints = self.plans[i].decl.hints.clone();
        let hists: Vec<Vec<u32>> = calls
            .iter()
            .zip(&b.seqs)
            .map(|(c, s)| {
                let mut h = std::mem::take(&mut self.dev.per[c.slot].hist);
                h.truncate(s.pos0);
                h.extend_from_slice(c.toks);
                h
            })
            .collect();
        let state = self.slot_state(calls.iter().map(|c| c.slot));
        let hrefs: Vec<&[u32]> = hists.iter().map(Vec::as_slice).collect();
        let one = (b.seqs.len() == 1).then(|| b.seqs[0].slot);
        let key = |slot: usize| if one.is_some() { None } else { Some(slot) };
        let regs: Vec<RegEntry> = b
            .seqs
            .iter()
            .flat_map(|s| {
                self.dev.per[s.slot]
                    .regs
                    .iter()
                    .map(move |(&k, &v)| (key(s.slot), k, v))
            })
            .collect();
        dev.put_regs(regs);
        let hold = ahead && dev.hold_next();
        let r = if ahead && !hold {
            Ok(())
        } else {
            dev.run_seqs(step, &b.seqs, &hrefs, &hints, &state, &mut |e| {
                self.emit(CallKind::Tokens, e)
            })
        };
        if !ahead {
            let regs = dev.take_regs();
            self.keep_regs(regs, one);
        }
        for ((c, s), mut h) in calls.iter().zip(&b.seqs).zip(hists) {
            if ahead {
                h.truncate(s.pos0);
            }
            self.dev.per[c.slot].hist = h;
        }
        r.map(|()| !ahead || dev.held())
    }

    /// A call's kept registers into its slots (`one`: the slot of a call of one sequence).
    fn keep_regs(&mut self, regs: Vec<RegEntry>, one: Option<usize>) {
        for (slot, k, v) in regs {
            if let Some(s) = slot.or(one) {
                self.dev.per[s].regs.insert(k, v);
            }
        }
    }

    /// The sampling chain of every row of a batched call.
    fn batch_sampling(&self, calls: &[VerifyCall<'_>]) -> RowChains {
        RowChains::per_row(
            calls
                .iter()
                .flat_map(|c| std::iter::repeat_n(self.samp_of(c.slot), c.toks.len())),
        )
    }

    /// The inputs of a batched call into the device's io buffers.
    fn batch_io(&mut self, dev: &mut dyn CallDev, b: &VerifyBatch) {
        let mut scratch = std::mem::take(&mut self.dev.scratch);
        scratch.clear();
        scratch.extend(b.toks.iter().flat_map(|token| token.to_le_bytes()));
        dev.bytes(io(Io::Tokens, b.toks.len(), 4))
            .copy_from_slice(&scratch);
        scratch.clear();
        scratch.extend(b.uni.iter().flat_map(|value| value.to_le_bytes()));
        dev.bytes(io(Io::Uniforms, b.uni.len(), 4))
            .copy_from_slice(&scratch);
        if let Some(d) = &b.drafts {
            scratch.clear();
            scratch.extend(d.iter().flat_map(|draft| draft.to_le_bytes()));
            dev.bytes(io(Io::Drafts, d.len(), 4))
                .copy_from_slice(&scratch);
        }
        self.dev.scratch = scratch;
    }

    /// What a held call over `b` is encoded for.
    fn ahead_of(&self, calls: &[VerifyCall<'_>], b: &VerifyBatch) -> Ahead {
        let pool = self.pool.as_ref();
        let seqs = b.seqs.iter().map(|s| AheadSeq {
            slot: s.slot,
            first: s.pos0,
            region: pool
                .and_then(|pool| pool.region(s.slot))
                .map(|region| (region.base, region.len)),
            regs: self.dev.per[s.slot].regs.clone(),
        });
        Ahead {
            seqs: seqs.collect(),
            sampling: self.batch_sampling(calls),
            fast: !self.opts.exact && all_fast(calls),
        }
    }

    /// Whether every sequence of `b` has room for its rows without growing its region.
    fn has_room(&self, b: &VerifyBatch) -> bool {
        b.seqs.iter().all(|s| {
            let end = s.pos0 + s.rows.len();
            let region = self.pool.as_ref().and_then(|pool| pool.region(s.slot));
            end <= self.opts.n_ctx && region.is_some_and(|region| end <= region.len)
        })
    }

    /// Encode-ahead of one-row steps ([`Opts::encode_ahead`](super::opts::Opts::encode_ahead)):
    /// starts the call held for `calls` when the last step's prediction holds (the same slots,
    /// positions, regions, registers, sampling and products), else encodes it first; encodes the next step
    /// of the same slots while the device runs, then waits. `Ok(false)`: nothing ran.
    fn batch_ahead(
        &mut self,
        dev: &mut dyn CallDev,
        calls: &[VerifyCall<'_>],
        b: &VerifyBatch,
    ) -> Result<bool> {
        let steps = b.drafts.is_none() && b.toks.len() == b.seqs.len();
        if !self.opts.encode_ahead || self.dev.no_ahead || !steps {
            return Ok(false);
        }
        let start = self.ahead_of(calls, b);
        let predicted = self.dev.ahead.take().as_ref() == Some(&start) && dev.held();
        if !predicted && !self.run_batch(dev, calls, b, true)? {
            self.dev.no_ahead = true;
            return Ok(false);
        }
        self.batch_io(dev, b);
        let regs = dev.ahead_commit()?;
        let one = (b.seqs.len() == 1).then(|| b.seqs[0].slot);
        self.keep_regs(regs, one);
        for (c, s) in calls.iter().zip(&b.seqs) {
            let hist = &mut self.dev.per[c.slot].hist;
            hist.truncate(s.pos0);
            hist.extend_from_slice(c.toks);
        }
        self.ahead_next(dev, calls, b);
        dev.wait().map(|()| true).inspect_err(|_| {
            for seq in start.seqs {
                self.dev.per[seq.slot].regs = seq.regs;
            }
        })
    }

    /// The step after the running `b`, encoded and held: its tokens are not known yet, the commit
    /// writes them. A region that must grow, or a failure, only means that no call is held.
    fn ahead_next(&mut self, dev: &mut dyn CallDev, calls: &[VerifyCall<'_>], b: &VerifyBatch) {
        let (token, draws): (&[TokenId], &[f32]) = (&[0], &[]);
        let next: Vec<VerifyCall<'_>> = calls
            .iter()
            .map(|c| VerifyCall {
                slot: c.slot,
                toks: token,
                drafts: false,
                uni: draws,
                fast: c.fast,
                logits: c.logits,
            })
            .collect();
        let after = |slot| {
            let seq = b.seqs.iter().find(|s| s.slot == slot);
            seq.map_or(0, |s| s.pos0 + s.rows.len())
        };
        if let Ok(b) = verify_batch(&next, self.call_rows(), &after)
            && self.has_room(&b)
            && matches!(self.run_batch(dev, &next, &b, true), Ok(true))
        {
            self.dev.ahead = Some(self.ahead_of(&next, &b));
        }
    }

    /// The plan a call of `kind` and `class` runs (built on first use), handed to `dev` before
    /// the call ([`CallDev::prepare`]): the model's own, or its attached part's for `Draft` and
    /// `Vision`.
    pub(super) fn prepare_dev(
        &mut self,
        dev: &mut dyn CallDev,
        kind: CallKind,
        class: CallClass,
    ) -> Result<()> {
        if !dev.wants_plans() {
            return Ok(());
        }
        let (max_rows, context_len) = (self.ld.max_t(), self.opts.n_ctx);
        match kind {
            CallKind::Tokens | CallKind::Embd => {
                let i = self.own_plan(class)?;
                dev.prepare(0, &self.plans[i], &self.ld)
            }
            CallKind::Draft | CallKind::Vision => {
                let why = self.att.why(kind);
                let pi = self.att.index_of(kind).ok_or(Error::Unsupported(why))?;
                let p = &mut self.att.parts[pi];
                let i = plan_of(&p.g, &mut p.ld, &mut p.plans, max_rows, context_len, class)?;
                dev.prepare(1 + pi, &p.plans[i], &p.ld)
            }
        }
    }

    /// The (ratio, top_k) of every top-k indexer: a forward picks dense or top-k selection of the
    /// compressed rows for all its tokens at once.
    fn topk_switches(&self) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = Vec::new();
        for n in self.r.nodes.iter().filter(|n| n.op == "index") {
            let get = |k: &str| {
                n.attrs
                    .iter()
                    .find(|(a, _)| a == k)
                    .and_then(|(_, v)| int(v))
                    .and_then(|x| usize::try_from(x).ok())
            };
            if let (Some(r), Some(k)) = (get("ratio"), get("top_k"))
                && r > 0
                && !v.contains(&(r, k))
            {
                v.push((r, k));
            }
        }
        v
    }

    /// One call of `kind`: `toks` at the current position, the rows `want`, `drafts` (row `j`
    /// checks `d[j]`), the uniforms `uni`. The position advances by the rows on success; after a
    /// device error a slot with recurrent states is back at its checkpoint, or a fresh sequence.
    #[allow(clippy::too_many_arguments)]
    fn call(
        &mut self,
        kind: CallKind,
        toks: &[TokenId],
        want: Vec<u32>,
        chain: bool,
        d: Option<&[i32]>,
        uni: &[f32],
    ) -> Result<()> {
        let nt = toks.len();
        let p0 = self.seq().pos();
        if nt == 0 || nt > self.ld.max_t() || p0 + nt > self.opts.n_ctx {
            return Err(Error::InvalidInput(format!(
                "{nt} rows at {p0} (at most {}, context {})",
                self.ld.max_t(),
                self.opts.n_ctx
            )));
        }
        let piled = self.pile(kind, toks);
        if piled.is_none() {
            self.mtp_catch_up_all(&[(self.cur, toks.first().copied())]);
        }
        self.dev.ahead = None;
        let mut dev = self.dev.dev.take().ok_or_else(no_dev)?;
        if let Err(e) = self.reserve(dev.as_mut(), p0 + nt) {
            self.dev.dev = Some(dev);
            return Err(e);
        }
        self.sd().high = self.sd().high.max(p0 + nt);
        let trunk_row = piled.map_or(0, |fwd| fwd.first_row);
        let r = self.run_on(dev.as_mut(), kind, toks, want, chain, d, uni, trunk_row);
        self.dev.dev = Some(dev);
        if matches!(kind, CallKind::Tokens | CallKind::Embd) {
            let rows = if r.is_ok() {
                vec![(self.cur, 0, p0, nt)]
            } else {
                Vec::new()
            };
            self.dev.forward(&rows);
            if let (Some(piled), true) = (piled, r.is_ok()) {
                let epoch = self.dev.epoch;
                self.sd().fwd = Some(Fwd { epoch, ..piled });
            }
        }
        match r {
            Ok(()) => {
                self.seq_mut().advance(nt);
                self.sync_live();
                Ok(())
            }
            Err(e) => {
                self.failed_at(p0);
                Err(e)
            }
        }
    }

    /// [`PlanModel::call`] on `dev` (taken out of the model while the plan emits). `trunk_row`: where
    /// the rows of the MTP trunk go.
    #[allow(clippy::too_many_arguments)]
    fn run_on(
        &mut self,
        dev: &mut dyn CallDev,
        kind: CallKind,
        toks: &[TokenId],
        want: Vec<u32>,
        chain: bool,
        d: Option<&[i32]>,
        uni: &[f32],
        trunk_row: usize,
    ) -> Result<()> {
        let (nt, p0) = (toks.len(), self.seq().pos());
        check_head_rows(want.len(), self.ld.head_rows())?;
        let scratch = &mut self.dev.scratch;
        scratch.clear();
        scratch.extend(toks.iter().flat_map(|token| token.to_le_bytes()));
        dev.bytes(io(Io::Tokens, nt, 4)).copy_from_slice(scratch);
        let nu = uni.len().min(2 * UNI_MAX);
        if nu > 0 {
            scratch.clear();
            scratch.extend(uni[..nu].iter().flat_map(|value| value.to_le_bytes()));
            dev.bytes(io(Io::Uniforms, nu, 4)).copy_from_slice(scratch);
        }
        if let Some(d) = d {
            let n = d.len().min(DRAFTS_MAX);
            scratch.clear();
            scratch.extend(d[..n].iter().flat_map(|draft| draft.to_le_bytes()));
            dev.bytes(io(Io::Drafts, n, 4)).copy_from_slice(scratch);
        }
        let step = StepCx {
            class: class_of(nt, chain),
            nt,
            p0,
            max_t: self.ld.max_t(),
            max_ctx: self.opts.n_ctx,
            want: want.into_iter().collect(),
            sampling: self.dev.per[self.cur].samp.into(),
            drafts: d.is_some(),
            fast: false,
            pipe: None,
            prefix: "",
        };
        self.prepare_dev(dev, kind, step.class)?;
        let mut hist = std::mem::take(&mut self.sd().hist);
        hist.truncate(p0);
        hist.extend_from_slice(toks);
        let trunk = matches!(kind, CallKind::Tokens | CallKind::Embd);
        let state = self.pool.is_some().then(|| self.seq().clone());
        if trunk {
            let regs = self.sd().regs.iter().map(|(&k, &v)| (None, k, v)).collect();
            dev.put_regs(regs);
        }
        let mut emit = |e: &mut dyn konyok_ir::kernel::Encoder| {
            if trunk_row > 0 {
                e.regs(crate::mk::q_head_rows::TRUNK_ROW)[0] = trunk_row as u64;
            }
            self.emit(kind, e)
        };
        let r = match state {
            Some(seq) => dev.run_slot(step, &hist, &move |b| seq.map(b), &mut emit),
            None => dev.run(step, &hist, &mut emit),
        };
        let kept = dev.take_regs();
        if trunk {
            for (slot, k, v) in kept {
                if slot.is_none() {
                    self.sd().regs.insert(k, v);
                }
            }
        }
        self.sd().hist = hist;
        r
    }

    /// `n` `i32`s of `b` from the device.
    fn read_i32(&mut self, b: Io, n: usize) -> Result<Vec<i32>> {
        let dev = self.dev.dev.as_mut().ok_or_else(no_dev)?;
        Ok(dev
            .bytes(io(b, n, 4))
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect())
    }

    fn chosen_rows(&mut self, n: usize) -> Result<Vec<TokenId>> {
        let v = self.read_i32(Io::Chosen, n)?;
        let t: Vec<TokenId> = v.iter().map(|&x| x.max(0) as TokenId).collect();
        if let Some(&l) = t.last() {
            self.sd().chosen = l;
        }
        self.sd().picks.clone_from(&t);
        Ok(t)
    }

    /// The logits of wanted row `j` of the last call.
    pub fn logits_row(&mut self, j: usize) -> Result<Vec<f32>> {
        let v = self
            .g
            .logits
            .ok_or_else(|| Error::Format("graph: no logits".into()))?;
        let nv = self.n_vocab();
        let dev = self.dev.dev.as_mut().ok_or_else(no_dev)?;
        let b = BufRef {
            id: BufId::Val(v, 0),
            off: (j * nv * 4) as u64,
            len: (nv * 4) as u64,
        };
        Ok(dev
            .bytes(b)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

/// The buffers of a call hold the logits of `most` rows: a call that asks for more is refused.
fn check_head_rows(asked: usize, most: usize) -> Result<()> {
    if asked > most {
        return Err(Error::InvalidInput(format!(
            "logits of {asked} rows asked for in one call, at most {most}"
        )));
    }
    Ok(())
}

impl DeviceDecode for PlanModel {
    /// [`super::opts::Opts::speculation`] of the model definition's `spec`.
    fn spec(&self) -> Option<konyok_mdf::resolved::Spec> {
        let head = self.att.kind(AttachKind::Mtp).is_some();
        self.opts.speculation(self.r.spec, head)
    }
    fn shared_drafts(&self, most: usize) -> usize {
        most.min(self.opts.shared_drafts(self.r.spec))
    }
    fn pos(&self) -> usize {
        self.seq().pos()
    }
    fn n_ctx(&self) -> usize {
        self.opts.n_ctx
    }
    fn n_vocab(&self) -> usize {
        match self
            .g
            .logits
            .and_then(|v| self.g.vals[v as usize].ty.dims.last())
        {
            Some(Dim::C(v)) => *v as usize,
            _ => 0,
        }
    }
    fn chunk(&self) -> usize {
        self.opts.ubatch
    }
    /// Keeps `pos` positions where the state allows it: position-indexed state (attention rows)
    /// anywhere; a recurrent state at the end, inside a last call of at most
    /// [`PlanLoad::undo_rows`] rows (its verify snapshots: a rollback) or at the slot's
    /// checkpoint, the states before the last chunk of its prompt. Elsewhere the sequence goes
    /// back to that checkpoint, or starts over when there is none before `pos`:
    /// [`DeviceDecode::pos`] says where it stands (the caller prefills from there).
    fn truncate(&mut self, pos: usize) {
        if pos >= self.seq().pos() {
            return;
        }
        self.dev.ahead = None;
        if pos == 0 {
            self.clear_state();
            let slot = self.sd();
            slot.drafts = false;
            slot.next = None;
        } else if self.recurrent() {
            let rollback = self.dev.per[self.cur]
                .fwd
                .filter(|f| f.nr <= self.ld.undo_rows())
                .filter(|f| f.start < pos && pos < f.start + f.nr);
            match rollback {
                Some(f) => {
                    let keep = (pos - f.start) as u64;
                    self.sd().regs.insert(SEQ_RB, [keep, 0, 0, 0, 0, 0]);
                    self.forget(pos);
                }
                None => self.back_to_checkpoint(pos),
            }
        } else {
            self.forget(pos);
        }
    }
    fn resume_point(&self, shared: usize) -> usize {
        let pos = self.pos();
        let slot = &self.dev.per[self.cur];
        let shared = shared.min(pos);
        let exact = !self.opts.resume_after_decode;
        if self.recurrent() {
            let live = shared == pos && (!exact || (slot.grid == pos && !self.rolls_back()));
            return if live {
                pos
            } else if slot.checkpoint.pos <= shared {
                slot.checkpoint.pos
            } else {
                0
            };
        }
        if !exact {
            return shared;
        }
        let chunk = self.opts.ubatch.max(1);
        (0..=shared.min(slot.grid) / chunk)
            .rev()
            .map(|chunks| chunks * chunk)
            .find(|&at| self.seq().whole_blocks(at))
            .unwrap_or(0)
    }
    fn snapshot_point(&self) -> Option<usize> {
        Some(self.resume_point(self.pos()))
    }
    fn snapshot_bytes(&self, lo: usize, hi: usize) -> Option<usize> {
        let verify = if self.exports_undo(hi) {
            self.seq().verify_bytes()
        } else {
            0
        };
        usize::try_from(self.seq().snapshot_bytes(lo, hi) + verify)
            .ok()
            .and_then(|bytes| bytes.checked_add(4 * hi))
    }
    /// Nothing is known when a request may resume after decoded rows: what it runs again gives
    /// other bits than the rows that were there.
    fn snapshot_layout(&self) -> Vec<SectionLayout> {
        if self.opts.resume_after_decode {
            return Vec::new();
        }
        let tokens = SectionLayout {
            ratio: 1,
            pooled: 4,
            ..SectionLayout::default()
        };
        let mut sections = self.seq().layout();
        sections.push(tokens);
        sections
    }
    fn fixed_kernels(&self) -> Option<String> {
        self.dev.dev.as_ref()?.fixed_kernels()
    }
    fn set_idle(&mut self, slot: usize, idle: bool) {
        if idle {
            self.mtp_settle(slot);
        }
        if let Some(slot) = self.dev.per.get_mut(slot) {
            slot.idle = idle;
            if idle {
                slot.claim = 0;
            }
        }
    }
    fn claim(&mut self, positions: usize) -> Result<bool> {
        if self.pool.is_none() {
            return Ok(true);
        }
        let mut dev = self.dev.dev.take().ok_or_else(no_dev)?;
        let grown = self.reserve(dev.as_mut(), positions);
        self.dev.dev = Some(dev);
        match grown {
            Ok(()) => {
                self.sd().claim = positions;
                Ok(true)
            }
            Err(e) if e.kind() == ErrorKind::OutOfMemory => {
                let mut others = (0..self.dev.per.len()).filter(|&slot| slot != self.cur);
                if others.any(|slot| !self.dev.per[slot].idle) {
                    Ok(false)
                } else {
                    Err(e)
                }
            }
            Err(e) => Err(e),
        }
    }
    fn resume_counters(&self) -> ResumeCounters {
        self.dev.counters
    }
    fn prefill(
        &mut self,
        toks: &[TokenId],
        rows: Option<&konyok_media::Rows>,
        last: bool,
        samp: Option<DeviceSampling>,
        uni: &[f32],
    ) -> Result<Vec<f32>> {
        if rows.is_some() {
            return Err(Error::Unsupported(
                "embedding rows on the plan executor (W2-18, V11b)".into(),
            ));
        }
        self.sd().samp = samp;
        let next = self.sd().next.take();
        let want = if last {
            vec![toks.len().saturating_sub(1) as u32]
        } else {
            Vec::new()
        };
        if last {
            self.take_checkpoint()?;
        }
        let whole = toks.len() == self.opts.ubatch && self.sd().grid == self.pos();
        self.call(CallKind::Tokens, toks, want, false, None, uni)?;
        if whole {
            self.sd().grid = self.pos();
        }
        if !last {
            self.mtp_catch_up(next);
            return Ok(Vec::new());
        }
        self.chosen_rows(1)?;
        let logits = self.logits_row(0)?;
        self.mtp_catch_up(None);
        Ok(logits)
    }
    fn prefill_next(&mut self, next: TokenId) {
        self.sd().next = Some(next);
    }
    fn will_draft(&mut self, on: bool) {
        self.sd().drafts = on && self.att.kind(AttachKind::Mtp).is_some();
    }
    fn chosen(&self) -> TokenId {
        self.dev.per[self.cur].chosen
    }
    fn stretch(&mut self, last: TokenId, n: usize, uni: &[f32]) -> Result<Vec<TokenId>> {
        let mut out = Vec::with_capacity(n);
        let mut t = last;
        for k in 0..n {
            let u = uni.get(2 * k..2 * k + 2).unwrap_or(&[]);
            self.call(CallKind::Tokens, &[t], vec![0], false, None, u)?;
            t = self.chosen_rows(1)?[0];
            out.push(t);
        }
        Ok(out)
    }
    fn verify(&mut self, toks: &[TokenId], drafts: bool, uni: &[f32]) -> Result<Verified> {
        let nt = toks.len();
        if nt == 0 || nt > self.verify_cap(nt) {
            return Err(Error::InvalidInput(format!(
                "verify of {nt} rows at {} (cap {})",
                self.pos(),
                self.verify_cap(nt.max(1))
            )));
        }
        let d: Option<Vec<i32>> = drafts.then(|| {
            (0..nt)
                .map(|j| toks.get(j + 1).map_or(-1, |&t| t as i32))
                .collect()
        });
        let want: Vec<u32> = (0..nt as u32).collect();
        self.call(CallKind::Tokens, toks, want, true, d.as_deref(), uni)?;
        let chosen = self.chosen_rows(nt)?;
        let kept = if drafts {
            self.read_i32(Io::Kept, nt)?[..nt - 1]
                .iter()
                .map(|&k| k != 0)
                .collect()
        } else {
            Vec::new()
        };
        Ok(Verified {
            chosen,
            kept,
            logits: Vec::new(),
        })
    }
    /// `ds 1282–1297`: at most [`GEMV_T`] rows, on one side of every top-k switch point. A
    /// sequence with a recurrent state takes only rows it can go back into.
    fn verify_cap(&self, m: usize) -> usize {
        let p0 = self.pos();
        let rows = if self.recurrent() {
            self.ld.undo_rows()
        } else {
            GEMV_T
        };
        let mut m = m.clamp(1, rows);
        for (r, k) in self.topk_switches() {
            let need = |t: usize| (p0 + t + 1) / r > k;
            while m > 1 && need(0) != need(m - 1) {
                m -= 1;
            }
        }
        m
    }
    /// BAT-07: MTP drafts of the selected slot ([`PlanModel::mtp_draft`]); a separate drafter's
    /// are not driven yet (W2-18).
    fn draft(
        &mut self,
        src: DraftSrc,
        last: TokenId,
        n: usize,
    ) -> Result<(Vec<TokenId>, Vec<f32>)> {
        match src {
            DraftSrc::Mtp if self.att.kind(AttachKind::Mtp).is_some() => self.mtp_draft(last, n),
            _ => Err(Error::Unsupported(format!(
                "{src:?} drafts: no attachment is open (W2-18)"
            ))),
        }
    }
    /// The MTP head drafts for all of them at once ([`PlanModel::mtp_draft_many`]).
    fn draft_many(
        &mut self,
        src: DraftSrc,
        calls: &[(usize, TokenId, usize)],
    ) -> Result<Vec<(Vec<TokenId>, Vec<f32>)>> {
        match src {
            DraftSrc::Mtp if self.att.kind(AttachKind::Mtp).is_some() => self.mtp_draft_many(calls),
            _ => Err(Error::Unsupported(format!(
                "{src:?} drafts: no attachment is open (W2-18)"
            ))),
        }
    }
    fn align(&self) -> usize {
        self.seq().align()
    }
    fn window(&self) -> usize {
        self.seq().window().min(self.opts.n_ctx)
    }
    /// The sequence's state at `hi`: its end, any position of a sequence without recurrent
    /// states, or the slot's checkpoint. After the state parts come the token history and the
    /// kept registers. A rollback that is pending at the end stays so: what it reads goes along.
    fn export(&mut self, lo: usize, hi: usize) -> Result<Snap> {
        self.mtp_catch_up(None);
        let pos = self.pos();
        let recurrent = self.recurrent();
        let undo = self.exports_undo(hi);
        let live = undo || (hi == pos && !self.rolls_back());
        let dev = self.dev.dev.as_deref_mut().ok_or_else(no_dev)?;
        dev.select_part(0);
        let slot = &self.dev.per[self.cur];
        let kept = &slot.checkpoint;
        let (states, regs) = if live || !recurrent {
            (None, &slot.regs)
        } else if hi > 0 && kept.pos == hi {
            (Some(kept.states.as_slice()), &kept.regs)
        } else {
            return Err(Error::InvalidInput(format!(
                "export [{lo}, {hi}) at {pos}: no recurrent state is kept there"
            )));
        };
        let hist = slot.hist.get(..hi).ok_or_else(|| {
            Error::Internal(format!("export at {hi}: {} tokens known", slot.hist.len()))
        })?;
        let mut s =
            self.seqs[self.cur].export_with(&mut HostOf { dev, hist }, lo, hi, states, undo)?;
        s.meta.extend([
            TOKENS_TAG,
            self.opts.ubatch as u64,
            slot.grid.min(hi) as u64,
        ]);
        s.sections
            .push(hist.iter().flat_map(|t| t.to_le_bytes()).collect());
        if !regs.is_empty() {
            s.meta.push(REGS_TAG);
            s.sections.push(regs_bytes(regs));
        }
        Ok(s)
    }
    /// Everything of `s` is checked before the first write: a refused snapshot leaves the
    /// sequence as it was. An error after that leaves a fresh sequence.
    fn import(&mut self, s: &Snap, p: usize) -> Result<()> {
        let parts = self.seq().parts().len();
        let bad = |why: &str| Error::InvalidInput(format!("import at {p}: {why}"));
        let &[_, TOKENS_TAG, chunk, grid, ref rest @ ..] = s.meta.as_slice() else {
            return Err(bad("a foreign snapshot"));
        };
        let (states, hist, regs) = match (s.sections.split_at_checked(parts), rest) {
            (Some((states, [hist])), []) => (states, hist, BTreeMap::new()),
            (Some((states, [hist, regs])), [REGS_TAG]) => (states, hist, regs_of(regs)?),
            _ => return Err(bad("a foreign snapshot")),
        };
        let (words, []) = hist.as_chunks::<4>() else {
            return Err(bad("a malformed token history"));
        };
        let hist: Vec<u32> = words.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let grid = usize::try_from(grid).map_err(|_| bad("a malformed prefill grid"))?;
        if hist.len() != s.hi || grid > s.hi {
            return Err(bad("a token history of another length"));
        }
        if !self.opts.resume_after_decode && chunk != self.opts.ubatch as u64 {
            return Err(bad("made with another prefill chunk"));
        }
        let states = StatesOf {
            lo: s.lo,
            hi: s.hi,
            meta: &s.meta[..1],
            sections: states,
            undo: regs.get(SEQ_RB).is_some_and(|r| r[0] != 0),
        };
        self.seq().check_parts(states, p)?;
        self.dev.ahead = None;
        let mut dev = self.dev.dev.take().ok_or_else(no_dev)?;
        dev.select_part(0);
        if let Err(e) = self.reserve(dev.as_mut(), p) {
            self.dev.dev = Some(dev);
            return Err(e);
        }
        let written = self.written();
        let mut io = HostOf {
            dev: dev.as_mut(),
            hist: &[],
        };
        let seq = &mut self.seqs[self.cur];
        let r = seq
            .import_parts(&mut io, states, p)
            .and_then(|()| seq.wipe(&mut io, p, written, false));
        self.dev.dev = Some(dev);
        if let Err(e) = r {
            self.clear_state();
            return Err(e);
        }
        let slot = self.sd();
        slot.regs = regs;
        slot.hist = hist;
        slot.grid = grid;
        slot.high = p;
        slot.checkpoint.pos = 0;
        slot.fwd = None;
        self.sync_live();
        Ok(())
    }
    /// BAT-07: the verifies of several slots as one plan call per sampling chain (§5: one chain
    /// per call; greedy and host-sampled slots share one), when the model keeps slots and its
    /// device runs several sequences in a call. A chain's calls go in order into batches that
    /// [`verify_batch`] can lay out (decode-sized: [`DeviceDecode::call_rows`] rows in all,
    /// [`GEMV_T`] each); a batch of one call, and every call on a device without
    /// [`CallDev::batches`] or a model without slots, runs as [`DeviceDecode::verify`] alone.
    /// Draft acceptance (`samp_drafts`) is per span: no row checks a draft across a sequence
    /// boundary. Results are in call order; every slot's rows compute what they would alone.
    fn verify_many(&mut self, calls: &[VerifyCall<'_>]) -> Result<Vec<Verified>> {
        for c in calls.iter().filter(|c| c.logits) {
            self.select(c.slot)?;
            self.sd().samp = None;
        }
        let batches = calls.len() > 1
            && self.pool.is_some()
            && self.dev.dev.as_ref().is_some_and(|d| d.batches())
            && self
                .plans
                .iter()
                .flat_map(|plan| &plan.steps)
                .all(|step| step.kernel.many_seqs());
        let call_rows = self.call_rows();
        let mut out: Vec<Option<Verified>> = vec![None; calls.len()];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        if batches {
            let mut chains: Vec<Option<DeviceSampling>> = Vec::new();
            let mut order: Vec<(usize, usize)> = Vec::new();
            for (i, c) in calls.iter().enumerate() {
                let chain = self.chain_of(c.slot);
                let at = chains.iter().position(|known| *known == chain);
                order.push((at.unwrap_or(chains.len()), i));
                if at.is_none() {
                    chains.push(chain);
                }
            }
            order.sort_unstable();
            for (_, i) in order {
                let mut next = groups.last().cloned().unwrap_or_default();
                next.push(i);
                let rows: Vec<VerifyCall<'_>> = next.iter().map(|&j| calls[j]).collect();
                match groups.last_mut() {
                    Some(last) if verify_batch(&rows, call_rows, &|_| 0).is_ok() => *last = next,
                    _ => groups.push(vec![i]),
                }
            }
        } else {
            groups = (0..calls.len()).map(|i| vec![i]).collect();
        }
        for idx in groups {
            let got = if idx.len() > 1 {
                let group: Vec<VerifyCall<'_>> = idx.iter().map(|&j| calls[j]).collect();
                self.verify_batched(&group)?
            } else {
                let c = calls[idx[0]];
                self.select(c.slot)?;
                let mut one = self.verify(c.toks, c.drafts, c.uni)?;
                if c.logits {
                    one.logits = self.logits_row(c.toks.len() - 1)?;
                }
                vec![one]
            };
            for (&j, v) in idx.iter().zip(got) {
                out[j] = Some(v);
            }
        }
        out.into_iter()
            .map(|v| v.ok_or_else(|| Error::Internal("verify_many: a call was not run".into())))
            .collect()
    }
    /// BAT-04: the slots of [`PlanModel::with_slots`].
    fn slots(&self) -> usize {
        self.seqs.len()
    }
    /// What the plans' buffers hold ([`PlanLoad::call_rows`]) and every kernel of them takes
    /// ([`konyok_ir::Kernel::call_rows`]).
    fn call_rows(&self) -> usize {
        self.plans
            .iter()
            .flat_map(|plan| &plan.steps)
            .map(|step| step.kernel.call_rows())
            .min()
            .unwrap_or(GEMV_T)
            .min(self.ld.call_rows())
    }
    /// The family whose head runs `mask_tokens` before its pick.
    fn bans(&self) -> bool {
        crate::mk::q::family(&self.g)
    }
    fn select(&mut self, slot: usize) -> Result<()> {
        if slot >= self.seqs.len() {
            return Err(Error::InvalidInput(format!(
                "device slot {slot} of {}",
                self.seqs.len()
            )));
        }
        self.cur = slot;
        Ok(())
    }
}

/// The four-byte words `first..first + n` of `buf`.
pub(super) fn words_at(
    dev: &mut dyn CallDev,
    buf: BufRef,
    first: usize,
    n: usize,
) -> impl Iterator<Item = [u8; 4]> + '_ {
    let words = BufRef {
        off: buf.off + 4 * first as u64,
        len: 4 * n as u64,
        ..buf
    };
    dev.bytes(words).as_chunks::<4>().0.iter().copied()
}

/// [`words_at`] as the tokens a kernel picked.
pub(super) fn tokens_at(
    dev: &mut dyn CallDev,
    buf: BufRef,
    first: usize,
    n: usize,
) -> Vec<TokenId> {
    words_at(dev, buf, first, n)
        .map(|word| i32::from_le_bytes(word).max(0) as TokenId)
        .collect()
}

/// BAT-07 ( §3, §5): the verifies of several slots as the host inputs
/// of one plan call.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyBatch {
    /// One per call, in call order: its rows of the batch, position, slot.
    pub seqs: Vec<SeqRows>,
    /// `Io::Tokens`: every call's tokens, concatenated.
    pub toks: Vec<TokenId>,
    /// `Io::Drafts` (when some call checks drafts): row `j` of a call checks the call's token
    /// `j + 1`; a call's last row, and every row of a call without drafts, `-1` (the drafts
    /// are per span: no row checks the next sequence's first token).
    pub drafts: Option<Vec<i32>>,
    /// `Io::Uniforms`: two per row (a call's own, zero-padded).
    pub uni: Vec<f32>,
}

/// Whether a call may round its products: every request of it takes that ([`VerifyCall::fast`]).
fn all_fast(calls: &[VerifyCall<'_>]) -> bool {
    calls.iter().all(|call| call.fast)
}

/// BAT-07: lay `calls` out as one plan call; `pos(slot)` is the slot's position. A batch holds
/// distinct slots, at least one row each, at most [`GEMV_T`] each (the rows the rollback snapshots
/// of a recurrent state cover) and `most` in all
/// ([`DeviceDecode::call_rows`]: past it a row's kernels, and so its bits, would depend on the call's
/// total rows).
pub fn verify_batch(
    calls: &[VerifyCall<'_>],
    most: usize,
    pos: &dyn Fn(usize) -> usize,
) -> Result<VerifyBatch> {
    let m = calls.len();
    let total: usize = calls.iter().map(|c| c.toks.len()).sum();
    if m == 0 || total > most {
        return Err(Error::InvalidInput(format!(
            "verify batch of {m} slots, {total} rows (at most {most})"
        )));
    }
    let any_drafts = calls.iter().any(|c| c.drafts);
    let mut b = VerifyBatch {
        seqs: Vec::with_capacity(m),
        toks: Vec::with_capacity(total),
        drafts: any_drafts.then(|| Vec::with_capacity(total)),
        uni: Vec::with_capacity(2 * total),
    };
    for (i, c) in calls.iter().enumerate() {
        let n = c.toks.len();
        if n == 0 || n > GEMV_T || calls[..i].iter().any(|o| o.slot == c.slot) {
            return Err(Error::InvalidInput(format!(
                "verify batch: slot {} with {n} rows (at most {GEMV_T} each, slots distinct)",
                c.slot
            )));
        }
        let r0 = b.toks.len();
        b.seqs.push(SeqRows {
            rows: r0..r0 + n,
            pos0: pos(c.slot),
            slot: c.slot,
            shift: 0,
        });
        b.toks.extend_from_slice(c.toks);
        if let Some(d) = b.drafts.as_mut() {
            d.extend((0..n).map(|j| match c.toks.get(j + 1) {
                Some(&t) if c.drafts => t as i32,
                _ => -1,
            }));
        }
        b.uni
            .extend((0..2 * n).map(|k| c.uni.get(k).copied().unwrap_or(0.0)));
    }
    Ok(b)
}

/// BAT-07: the batch's outputs (`chosen`: one per row; `kept`: one per row) back into one
/// [`Verified`] per call, as [`DeviceDecode::verify`] returns it alone (`kept` of a call with
/// drafts: its rows but the last).
pub fn verify_split(
    calls: &[VerifyCall<'_>],
    b: &VerifyBatch,
    chosen: &[TokenId],
    kept: &[i32],
) -> Result<Vec<Verified>> {
    let n = b.toks.len();
    if chosen.len() < n || (b.drafts.is_some() && kept.len() < n) {
        return Err(Error::Internal(format!(
            "verify batch: {} chosen, {} kept of {n} rows",
            chosen.len(),
            kept.len()
        )));
    }
    Ok(calls
        .iter()
        .zip(&b.seqs)
        .map(|(c, s)| Verified {
            chosen: chosen[s.rows.clone()].to_vec(),
            kept: if c.drafts {
                kept[s.rows.start..s.rows.end - 1]
                    .iter()
                    .map(|&k| k != 0)
                    .collect()
            } else {
                Vec::new()
            },
            logits: Vec::new(),
        })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn call<'a>(slot: usize, toks: &'a [TokenId], drafts: bool, uni: &'a [f32]) -> VerifyCall<'a> {
        VerifyCall {
            slot,
            toks,
            drafts,
            uni,
            fast: false,
            logits: false,
        }
    }

    #[test]
    fn more_logits_than_a_call_holds_are_refused() {
        assert!(check_head_rows(GEMV_T, GEMV_T).is_ok());
        let refused = check_head_rows(GEMV_T + 1, GEMV_T).unwrap_err();
        assert!(matches!(refused, Error::InvalidInput(_)), "{refused}");
        assert!(
            refused.to_string().contains("logits of 9 rows"),
            "{refused}"
        );
    }

    #[test]
    fn drafts_per_span() {
        let (a, b, c) = ([5, 6], [9], [1, 2]);
        let uni = [0.5, 0.25, 0.125];
        let calls = [
            call(3, &a, true, &uni),
            call(0, &b, true, &[]),
            call(1, &c, false, &[]),
        ];
        let batch = verify_batch(&calls, GEMV_T, &|s| 100 * s + 1).unwrap();
        let rows: Vec<_> = batch
            .seqs
            .iter()
            .map(|s| (s.rows.clone(), s.pos0, s.slot))
            .collect();
        assert_eq!(rows, [(0..2, 301, 3), (2..3, 1, 0), (3..5, 101, 1)]);
        assert_eq!(batch.toks, [5, 6, 9, 1, 2]);
        assert_eq!(batch.drafts.as_deref(), Some(&[6, -1, -1, -1, -1][..]));
        assert_eq!(&batch.uni[..6], [0.5, 0.25, 0.125, 0.0, 0.0, 0.0]);
        assert_eq!(batch.uni.len(), 10);
        let out = verify_split(&calls, &batch, &[10, 11, 13, 14, 15], &[1, 1, 1, 1, 1]).unwrap();
        assert_eq!(out[0].chosen, [10, 11]);
        assert_eq!(out[0].kept, [true]);
        assert_eq!(
            (out[1].chosen.as_slice(), out[1].kept.len()),
            (&[13][..], 0)
        );
        assert_eq!(
            (out[2].chosen.as_slice(), out[2].kept.len()),
            (&[14, 15][..], 0)
        );
        let one = verify_batch(&calls[..1], GEMV_T, &|_| 0).unwrap();
        assert_eq!(one.drafts.as_deref(), Some(&[6, -1][..]));
        let none = verify_batch(&calls[2..], GEMV_T, &|_| 0).unwrap();
        assert_eq!(none.drafts, None);
    }

    #[test]
    fn decode_sized_batches_only() {
        let long = [1; GEMV_T + 1];
        let b = [2; 4];
        let uneven = [
            call(0, &long[..GEMV_T], true, &[]),
            call(1, &[3], true, &[]),
        ];
        assert!(verify_batch(&uneven, GEMV_T, &|_| 0).is_err());
        assert!(verify_batch(&uneven, GEMV_T + 1, &|_| 0).is_ok());
        assert!(verify_batch(&[call(0, &long, true, &[])], 64, &|_| 0).is_err());
        assert!(
            verify_batch(
                &[call(0, &b, true, &[]), call(1, &b, true, &[])],
                GEMV_T,
                &|_| 0
            )
            .is_ok()
        );
        assert!(
            verify_batch(
                &[call(0, &b[..1], true, &[]), call(0, &b[..1], true, &[])],
                GEMV_T,
                &|_| 0
            )
            .is_err()
        );
        assert!(
            verify_batch(
                &[call(0, &[], true, &[]), call(1, &b[..1], true, &[])],
                GEMV_T,
                &|_| 0
            )
            .is_err()
        );
        assert!(verify_batch(&[], GEMV_T, &|_| 0).is_err());
    }
}
