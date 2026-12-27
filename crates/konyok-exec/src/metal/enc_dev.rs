// SPDX-License-Identifier: Apache-2.0

//! Task W2-13 (S): the plan executor's [`Encoder`] over [`Enc`]: `BufRef` → [`Buf`],
//! `PsoId` → [`Pso`](super::buf::Pso), events, taps (`ds 1423–1431`, `q 1697–1711`).
//!
//! Several sequences in one call (BAT-03,  §2): [`DevEnc::with_seqs`]
//! gives the call's [`SeqRows`], the value parts' bytes per row (`Decls.hints`) and the state
//! of each slot; under [`Encoder::focus`] the step, `Val` rows, `State` slot, registers and
//! token history are the focused sequence's.
//!
//! [`super::plan_dev::PlanDev`] is the device of a [`crate::plan::PlanModel`] call
//! ([`crate::plan::device::CallDev`]): one [`Enc`] and one [`DevEnc`] per call ([`encode`]),
//! finished before it returns.

use super::buf::{Buf, Pso, SharedEvent};
use super::ctx::Ctx;
use super::enc::Enc;
use crate::plan::device::RegEntry;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{BufId, BufRef, Encoder, HostIo, HostJob, Launch, PsoId, StepCx};
use konyok_ir::ty::SeqRows;
use std::collections::HashMap;

/// One tapped activation: name (`base` or `base-<layer>`), values per row, rows, the values.
pub type Tapped = (String, usize, usize, Vec<f32>);

/// A value part's bytes per row (`Decls.hints`: value, part, hint, bytes per row).
pub use crate::plan::device::Hint;

/// How references resolve: the plan's tables, and under focus the sequence's rows and slot.
#[derive(Clone, Copy)]
struct Map<'a> {
    buf: &'a dyn Fn(BufRef) -> Result<Buf>,
    slot_buf: Option<&'a dyn Fn(usize, BufRef) -> Result<Buf>>,
    hints: &'a [Hint],
    /// The focused sequence: first row, slot.
    focus: Option<(usize, usize)>,
}

impl Map<'_> {
    fn get(&self, b: BufRef) -> Result<Buf> {
        let Some((row0, slot)) = self.focus else {
            return (self.buf)(b);
        };
        match b.id {
            BufId::Val(v, p) => {
                let bpr = self
                    .hints
                    .iter()
                    .find(|h| h.0 == v && h.1 == p)
                    .map(|h| h.3)
                    .ok_or_else(|| {
                        Error::Internal(format!(
                            "value {v} part {p}: no bytes-per-row hint, its rows cannot be focused"
                        ))
                    })?;
                let off = (row0 as u64)
                    .checked_mul(bpr)
                    .and_then(|d| d.checked_add(b.off))
                    .ok_or_else(|| Error::Internal(format!("{b:?}: row offset overflows")))?;
                (self.buf)(BufRef { off, ..b })
            }
            BufId::State(..) => match self.slot_buf {
                Some(f) => f(slot, b),
                None => Err(Error::Internal(format!("{b:?}: no slot buffers"))),
            },
            _ => (self.buf)(b),
        }
    }
}

/// Encodes one call of a plan on the device.
///
/// Errors of the infallible [`Encoder`] methods (`launch` on an unknown buffer or pipeline,
/// `wait` / `signal` on an unknown event) are kept: the first one is returned by
/// [`DevEnc::finish`] (or the next `host` / `tap`), and every launch after it is dropped.
#[allow(missing_debug_implementations)]
pub struct DevEnc<'a> {
    ctx: &'a mut Ctx,
    enc: &'a mut Enc,
    step: StepCx,
    /// The whole call's step.
    call: StepCx,
    /// Whether the call may round.
    fast: bool,
    map: Map<'a>,
    events: &'a [SharedEvent],
    psos: Vec<Pso>,
    ids: HashMap<String, PsoId>,
    /// By (focused slot, key).
    regs: HashMap<(Option<usize>, &'static str), [u64; 6]>,
    hist: &'a [u32],
    seqs: &'a [SeqRows],
    hists: &'a [&'a [u32]],
    focused: Option<usize>,
    taps: &'a [&'a str],
    tapped: Vec<Tapped>,
    /// Encode-ahead ([`DevEnc::ahead`]): the host's part held for the commit; `None`: off.
    held: Option<HeldHost>,
    /// Calls of the same stream come before this one ([`encode`]'s `open`): a host write waits for
    /// them first, since they may still read what it replaces.
    behind: bool,
    err: Option<Error>,
}

/// The host's part of a call encoded ahead: what it does once the call's inputs are written, before
/// the device starts.
#[derive(Default)]
pub struct HeldHost {
    /// Bytes known when the call was encoded ([`Encoder::write`]).
    pub writes: Vec<(Buf, Vec<u8>)>,
    jobs: Vec<(StartView, HostJob)>,
}

impl std::fmt::Debug for HeldHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (writes, jobs) = (self.writes.len(), self.jobs.len());
        write!(f, "HeldHost({writes} writes, {jobs} jobs)")
    }
}

impl HeldHost {
    /// The writes, then the jobs of [`Encoder::at_start`] in their order.
    pub fn run(self) -> Result<()> {
        for (to, bytes) in self.writes {
            to.write(&bytes);
        }
        self.jobs
            .into_iter()
            .try_for_each(|(mut view, job)| job(&mut view))
    }
}

/// The buffers of a job of [`Encoder::at_start`], as they resolved when it was encoded.
struct StartView(Vec<(BufRef, Buf)>);

impl HostIo for StartView {
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        let named = self.0.iter().find(|(name, _)| *name == b);
        host_bytes(
            |_| {
                named
                    .map(|(_, buf)| buf.clone())
                    .ok_or_else(|| Error::Internal("not a buffer of this job".into()))
            },
            b,
        )
    }
    fn history(&self) -> &[u32] {
        &[]
    }
}

/// The host view of a host island: buffers through the plan's tables, the sequence's tokens.
struct HostView<'a> {
    map: Map<'a>,
    hist: &'a [u32],
}

/// The host bytes of `b` (a shared buffer the GPU is not using).
#[allow(clippy::panic)]
pub(crate) fn host_bytes<'b>(buf: impl Fn(BufRef) -> Result<Buf>, b: BufRef) -> &'b mut [u8] {
    match buf(b) {
        Ok(d) => host_slice(&d),
        Err(e) => panic!("host bytes of {b:?}: {e}"),
    }
}

/// The host bytes of the shared buffer range `d`, which the GPU is not using.
pub(crate) fn host_slice<'b>(d: &Buf) -> &'b mut [u8] {
    if d.len == 0 {
        return &mut [];
    }
    // SAFETY: `d` is a shared buffer range of `d.len` bytes, kept alive by the plan's tables for
    unsafe { std::slice::from_raw_parts_mut(d.ptr(), d.len) }
}

impl HostIo for HostView<'_> {
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        host_bytes(|b| self.map.get(b), b)
    }
    fn history(&self) -> &[u32] {
        self.hist
    }
}

impl<'a> DevEnc<'a> {
    /// W2-13. `buf` resolves a reference against the plan's tables; `events` are the pipeline's.
    pub fn new(
        ctx: &'a mut Ctx,
        enc: &'a mut Enc,
        step: StepCx,
        buf: &'a dyn Fn(BufRef) -> Result<Buf>,
        events: &'a [SharedEvent],
    ) -> DevEnc<'a> {
        DevEnc {
            ctx,
            enc,
            call: step.clone(),
            fast: step.fast,
            step,
            map: Map {
                buf,
                slot_buf: None,
                hints: &[],
                focus: None,
            },
            events,
            psos: Vec::new(),
            ids: HashMap::new(),
            regs: HashMap::new(),
            hist: &[],
            seqs: &[],
            hists: &[],
            focused: None,
            taps: &[],
            tapped: Vec::new(),
            held: None,
            behind: false,
            err: None,
        }
    }

    /// The sequence's token history ([`HostIo::history`] of the host islands).
    pub fn with_history(mut self, hist: &'a [u32]) -> DevEnc<'a> {
        self.hist = hist;
        self
    }

    /// BAT-03. The call's sequences in row order ([`Encoder::seqs`]), the bytes per row of the
    /// value parts (`Decls.hints`: a focused `Val` reference is shifted by its sequence's first
    /// row), and the state of each slot (`slot_buf(slot, r)`: a focused `State` reference). One
    /// sequence or none: `per_seq` never focuses, `buf` resolves everything.
    pub fn with_seqs(
        mut self,
        seqs: &'a [SeqRows],
        hints: &'a [Hint],
        slot_buf: &'a dyn Fn(usize, BufRef) -> Result<Buf>,
    ) -> DevEnc<'a> {
        self.seqs = seqs;
        self.map.hints = hints;
        self.map.slot_buf = Some(slot_buf);
        self
    }

    /// BAT-03. The token history of each sequence of [`DevEnc::with_seqs`] (by index), for the
    /// host islands of a focused sequence.
    pub fn with_histories(mut self, hists: &'a [&'a [u32]]) -> DevEnc<'a> {
        self.hists = hists;
        self
    }

    /// The activations to tap (`base` names); others are skipped.
    pub fn with_taps(mut self, taps: &'a [&'a str]) -> DevEnc<'a> {
        self.taps = taps;
        self
    }

    /// The tapped activations so far, in tap order.
    pub fn take_taps(&mut self) -> Vec<Tapped> {
        std::mem::take(&mut self.tapped)
    }

    /// Encode-ahead: the call is encoded, not run. Its host writes are held for the commit
    /// ([`DevEnc::finish_ahead`]), and a host island or a tap, which reads what the device wrote,
    /// fails it with [`Error::Unsupported`].
    pub fn ahead(mut self) -> DevEnc<'a> {
        self.held = Some(HeldHost::default());
        self
    }

    /// The host's part of an encode-ahead, or the first kept error.
    pub fn finish_ahead(&mut self) -> Result<HeldHost> {
        self.kept()?;
        Ok(self.held.take().unwrap_or_default())
    }

    fn needs_results(&self, what: &str) -> Result<()> {
        match self.held {
            Some(_) => Err(Error::Unsupported(format!("encode-ahead: a {what}"))),
            None => Ok(()),
        }
    }

    /// Seed the registers (the sequences' kept registers, [`crate::plan::device::SEQ_REG`]):
    /// `(focused slot or None, key, value)`.
    pub fn with_regs(mut self, r: Vec<RegEntry>) -> Self {
        for (slot, k, v) in r {
            self.regs.insert((slot, k), v);
        }
        self
    }

    /// The registers a sequence keeps across its calls (keys under
    /// [`crate::plan::device::SEQ_REG`]), as [`DevEnc::with_regs`] takes them.
    pub fn seq_regs(&self) -> Vec<RegEntry> {
        self.regs
            .iter()
            .filter(|((_, k), _)| k.starts_with(crate::plan::device::SEQ_REG))
            .map(|(&(slot, k), &v)| (slot, k, v))
            .collect()
    }

    /// Commits what is open, waits for it, and returns the first kept error.
    pub fn finish(&mut self) -> Result<()> {
        let done = self.enc.finish().map(|_| ());
        match self.err.take() {
            Some(e) => Err(e),
            None => done,
        }
    }

    fn keep(&mut self, e: Error) {
        if self.err.is_none() {
            self.err = Some(e);
        }
    }

    fn kept(&mut self) -> Result<()> {
        self.err.take().map_or(Ok(()), Err)
    }

    fn get(&self, b: BufRef) -> Result<Buf> {
        self.map.get(b)
    }

    /// The token history the host islands see now.
    fn history(&self) -> &'a [u32] {
        match self.focused {
            Some(i) if !self.seqs.is_empty() => self.hists.get(i).copied().unwrap_or(&[]),
            _ => self.hist,
        }
    }

    fn event(&self, ev: u8) -> Result<SharedEvent> {
        self.events
            .get(ev as usize)
            .cloned()
            .ok_or_else(|| Error::Internal(format!("event {ev} of {}", self.events.len())))
    }

    fn add_pso(&mut self, entry: &str, p: Pso) -> PsoId {
        let id = self.psos.len() as PsoId;
        self.psos.push(p);
        self.ids.insert(entry.to_owned(), id);
        id
    }
}

impl Encoder for DevEnc<'_> {
    fn step(&self) -> &StepCx {
        &self.step
    }
    fn allow_rounding(&mut self, allowed: bool) {
        self.call.fast = self.fast && allowed;
        self.step.fast = self.call.fast;
    }
    fn pso(&mut self, entry: &str) -> Result<PsoId> {
        if let Some(&id) = self.ids.get(entry) {
            return Ok(id);
        }
        let p = self.ctx.pso(entry)?;
        Ok(self.add_pso(entry, p))
    }
    fn pso_src(&mut self, entry: &str, src: &str) -> Result<PsoId> {
        if let Some(&id) = self.ids.get(entry) {
            return Ok(id);
        }
        let p = self.ctx.pso_src(entry, src)?;
        Ok(self.add_pso(entry, p))
    }
    fn launch(&mut self, l: Launch) {
        if self.err.is_some() || l.grid.contains(&0) {
            return;
        }
        let Some(pso) = self.psos.get(l.pso as usize).cloned() else {
            let n = self.psos.len();
            return self.keep(Error::Internal(format!(
                "{}: pipeline {} of {n}",
                l.name, l.pso
            )));
        };
        let bufs = match l
            .bufs
            .iter()
            .map(|b| self.get(*b))
            .collect::<Result<Vec<_>>>()
        {
            Ok(b) => b,
            Err(e) => return self.keep(e),
        };
        let refs: Vec<&Buf> = bufs.iter().collect();
        let [x, y, z] = l.grid;
        self.enc.dispatch(
            &l.name,
            &pso,
            &refs,
            &l.params,
            (x as usize, y as usize, z as usize),
            l.threads as usize,
        );
    }
    fn write(&mut self, to: BufRef, bytes: &[u8]) -> Result<()> {
        let d = self.get(to)?;
        if bytes.len() > d.len {
            return Err(Error::Internal(format!(
                "write of {} bytes into {to:?}",
                bytes.len()
            )));
        }
        match &mut self.held {
            Some(held) => held.writes.push((d, bytes.to_vec())),
            None => {
                if self.behind {
                    self.enc.finish()?;
                }
                d.write(bytes);
            }
        }
        Ok(())
    }
    fn commit(&mut self) {
        if self.held.is_none() {
            self.enc.commit();
        }
    }
    fn barrier(&mut self) {
        self.enc.barrier();
    }
    fn wait(&mut self, ev: u8, v: u64) {
        match self.event(ev) {
            Ok(e) => self.enc.wait_event(&e, v),
            Err(e) => self.keep(e),
        }
    }
    fn signal(&mut self, ev: u8, v: u64) {
        match self.event(ev) {
            Ok(e) => self.enc.signal_event(&e, v),
            Err(e) => self.keep(e),
        }
    }
    fn host(&mut self, job: HostJob) -> Result<()> {
        self.kept()?;
        self.needs_results("host island")?;
        self.enc.finish()?;
        job(&mut HostView {
            map: self.map,
            hist: self.history(),
        })
    }
    fn at_start(&mut self, uses: &[BufRef], job: HostJob) -> Result<()> {
        self.kept()?;
        let resolved = uses.iter().map(|&b| Ok((b, self.get(b)?)));
        let mut view = StartView(resolved.collect::<Result<_>>()?);
        if let Some(held) = &mut self.held {
            held.jobs.push((view, job));
            return Ok(());
        }
        if self.behind {
            self.enc.finish()?;
        }
        job(&mut view)
    }
    fn regs(&mut self, key: &'static str) -> &mut [u64; 6] {
        let slot = self.map.focus.map(|f| f.1);
        self.regs.entry((slot, key)).or_insert([0; 6])
    }
    fn history(&self) -> &[u32] {
        DevEnc::history(self)
    }
    fn seqs(&self) -> &[SeqRows] {
        self.seqs
    }
    /// Under focus, when both bindings of `b` are ranges of one allocation and the focused one is
    /// not the lower.
    fn state_delta(&mut self, b: BufRef) -> Option<u64> {
        let focus = self.map.focus?;
        let focused = self.map.get(b).ok()?;
        self.map.focus = None;
        let whole = self.map.get(b);
        self.map.focus = Some(focus);
        let whole = whole.ok()?;
        let bytes = focused.off.checked_sub(whole.off)?;
        (focused.raw_id() == whole.raw_id()).then_some(bytes as u64)
    }
    fn focus(&mut self, i: Option<usize>) -> Result<()> {
        let Some(i) = i else {
            self.focused = None;
            self.map.focus = None;
            self.step = self.call.clone();
            return Ok(());
        };
        if self.seqs.is_empty() && i == 0 {
            return Ok(());
        }
        let s = self.seqs.get(i).ok_or_else(|| {
            Error::InvalidInput(format!("focus {i} of {} sequences", self.seqs.len()))
        })?;
        if s.rows.end > self.call.nt || s.rows.is_empty() {
            return Err(Error::InvalidInput(format!(
                "sequence {i}: rows {:?} of {}",
                s.rows, self.call.nt
            )));
        }
        let mut st = self.call.clone();
        st.nt = s.rows.len();
        st.p0 = s.pos0;
        st.sampling = self.call.sampling.narrowed(s.rows.clone());
        st.want = self
            .call
            .want
            .iter()
            .filter(|&&w| s.rows.contains(&(w as usize)))
            .map(|&w| w - s.rows.start as u32)
            .collect();
        self.step = st;
        self.focused = Some(i);
        self.map.focus = Some((s.rows.start, s.slot));
        Ok(())
    }
    fn tap(&mut self, base: &str, layer: i32, b: BufRef, ne0: usize, rows: usize) -> Result<()> {
        if !self.taps.contains(&base) {
            return Ok(());
        }
        let name = if layer >= 0 {
            format!("{base}-{layer}")
        } else {
            base.to_owned()
        };
        if self.tapped.iter().any(|t| t.0 == name) {
            return Ok(());
        }
        self.needs_results("tap")?;
        let d = self.get(b)?;
        self.kept()?;
        self.enc.finish()?;
        self.tapped.push((name, ne0, rows, d.read_f32(ne0 * rows)));
        Ok(())
    }
}

/// What one call's encoding gets besides the plan's buffers ([`super::plan_dev::PlanDev`]'s
/// [`crate::plan::device::CallDev`] calls).
pub(crate) struct Call<'s> {
    hist: &'s [u32],
    /// The sequences, their value hints, the slot map of a focused `State` reference, the
    /// histories ([`DevEnc::with_seqs`], [`DevEnc::with_histories`]).
    seqs: Option<SeqCall<'s>>,
    /// The sequence registers carried in ([`DevEnc::with_regs`]).
    regs: Vec<RegEntry>,
}

type SeqCall<'s> = (
    &'s [SeqRows],
    &'s [Hint],
    &'s dyn Fn(usize, BufRef) -> Result<Buf>,
    &'s [&'s [u32]],
);

impl<'s> Call<'s> {
    /// One sequence with history `hist`.
    pub(crate) fn of(hist: &'s [u32]) -> Call<'s> {
        Call {
            hist,
            seqs: None,
            regs: Vec::new(),
        }
    }

    /// The sequences of a batched call (the first one's history is the call's).
    pub(crate) fn seqs(
        seqs: &'s [SeqRows],
        hints: &'s [Hint],
        slot_buf: &'s dyn Fn(usize, BufRef) -> Result<Buf>,
        hists: &'s [&'s [u32]],
    ) -> Call<'s> {
        Call {
            hist: hists.first().copied().unwrap_or(&[]),
            seqs: Some((seqs, hints, slot_buf, hists)),
            regs: Vec::new(),
        }
    }

    /// Carry the sequence registers `regs` in ([`encode`] returns what the call left).
    pub(crate) fn regs(mut self, regs: Vec<RegEntry>) -> Call<'s> {
        self.regs = regs;
        self
    }

    /// `dev` encoding this call.
    fn over<'a>(self, dev: DevEnc<'a>) -> DevEnc<'a>
    where
        's: 'a,
    {
        let dev = dev.with_history(self.hist).with_regs(self.regs);
        match self.seqs {
            Some((seqs, hints, slot_buf, hists)) => {
                dev.with_seqs(seqs, hints, slot_buf).with_histories(hists)
            }
            None => dev,
        }
    }
}

/// One encoder over `emit` on `ctx`, run and waited for: the sequence registers the call leaves.
/// With `open` the call goes to the end of that stream instead, neither committed nor waited for.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode(
    ctx: &mut Ctx,
    commit_every: usize,
    events: &[SharedEvent],
    step: StepCx,
    buf: &dyn Fn(BufRef) -> Result<Buf>,
    call: Call<'_>,
    open: Option<&mut Enc>,
    emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
) -> Result<Vec<RegEntry>> {
    if let Some(enc) = open {
        let behind = enc.n_dispatch > 0;
        let mut dev = call.over(DevEnc::new(ctx, enc, step, buf, events));
        dev.behind = behind;
        emit(&mut dev)?;
        dev.kept()?;
        return Ok(dev.seq_regs());
    }
    let mut enc = Enc::new(ctx, commit_every);
    let mut dev = call.over(DevEnc::new(ctx, &mut enc, step, buf, events));
    let emitted = emit(&mut dev);
    let finished = dev.finish();
    emitted.and(finished).map(|()| dev.seq_regs())
}

/// A call encoded and not run: its stream, the host's part, the sequence registers it leaves.
pub(crate) struct Held {
    pub(crate) enc: Enc,
    pub(crate) host: HeldHost,
    pub(crate) regs: Vec<RegEntry>,
}

/// [`encode`] without running it ([`DevEnc::ahead`]). `None`: the call needs the device's results
/// while it encodes (a host island, a tap), or its stream cannot be held.
pub(crate) fn encode_ahead(
    ctx: &mut Ctx,
    events: &[SharedEvent],
    step: StepCx,
    buf: &dyn Fn(BufRef) -> Result<Buf>,
    call: Call<'_>,
    emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
) -> Result<Option<Held>> {
    let mut enc = Enc::new(ctx, 0);
    let mut dev = call.over(DevEnc::new(ctx, &mut enc, step, buf, events).ahead());
    let emitted = emit(&mut dev);
    let encoded = emitted.and_then(|()| Ok((dev.finish_ahead()?, dev.seq_regs())));
    match encoded {
        Ok((host, regs)) if enc.can_defer() => Ok(Some(Held { enc, host, regs })),
        Ok(_) | Err(Error::Unsupported(_)) => {
            enc.discard();
            Ok(None)
        }
        Err(e) => {
            enc.discard();
            Err(e)
        }
    }
}

pub(crate) fn check_seqs(seqs: &[SeqRows], hists: &[&[u32]]) -> Result<()> {
    if seqs.len() == hists.len() {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "{} sequences, {} histories",
        seqs.len(),
        hists.len()
    )))
}
