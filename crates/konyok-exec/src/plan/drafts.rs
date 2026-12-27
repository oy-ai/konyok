// SPDX-License-Identifier: Apache-2.0

//! The drafts of the attached MTP head: the passes of one slot ([`PlanModel::mtp_draft`]) and those of
//! several slots at once ([`PlanModel::mtp_draft_many`]). The passes write the head's own state only;
//! the verify that follows is what moves the sequence.
//!
//! The head's state holds every position's trunk row with the token after it. The trunk rows are
//! those of the last forward, so what a forward's drafts leave out ([`Gap`]) is filled before the next
//! draft and before the next forward ([`PlanModel::mtp_catch_up`]).
//!
//! Every pass may round its products, whatever its requests ask for: a draft is checked before it
//! counts, so the text never depends on one.

use super::device::{CallDev, Fwd, GEMV_T, class_of, no_dev, tokens_at, words_at};
use super::run::{CallKind, PlanModel, plan_of};
use crate::mk::q_mtp::Pass;
use konyok_core::{Error, Result};
use konyok_graph::DeviceDecode;
use konyok_ir::kernel::{BufRef, RowChains, StepCx};
use konyok_ir::ty::SeqRows;
use konyok_ir::{CallClass, SeqBucket};
use konyok_mdf::schema::AttachKind;
use konyok_tokenizer::TokenId;

/// The most trunk rows of a request's plain steps that wait to be filled into the head's state in one
/// pass.
const PILE: usize = 64;

/// A request's drafts and their confidences.
type Drafted = (Vec<TokenId>, Vec<f32>);

/// One request of a call of the head.
#[derive(Debug, Clone, Copy)]
struct Lane {
    /// Its place among the requests asked for.
    place: usize,
    slot: usize,
    /// Its trunk row, and the position of that row.
    row: usize,
    at: usize,
    last: TokenId,
    drafts: usize,
}

/// Rows of a slot's last forward that the head's state lacks, each with the token after it.
#[derive(Debug, Clone)]
struct Gap {
    slot: usize,
    /// The first of them among the trunk rows, and its position.
    row: usize,
    position: usize,
    next: Vec<TokenId>,
}

impl Gap {
    fn end(&self) -> usize {
        self.position + self.next.len()
    }
}

/// The rows of `gaps` one after the other.
fn gap_rows(gaps: &[Gap]) -> Vec<SeqRows> {
    let mut start = 0;
    let rows = gaps.iter().map(|gap| {
        let first = start;
        start += gap.next.len();
        SeqRows {
            rows: first..start,
            pos0: gap.position,
            slot: gap.slot,
            shift: 0,
        }
    });
    rows.collect()
}

/// The trunk rows of `gaps`, as [`gap_rows`] orders them.
fn gap_trunk(gaps: &[Gap]) -> Vec<u32> {
    let rows = gaps
        .iter()
        .flat_map(|gap| gap.row..gap.row + gap.next.len());
    rows.map(|row| row as u32).collect()
}

impl PlanModel {
    /// [`DeviceDecode::draft_many`] of the MTP head: the passes run for all requests at once, each
    /// request a row, and a pass holds only the requests that want so many drafts. A request whose
    /// trunk row is gone (another slot's forward ran since its last one) drafts nothing.
    pub(super) fn mtp_draft_many(
        &mut self,
        calls: &[(usize, TokenId, usize)],
    ) -> Result<Vec<Drafted>> {
        let mut out: Vec<Drafted> = vec![Drafted::default(); calls.len()];
        let mut lanes: Vec<Lane> = Vec::with_capacity(calls.len());
        for (place, &(slot, last, wanted)) in calls.iter().enumerate() {
            if calls[..place].iter().any(|call| call.0 == slot) {
                return Err(Error::InvalidInput(format!("drafts of slot {slot} twice")));
            }
            self.select(slot)?;
            let Some((at, row)) = self.trunk_row() else {
                continue;
            };
            self.sd().drafts = true;
            let drafts = wanted.min(GEMV_T).min(self.opts.n_ctx - at);
            if drafts > 0 {
                lanes.push(Lane {
                    place,
                    slot,
                    row,
                    at,
                    last,
                    drafts,
                });
            }
        }
        lanes.sort_by_key(|lane| std::cmp::Reverse(lane.drafts));
        let most = if self.runs_together() {
            self.call_rows()
        } else {
            1
        };
        let mut left = lanes.as_slice();
        while !left.is_empty() {
            let (lanes, rest) = left.split_at(self.lanes_that_fit(&left[..left.len().min(most)])?);
            left = rest;
            if let [lane] = lanes {
                self.select(lane.slot)?;
                out[lane.place] = self.mtp_draft(lane.last, lane.drafts)?;
                continue;
            }
            for (lane, drafted) in lanes.iter().zip(self.draft_lanes(lanes)?) {
                out[lane.place] = drafted;
            }
        }
        Ok(out)
    }

    /// How many of `lanes` (at least one) have a place for all their drafts in the head's buffer.
    fn lanes_that_fit(&self, lanes: &[Lane]) -> Result<usize> {
        let held = (self.head_buffers()?.1.len / 4) as usize;
        let mut sum = 0;
        let fit = lanes.iter().take_while(|lane| {
            sum += lane.drafts;
            sum <= held
        });
        Ok(fit.count().max(1))
    }

    /// Whether the head's passes may hold rows of several slots.
    fn runs_together(&self) -> bool {
        self.pool.is_some() && self.dev.dev.as_ref().is_some_and(|dev| dev.batches())
    }

    /// The position of the selected slot's last row and its place in the trunk rows of the last
    /// forward; `None` when that forward did not run it.
    fn trunk_row(&self) -> Option<(usize, usize)> {
        let at = self.seq().pos().checked_sub(1)?;
        let forward = self.dev.per[self.cur]
            .fwd
            .filter(|forward| forward.epoch == self.dev.epoch)?;
        forward.row_of(at).map(|row| (at, row))
    }

    /// The drafts of `lanes`, most drafts first. Every slot's region grows before the first pass.
    fn draft_lanes(&mut self, lanes: &[Lane]) -> Result<Vec<Drafted>> {
        let needs: Vec<(usize, usize)> = lanes
            .iter()
            .map(|lane| (lane.slot, lane.at + lane.drafts))
            .collect();
        let mut gaps = Vec::new();
        for lane in lanes {
            self.cur = lane.slot;
            gaps.extend(self.gap(None));
        }
        self.dev.ahead = None;
        let mut dev = self.dev.dev.take().ok_or_else(no_dev)?;
        dev.select_part(0);
        let made = self.room_for(dev.as_mut(), &needs).and_then(|()| {
            for &(slot, end) in &needs {
                self.cur = slot;
                self.hold_live(end)?;
                let slot = self.sd();
                slot.high = slot.high.max(end);
            }
            self.lane_passes(dev.as_mut(), lanes, &gaps)
        });
        dev.select_part(0);
        self.dev.dev = Some(dev);
        if made.is_ok() {
            for lane in lanes {
                self.mark_filled(lane.slot, lane.at + 1, Some(lane.last));
            }
        }
        made
    }

    /// The passes of [`PlanModel::draft_lanes`], in one stream where the device chains calls: a fill of
    /// `gaps`, then the drafts.
    fn lane_passes(
        &mut self,
        dev: &mut dyn CallDev,
        lanes: &[Lane],
        gaps: &[Gap],
    ) -> Result<Vec<Drafted>> {
        let counts: Vec<usize> = lanes.iter().map(|lane| lane.drafts).collect();
        let mut tokens: Vec<TokenId> = gaps.iter().flat_map(|gap| gap.next.clone()).collect();
        let missing = tokens.len();
        tokens.extend(lanes.iter().map(|lane| lane.last));
        let passes = crate::mk::q_mtp_draft::lanes(&counts, missing)?;
        if missing > 0 {
            self.prepare_dev(dev, CallKind::Draft, gap_class(gaps, missing))?;
        }
        for &(_, width) in passes.iter().rev() {
            self.prepare_dev(dev, CallKind::Draft, head_class(width))?;
        }
        let (token_rows, drafted) = self.head_buffers()?;
        put_tokens(dev, token_rows, &tokens)?;
        let chained = dev.chain_begin()?;
        let mut ran = match gaps {
            [] => Ok(()),
            gaps => self.head_rows(dev, Pass::fill(), &gap_rows(gaps), gap_trunk(gaps)),
        };
        for (depth, &(pass, width)) in passes.iter().enumerate() {
            if ran.is_err() {
                break;
            }
            let rows: Vec<SeqRows> = lanes[..width]
                .iter()
                .enumerate()
                .map(|(row, lane)| SeqRows {
                    rows: row..row + 1,
                    pos0: lane.at + depth,
                    slot: lane.slot,
                    shift: 0,
                })
                .collect();
            let from = match depth {
                0 => lanes.iter().map(|lane| lane.row as u32).collect(),
                _ => Vec::new(),
            };
            ran = self.head_rows(dev, pass, &rows, from);
        }
        let ended = if chained { dev.chain_end() } else { Ok(()) };
        dev.take_regs();
        ran.and(ended)?;
        let made: usize = counts.iter().sum();
        let picked = tokens_at(dev, drafted, 0, made);
        let sureness = self.sureness(dev, 0, made);
        let mut out = vec![Drafted::default(); lanes.len()];
        for (pass, width) in passes {
            let first = pass.slot.unwrap_or(0);
            for (lane, one) in out.iter_mut().enumerate().take(width) {
                one.0.extend(picked.get(first + lane));
                one.1.extend(sureness.get(first + lane));
            }
        }
        Ok(out)
    }

    /// The head's buffers of the tokens its first pass takes and of the drafts it makes.
    fn head_buffers(&self) -> Result<(BufRef, BufRef)> {
        let part = self
            .att
            .index_of(CallKind::Draft)
            .and_then(|part| self.att.parts.get(part))
            .ok_or_else(|| Error::Unsupported(self.att.why(CallKind::Draft)))?;
        match ["q.mtp.tok", "q.mtp.am"].map(|name| part.ld.scratch_ref(name)) {
            [Some(tokens), Some(drafts)] => Ok((tokens, drafts)),
            _ => Err(Error::Internal(
                "MTP part: no q.mtp.tok / q.mtp.am scratch (plan it first)".into(),
            )),
        }
    }

    /// One pass of the head over `rows` of one or several slots (from row 0 on, in order). `from`:
    /// the trunk row each row reads (empty: as `pass` says).
    pub(super) fn head_rows(
        &mut self,
        dev: &mut dyn CallDev,
        pass: Pass,
        rows: &[SeqRows],
        from: Vec<u32>,
    ) -> Result<()> {
        if let [one] = rows {
            self.cur = one.slot;
            let mut pass = pass;
            if let Some(&row) = from.first() {
                pass.trunk_row = Some(row as usize);
            }
            return self.head_pass(dev, &(pass, one.rows.len(), one.pos0));
        }
        let count = rows.last().map_or(0, |seq| seq.rows.end);
        let class = head_class(count);
        self.prepare_dev(dev, CallKind::Draft, class)?;
        let step = StepCx {
            class,
            nt: count,
            p0: rows.first().map_or(0, |seq| seq.pos0),
            max_t: self.ld.max_t(),
            max_ctx: self.opts.n_ctx,
            want: from.into_iter().collect(),
            sampling: RowChains::default(),
            drafts: false,
            fast: true,
            pipe: None,
            prefix: "",
        };
        let (index, plan) = self.head_plan(class)?;
        let hints = self.att.parts[index].plans[plan].decl.hints.clone();
        let view = self.slot_state(rows.iter().map(|seq| seq.slot));
        let state = move |slot: usize, range| view(slot, super::state::part_ref(1 + index, range));
        let texts: Vec<Vec<u32>> = rows
            .iter()
            .map(|seq| std::mem::take(&mut self.dev.per[seq.slot].hist))
            .collect();
        let histories: Vec<&[u32]> = texts.iter().map(Vec::as_slice).collect();
        let regs = pass.regs();
        let ran = dev.run_seqs(step, rows, &histories, &hints, &state, &mut |e| {
            *e.regs(crate::mk::q_mtp::R_PASS) = regs;
            self.emit(CallKind::Draft, e)
        });
        for (seq, text) in rows.iter().zip(texts) {
            self.dev.per[seq.slot].hist = text;
        }
        ran
    }

    /// The head's part and its plan for calls of `class`, built on first use.
    fn head_plan(&mut self, class: CallClass) -> Result<(usize, usize)> {
        let (max_rows, context) = (self.ld.max_t(), self.opts.n_ctx);
        let why = self.att.why(CallKind::Draft);
        let index = self.att.index_of(CallKind::Draft);
        let index = index.ok_or(Error::Unsupported(why))?;
        let part = &mut self.att.parts[index];
        let (graph, plans) = (&part.g, &mut part.plans);
        let plan = plan_of(graph, &mut part.ld, plans, max_rows, context, class)?;
        Ok((index, plan))
    }
}

/// The class of the fill pass of `gaps`, `rows` rows in all.
fn gap_class(gaps: &[Gap], rows: usize) -> CallClass {
    match gaps {
        [_] => class_of(rows, false),
        _ => head_class(rows),
    }
}

/// Writes `tokens` into the head's token rows from row 0.
fn put_tokens(dev: &mut dyn CallDev, token_rows: BufRef, tokens: &[TokenId]) -> Result<()> {
    let bytes: Vec<u8> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let len = bytes.len() as u64;
    if len > token_rows.len {
        return Err(Error::Internal(format!(
            "MTP passes: {} token rows, the head holds {}",
            tokens.len(),
            token_rows.len / 4
        )));
    }
    dev.bytes(BufRef { len, ..token_rows })
        .copy_from_slice(&bytes);
    Ok(())
}

/// The class of a pass over `rows` rows, each or some of another slot (one row: one slot's).
pub(super) fn head_class(rows: usize) -> CallClass {
    match rows {
        1 => class_of(1, false),
        _ => CallClass {
            seqs: SeqBucket::Many,
            ..class_of(rows.min(GEMV_T), false)
        },
    }
}

impl PlanModel {
    /// BAT-07. `n` MTP drafts after `last` for the selected slot (`mtp_draft` of the q engine:
    /// one pass over the slot's trunk rows the head has not seen, up to position `pos - 1` with
    /// `last`, then `n - 1` chained one-row passes, `crate::mk::q_mtp_draft::draft`; more unseen
    /// rows than [`GEMV_T`] are filled first). The trunk rows (`q.mtp.h`) are those of
    /// the last target forward, so the drafts run right after the forward that ran the slot's
    /// rows (after a batched verify each slot reads its span's rows); a later forward, or a
    /// position outside the slot's rows, is refused. The slot's region grows to the last draft's
    /// position first; drafts past the context are left out. Each pass runs as its own call with the pass in
    /// register `q.mtp.pass`.
    pub(super) fn mtp_draft(
        &mut self,
        last: TokenId,
        n: usize,
    ) -> Result<(Vec<TokenId>, Vec<f32>)> {
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let (at, row) = self.trunk_row().ok_or_else(|| {
            Error::InvalidInput(format!(
                "slot {}: position {} is not behind a row of the last forward (MTP drafts run \
                 right after the slot's forward)",
                self.cur,
                self.seq().pos()
            ))
        })?;
        let n = n.min(self.opts.n_ctx - at);
        self.sd().drafts = true;
        let whole = Gap {
            slot: self.cur,
            row,
            position: at,
            next: vec![last],
        };
        let mut gap = self.gap(Some(last)).unwrap_or_else(|| whole.clone());
        if gap.next.len() > GEMV_T {
            gap.next.pop();
            self.mtp_fill(&gap)?;
            gap = whole;
        }
        let passes = crate::mk::q_mtp_draft::draft(gap.row, gap.next.len(), gap.position, n)?;
        let made = self.with_head(at + n, |model, dev| {
            model.mtp_passes(dev, &passes, &gap.next)
        })?;
        self.mark_filled(self.cur, at + 1, Some(last));
        Ok(made)
    }

    /// Runs `passes` on the device (taken out of the model while they emit) with room for the
    /// selected slot's positions before `end`.
    fn with_head<Made>(
        &mut self,
        end: usize,
        passes: impl FnOnce(&mut PlanModel, &mut dyn CallDev) -> Result<Made>,
    ) -> Result<Made> {
        self.dev.ahead = None;
        let mut dev = self.dev.dev.take().ok_or_else(no_dev)?;
        dev.select_part(0);
        let made = self.reserve(dev.as_mut(), end).and_then(|()| {
            if end > self.seq().pos() {
                self.hold_live(end)?;
            }
            let slot = self.sd();
            slot.high = slot.high.max(end);
            passes(self, dev.as_mut())
        });
        dev.select_part(0);
        self.dev.dev = Some(dev);
        made
    }

    /// [`PlanModel::mtp_draft`]'s passes with `tokens` in the head's token rows.
    fn mtp_passes(
        &mut self,
        dev: &mut dyn CallDev,
        passes: &[(Pass, usize, usize)],
        tokens: &[TokenId],
    ) -> Result<Drafted> {
        let drafted = self.start(dev, passes, tokens)?;
        for pass in passes {
            self.head_pass(dev, pass)?;
        }
        let made = passes.len().min((drafted.len / 4) as usize);
        let sure = self.sureness(dev, 0, made);
        Ok((tokens_at(dev, drafted, 0, made), sure))
    }

    /// The head is planned and ready for the selected slot's `passes`, their `tokens` are in place:
    /// the buffer of the drafts.
    fn start(
        &mut self,
        dev: &mut dyn CallDev,
        passes: &[(Pass, usize, usize)],
        tokens: &[TokenId],
    ) -> Result<BufRef> {
        for &(_, rows, _) in passes {
            self.head_plan(class_of(rows, false))?;
        }
        if let Some(&(_, rows, _)) = passes.first() {
            self.prepare_dev(dev, CallKind::Draft, class_of(rows, false))?;
        }
        let (token_rows, drafted) = self.head_buffers()?;
        put_tokens(dev, token_rows, tokens)?;
        Ok(drafted)
    }

    /// The rows of the selected slot's last forward up to its position that the head's state lacks and
    /// whose next token is known (`next` follows the sequence); `None`: none, or the forward's
    /// rows are gone.
    fn gap(&self, next: Option<TokenId>) -> Option<Gap> {
        let forward = self.last_forward()?;
        let text = &self.dev.per[self.cur].hist;
        let mut tokens = text
            .get(forward.held_from() + 1..self.seq().pos())?
            .to_vec();
        tokens.extend(next);
        self.lacking(&forward, &tokens)
    }

    /// [`PlanModel::gap`] for a slot the coming call does not run: the tokens its last forward chose
    /// follow its rows. Its sequence may still hold drafts that forward refused.
    fn gap_as_chosen(&self) -> Option<Gap> {
        let forward = self.last_forward()?;
        let (slot, position) = (&self.dev.per[self.cur], self.seq().pos());
        let undone = forward.end() - position;
        if undone == 0 && slot.picks.len() == forward.nr {
            let mut tokens = slot
                .hist
                .get(forward.held_from() + 1..=forward.start)?
                .to_vec();
            tokens.extend(&slot.picks);
            return self.lacking(&forward, &tokens);
        }
        self.gap(slot.picks.iter().rev().nth(undone).copied())
    }

    /// The selected slot's last forward, while its trunk rows are there and its position is behind
    /// one of them.
    fn last_forward(&self) -> Option<Fwd> {
        let position = self.seq().pos();
        self.dev.per[self.cur].fwd.filter(|forward| {
            let ends = forward.held_from() + 1..=forward.end();
            forward.epoch == self.dev.epoch && ends.contains(&position)
        })
    }

    /// What the head's state lacks of the selected slot's `forward`, whose rows `tokens` follow.
    fn lacking(&self, forward: &Fwd, tokens: &[TokenId]) -> Option<Gap> {
        let mut filled = forward.filled;
        if filled > 0
            && tokens
                .get(filled - 1)
                .is_some_and(|&next| next != forward.after)
        {
            filled -= 1;
        }
        let missing = tokens.get(filled..).filter(|rows| !rows.is_empty())?;
        Some(Gap {
            slot: self.cur,
            row: forward.first_row - forward.behind + filled,
            position: forward.held_from() + filled,
            next: missing.to_vec(),
        })
    }

    /// The head's state holds the positions before `end` of `slot`'s last forward, the last of them
    /// with `after` as the token that follows it.
    fn mark_filled(&mut self, slot: usize, end: usize, after: Option<TokenId>) {
        if let (Some(forward), Some(after)) = (self.dev.per[slot].fwd.as_mut(), after) {
            forward.filled = end.saturating_sub(forward.held_from());
            forward.after = after;
        }
    }

    /// Fills `gap` of the selected slot (the q engine's `mtp_fill_chunk`).
    fn mtp_fill(&mut self, gap: &Gap) -> Result<()> {
        let streams = crate::mk::q::Hp::of(&self.ld)?.hc;
        let rows = gap.next.len();
        let mut passes =
            crate::mk::q_mtp_draft::fill(rows, gap.position, self.opts.ubatch, streams)?;
        for (pass, _, _) in &mut passes {
            pass.trunk_row = pass.trunk_row.map(|row| gap.row + row);
        }
        self.with_head(gap.end(), |model, dev| {
            model.start(dev, &passes, &gap.next)?;
            passes
                .iter()
                .try_for_each(|pass| model.head_pass(dev, pass))
        })?;
        self.mark_filled(gap.slot, gap.end(), gap.next.last().copied());
        Ok(())
    }

    /// Fills `gaps`, of one slot each: in one pass where the device runs rows of several slots.
    fn mtp_fill_many(&mut self, gaps: &[Gap]) -> Result<()> {
        let rows: usize = gaps.iter().map(|gap| gap.next.len()).sum();
        if gaps.len() < 2 || rows > self.call_rows() || !self.runs_together() {
            for gap in gaps {
                self.cur = gap.slot;
                self.mtp_fill(gap)?;
            }
            return Ok(());
        }
        let needs: Vec<(usize, usize)> = gaps.iter().map(|gap| (gap.slot, gap.end())).collect();
        self.dev.ahead = None;
        let mut dev = self.dev.dev.take().ok_or_else(no_dev)?;
        dev.select_part(0);
        let filled = self
            .room_for(dev.as_mut(), &needs)
            .and_then(|()| self.fill_together(dev.as_mut(), gaps, rows));
        dev.select_part(0);
        self.dev.dev = Some(dev);
        filled?;
        for gap in gaps {
            self.mark_filled(gap.slot, gap.end(), gap.next.last().copied());
        }
        Ok(())
    }

    fn fill_together(&mut self, dev: &mut dyn CallDev, gaps: &[Gap], rows: usize) -> Result<()> {
        let class = gap_class(gaps, rows);
        self.head_plan(class)?;
        self.prepare_dev(dev, CallKind::Draft, class)?;
        let tokens: Vec<TokenId> = gaps.iter().flat_map(|gap| gap.next.clone()).collect();
        put_tokens(dev, self.head_buffers()?.0, &tokens)?;
        self.head_rows(dev, Pass::fill(), &gap_rows(gaps), gap_trunk(gaps))?;
        dev.take_regs();
        Ok(())
    }

    /// The next forward of the selected slot, `tokens` of `kind`, when its trunk rows can go behind
    /// those the head's state still lacks: these stay, and one pass fills many steps' rows. `None`:
    /// nothing is lacking, there is no more room, or another slot's rows would wait too.
    pub(super) fn pile(&self, kind: CallKind, tokens: &[TokenId]) -> Option<Fwd> {
        let rows = tokens.len();
        let slot = &self.dev.per[self.cur];
        if !slot.drafts || kind != CallKind::Tokens || rows > GEMV_T {
            return None;
        }
        let last = self.last_forward()?;
        let gap = self.gap(tokens.first().copied())?;
        let (start, held_from) = (self.seq().pos(), last.held_from());
        let behind = start - held_from;
        let first_row = last.first_row - last.behind + behind;
        let others = self.dev.per.iter().enumerate().any(|(other, slot)| {
            let waits = |fwd: &Fwd| fwd.epoch == self.dev.epoch && fwd.filled < fwd.behind + fwd.nr;
            other != self.cur && slot.drafts && !slot.idle && slot.fwd.as_ref().is_some_and(waits)
        });
        if others || first_row + rows > PILE.min(self.ld.max_t()) {
            return None;
        }
        Some(Fwd {
            epoch: self.dev.epoch,
            first_row,
            start,
            nr: rows,
            behind,
            filled: gap.position - held_from,
            after: slot.hist.get(gap.position).copied()?,
        })
    }

    /// Whether a slot's rows of more than its last forward wait for the head.
    pub(super) fn piled(&self) -> bool {
        self.dev.per.iter().any(|slot| {
            let last = slot.fwd.filter(|fwd| fwd.epoch == self.dev.epoch);
            slot.drafts && last.is_some_and(|fwd| fwd.behind > fwd.filled)
        })
    }

    /// The request of `slot` ends: the next one that goes on with its text finds the head's state whole.
    pub(super) fn mtp_settle(&mut self, slot: usize) {
        if slot < self.dev.per.len() && !self.dev.per[slot].idle {
            let selected = std::mem::replace(&mut self.cur, slot);
            self.mtp_catch_up(None);
            self.cur = selected;
        }
    }

    /// While the selected slot's request drafts: fill the head's state for the rows of its last
    /// forward it lacks, up to the last whose next token is known (`next` follows the sequence).
    /// A failed fill ends the filling: the draft call reports the error, and the text never
    /// depends on a draft.
    pub(super) fn mtp_catch_up(&mut self, next: Option<TokenId>) {
        if !self.sd().drafts {
            return;
        }
        let gap = self.gap(next);
        if gap.is_some_and(|gap| self.mtp_fill(&gap).is_err()) {
            self.sd().drafts = false;
        }
    }

    /// Before a forward, whose rows replace the trunk rows of every slot: [`PlanModel::mtp_catch_up`]
    /// of all slots the last one ran, together. `calls`: the forward's slots and first tokens; the
    /// next token of another slot is the one its last forward chose.
    pub(super) fn mtp_catch_up_all(&mut self, calls: &[(usize, Option<TokenId>)]) {
        let selected = self.cur;
        let mut gaps = Vec::new();
        for slot in 0..self.dev.per.len() {
            if self.dev.per[slot].drafts && !self.dev.per[slot].idle {
                self.cur = slot;
                let called = calls.iter().find(|call| call.0 == slot);
                gaps.extend(called.map_or_else(|| self.gap_as_chosen(), |call| self.gap(call.1)));
            }
        }
        if self.mtp_fill_many(&gaps).is_err() {
            for gap in gaps {
                self.dev.per[gap.slot].drafts = false;
            }
        }
        self.cur = selected;
    }

    /// One pass of the MTP head for the selected slot: the pass, its rows, its first position.
    fn head_pass(
        &mut self,
        dev: &mut dyn CallDev,
        &(pass, rows, p0): &(Pass, usize, usize),
    ) -> Result<()> {
        let step = self.mtp_step(rows, p0);
        let regs = pass.regs();
        self.prepare_dev(dev, CallKind::Draft, step.class)?;
        let part = 1 + self
            .att
            .index_of(CallKind::Draft)
            .ok_or_else(|| Error::Unsupported(self.att.why(CallKind::Draft)))?;
        let seq = self.seq().clone();
        let state = move |b: BufRef| seq.map(super::state::part_ref(part, b));
        let hist = std::mem::take(&mut self.sd().hist);
        let r = dev.run_slot(step, &hist, &state, &mut |e| {
            *e.regs(crate::mk::q_mtp::R_PASS) = regs;
            self.emit(CallKind::Draft, e)
        });
        self.sd().hist = hist;
        r
    }

    /// The confidences of the drafts `first..first + n` the head's passes left (empty: no switch
    /// rates them); the head's part is selected.
    pub(super) fn sureness(&self, dev: &mut dyn CallDev, first: usize, n: usize) -> Vec<f32> {
        let part = self.att.index_of(CallKind::Draft);
        let sure = part
            .and_then(|part| self.att.parts.get(part))
            .and_then(|part| part.ld.scratch_ref(crate::mk::q_mtp::SURE));
        sure.map_or_else(Vec::new, |sure| {
            words_at(dev, sure, first, n)
                .map(f32::from_le_bytes)
                .collect()
        })
    }

    /// The attention-only passes that put `rows` trunk rows from position `position` into the MTP
    /// head's state (the q engine's `mtp_fill_chunk`): each a [`CallKind::Draft`] call of its step
    /// with its words in the register `q.mtp.pass`. The rows are the last forward's, from its
    /// first; none without an MTP head.
    pub fn mtp_fills(&self, position: usize, rows: usize) -> Result<Vec<(StepCx, [u64; 6])>> {
        if self.att.kind(AttachKind::Mtp).is_none() {
            return Ok(Vec::new());
        }
        let streams = crate::mk::q::Hp::of(&self.ld)?.hc;
        let passes = crate::mk::q_mtp_draft::fill(rows, position, self.opts.ubatch, streams)?;
        Ok(self.mtp_calls(&passes))
    }

    /// The passes of `count` MTP drafts after the forward's one row at position `position`, as
    /// [`PlanModel::mtp_fills`] gives its passes.
    pub fn mtp_drafts(&self, position: usize, count: usize) -> Result<Vec<(StepCx, [u64; 6])>> {
        if self.att.kind(AttachKind::Mtp).is_none() {
            return Ok(Vec::new());
        }
        let passes = crate::mk::q_mtp_draft::draft(0, 1, position, count)?;
        Ok(self.mtp_calls(&passes))
    }

    fn mtp_calls(&self, passes: &[(Pass, usize, usize)]) -> Vec<(StepCx, [u64; 6])> {
        passes
            .iter()
            .map(|(pass, rows, at)| (self.mtp_step(*rows, *at), pass.regs()))
            .collect()
    }

    /// The step of an MTP pass over `rows` rows at position `position`.
    fn mtp_step(&self, rows: usize, position: usize) -> StepCx {
        StepCx {
            class: class_of(rows, false),
            nt: rows,
            p0: position,
            max_t: self.ld.max_t(),
            max_ctx: self.opts.n_ctx,
            want: Default::default(),
            sampling: RowChains::default(),
            drafts: false,
            fast: true,
            pipe: None,
            prefix: "",
        }
    }
}
