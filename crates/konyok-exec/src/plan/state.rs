// SPDX-License-Identifier: Apache-2.0

//! Task W2-14 (S): the sequence state of a plan from `Decls.state`: truncate, export, import
//! (`ds 1319–1421`: `state_align`, `state_window`, `save_seq`, `load_seq`; `q 1362–1441`;
//! `hy 649–683`).
//!
//! Task BAT-04 ( §4): a [`Seq`] per slot over the views of one
//! [`RegionPool`]. A state part of a pool of `cap` positions shared by `slots` sequences holds
//! `cap` raw rows of `t` bytes, then one fixed tail of `f` bytes per slot; a pooled tail
//! ([`Tail::Pooled`]) is one for all slots, `cap / ratio` rows of which a region of `len`
//! positions at `base` owns the `len / ratio` from `base / ratio` on ([`Seq::buffers`]). A
//! sequence addresses its part as if it were alone (rows `[0, max_ctx)`, then its fixed tail at
//! `max_ctx × t`), and [`Seq::map`] turns such a reference into the pool's. A single sequence
//! ([`Seq::new`]) is the pool of one slot whose region is the whole context: `map` is the
//! identity, so its bytes do not change.

use konyok_cache::kvpool::{Move, Region, RegionPool};
use konyok_core::{Error, Result};
use konyok_graph::{SectionLayout, Snap};
use konyok_ir::kernel::{BufId, BufRef, HostIo};
use konyok_plan::plan::Decls;

/// Where a sequence's state lives in its pool: its slot, the region it holds and the pool's size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    pub slot: usize,
    /// First pool position of the slot's region.
    pub base: usize,
    /// Positions of the region.
    pub len: usize,
    /// Positions of the pool.
    pub cap: usize,
    /// Region bases and lengths are multiples of this.
    pub align: usize,
}

/// Rows of a state part that lie in the pool by position: from byte `start` of the part, one of
/// `bytes` bytes per `ratio` positions.
#[derive(Debug, Clone, Copy)]
struct Rows {
    start: u64,
    ratio: usize,
    bytes: u64,
}

impl Rows {
    /// The rows that pool positions `[from, to)` of a region complete.
    fn span(self, id: BufId, from: usize, to: usize) -> BufRef {
        let (first, end) = (from.div_ceil(self.ratio), to / self.ratio);
        BufRef {
            id,
            off: self.start + first as u64 * self.bytes,
            len: end.saturating_sub(first) as u64 * self.bytes,
        }
    }
}

/// BAT-07. State ids of an attached part (an MTP head, a drafter) are its own load context's,
/// so they collide with the model's: on the device and in the slots' views the part `k` (1 +
/// its index among the attachments) holds them at `id + k × PART_STATE`. The model's own ids stay
/// below it.
pub const PART_STATE: u32 = 1 << 20;

/// What the fixed tail of a state part holds, as the kernel that declares the part says
/// ([`super::cx::PlanLoad::tail`]): what a snapshot of the sequence has to copy of it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Tail {
    /// A state every position changes (a conv history, a delta-net state): copied whole, and
    /// valid only at the position it was left at.
    #[default]
    State,
    /// Nothing a call reads that it, or the rollback into the call before it, did not write: the
    /// slack after the rows. Never copied.
    Unused,
    /// The states after the rows of a verify, which only the rollback into it reads: copied whole
    /// while one is pending.
    Verify,
    /// One row of `row` bytes per `ratio` positions: row `j` is written when position
    /// `(j + 1) * ratio - 1` is, and never read before. Copied up to the snapshot's end.
    Pooled { ratio: usize, row: u64 },
}

impl Tail {
    /// [`Tail::held`] of a snapshot, `undo`: with a rollback pending.
    fn copied(self, fixed: u64, hi: usize, undo: bool) -> u64 {
        if undo && self == Tail::Verify {
            return fixed;
        }
        self.held(fixed, hi)
    }
    /// Bytes of a tail of `fixed` bytes that positions `[0, hi)` have written.
    fn held(self, fixed: u64, hi: usize) -> u64 {
        match self {
            Tail::State => fixed,
            Tail::Unused | Tail::Verify => 0,
            Tail::Pooled { ratio, row } => (hi.div_ceil(ratio.max(1)) as u64)
                .saturating_mul(row)
                .min(fixed),
        }
    }
}

/// The tail of part `(state, part)` in `tails` ([`Tail::State`] when it is not named).
fn tail_of(tails: &[(u32, u8, Tail)], state: u32, part: u8) -> Tail {
    tails
        .iter()
        .find(|t| (t.0, t.1) == (state, part))
        .map_or(Tail::State, |t| t.2)
}

/// `b` of part `part` in the model's state namespace ([`PART_STATE`]): a `State` reference of
/// an attached part is offset, everything else is unchanged.
pub fn part_ref(part: usize, b: BufRef) -> BufRef {
    match b.id {
        BufId::State(s, p) if part > 0 && s < PART_STATE => BufRef {
            id: BufId::State(s + PART_STATE * part as u32, p),
            ..b
        },
        _ => b,
    }
}

/// The tails of part `part`, offset as [`part_decls`] offsets its declarations.
pub fn part_tails(part: usize, tails: &[(u32, u8, Tail)]) -> Vec<(u32, u8, Tail)> {
    tails
        .iter()
        .map(|&(state, index, tail)| {
            let offset = if part > 0 && state < PART_STATE {
                PART_STATE * part as u32
            } else {
                0
            };
            (state + offset, index, tail)
        })
        .collect()
}

/// The state declarations of part `part`, offset as [`part_ref`] offsets its references.
pub fn part_decls(part: usize, state: &[(u32, u8, u64, u64)]) -> Vec<(u32, u8, u64, u64)> {
    state
        .iter()
        .map(|&(s, p, t, f)| {
            let s = if part > 0 && s < PART_STATE {
                s + PART_STATE * part as u32
            } else {
                s
            };
            (s, p, t, f)
        })
        .collect()
}

/// The state parts of a snapshot: a [`Snap`] whose further sections and `meta` words are left out.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StatesOf<'a> {
    pub lo: usize,
    pub hi: usize,
    pub meta: &'a [u64],
    pub sections: &'a [Vec<u8>],
    /// A rollback is pending: the parts of [`Tail::Verify`] are there.
    pub undo: bool,
}

impl<'a> From<&'a Snap> for StatesOf<'a> {
    fn from(s: &'a Snap) -> Self {
        StatesOf {
            lo: s.lo,
            hi: s.hi,
            meta: &s.meta,
            sections: &s.sections,
            undo: false,
        }
    }
}

/// Positions held and the state parts (`BufId::State`) behind them.
#[derive(Debug, Clone)]
pub struct Seq {
    pos: usize,
    max_ctx: usize,
    align: usize,
    window: usize,
    parts: Vec<(u32, u8, u64, u64)>,
    /// What each part's fixed tail holds, in the order of `parts`.
    tails: Vec<Tail>,
    view: View,
}

impl Seq {
    /// Restore points are multiples of `align`; a snapshot keeps `window` raw positions
    /// before one.
    pub fn new(d: &Decls, max_ctx: usize, align: usize, window: usize) -> Seq {
        Seq {
            pos: 0,
            max_ctx,
            align: align.max(1),
            window,
            parts: d.state.clone(),
            tails: vec![Tail::State; d.state.len()],
            view: View {
                slot: 0,
                base: 0,
                len: max_ctx,
                cap: max_ctx,
                align: 1,
            },
        }
    }
    /// The sequence with the tails of `tails` (`(state, part, tail)`; a part that is not named
    /// keeps [`Tail::State`]).
    pub fn with_tails(mut self, tails: &[(u32, u8, Tail)]) -> Seq {
        self.tails = self
            .parts
            .iter()
            .map(|&(state, part, _, _)| tail_of(tails, state, part))
            .collect();
        self
    }
    /// Whether the sequence holds a recurrent state: a part with no rows whose tail every
    /// position changes. A truncate cannot rewind it to any position.
    pub fn recurrent(&self) -> bool {
        self.parts
            .iter()
            .zip(&self.tails)
            .any(|(&(_, _, t, f), &tail)| t == 0 && f > 0 && tail == Tail::State)
    }
    /// Whether every pooled row of positions `[0, pos)` is complete.
    pub fn whole_blocks(&self, pos: usize) -> bool {
        self.tails.iter().all(|tail| match tail {
            Tail::Pooled { ratio, .. } => pos.is_multiple_of((*ratio).max(1)),
            Tail::State | Tail::Unused | Tail::Verify => true,
        })
    }
    /// BAT-04. Slot `slot` of `pool`: the slot's region (none yet: an empty one at 0, grown with
    /// [`RegionPool::grow`] before the first rows are written, then [`Seq::set_region`]).
    pub fn in_pool(
        d: &Decls,
        max_ctx: usize,
        align: usize,
        window: usize,
        pool: &RegionPool,
        slot: usize,
    ) -> Result<Seq> {
        if slot >= pool.slots() {
            return Err(Error::InvalidInput(format!(
                "slot {slot} of a pool of {} slots",
                pool.slots()
            )));
        }
        let mut s = Seq::new(d, max_ctx, align, window);
        s.view = View {
            slot,
            base: 0,
            len: 0,
            cap: pool.cap(),
            align: pool.align(),
        };
        if let Some(r) = pool.region(slot) {
            s.set_region(r);
        }
        Ok(s)
    }
    /// BAT-04. The slot's region moved or grew ([`RegionPool::grow`]; its moves applied).
    pub fn set_region(&mut self, r: Region) {
        self.view.base = r.base;
        self.view.len = r.len;
    }
    /// BAT-04. The state parts `(state, part, bytes per position, fixed bytes)`.
    pub fn parts(&self) -> &[(u32, u8, u64, u64)] {
        &self.parts
    }
    /// BAT-04. Longest sequence it holds.
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    /// BAT-04. Where the sequence's state lives.
    pub fn view(&self) -> View {
        self.view
    }
    /// The rows of part `i` that the slots share as one pooled tail, and the bytes after them.
    /// `None`: the tail is each slot's own (another kind, or blocks that a region could cut).
    fn shared_tail(&self, i: usize) -> Option<(Rows, u64)> {
        let (_, _, t, f) = self.parts[i];
        match self.tails[i] {
            Tail::Pooled { ratio, row } if ratio > 0 && self.view.align.is_multiple_of(ratio) => {
                let rows = Rows {
                    start: self.view.cap as u64 * t,
                    ratio,
                    bytes: row,
                };
                Some((rows, f.saturating_sub((self.max_ctx / ratio) as u64 * row)))
            }
            _ => None,
        }
    }
    /// Everything of part `i` that lies in the pool by position.
    fn pool_rows(&self, i: usize) -> impl Iterator<Item = Rows> + use<> {
        let raw = Rows {
            start: 0,
            ratio: 1,
            bytes: self.parts[i].2,
        };
        let pooled = self.shared_tail(i).map(|(rows, _)| rows);
        [Some(raw).filter(|rows| rows.bytes > 0), pooled]
            .into_iter()
            .flatten()
    }
    /// BAT-04. Bytes of every state part `(state, part, bytes)` of a pool of `slots` slots.
    pub fn buffers(&self, slots: usize) -> Vec<(u32, u8, u64)> {
        (0..self.parts.len())
            .map(|i| {
                let (s, p, t, f) = self.parts[i];
                let tail = match self.shared_tail(i) {
                    Some((rows, after)) => (self.view.cap / rows.ratio) as u64 * rows.bytes + after,
                    None => slots as u64 * f,
                };
                (s, p, self.view.cap as u64 * t + tail)
            })
            .collect()
    }
    /// Apply `moves` ([`RegionPool::grow`]) of this sequence's pool, whichever slots they are of,
    /// through `io` (pool references): each move copies what its positions hold in every part
    /// with memmove semantics, in order. The slots' own tails never move.
    pub fn apply_moves(&self, io: &mut dyn HostIo, moves: &[Move]) {
        for m in moves {
            for (i, &(s, p, _, _)) in self.parts.iter().enumerate() {
                for rows in self.pool_rows(i) {
                    let id = BufId::State(s, p);
                    let len = m.len.next_multiple_of(rows.ratio);
                    let whole = rows.span(id, m.from.min(m.to), m.from.max(m.to) + len);
                    let (from, to) = (
                        rows.span(id, m.from, m.from + len),
                        rows.span(id, m.to, m.to),
                    );
                    let start = (from.off - whole.off) as usize;
                    io.bytes(whole).copy_within(
                        start..start + from.len as usize,
                        (to.off - whole.off) as usize,
                    );
                }
            }
        }
    }
    /// Zero what positions `[from, to)` of the pool hold in every part.
    pub(crate) fn zero_pool(&self, io: &mut dyn HostIo, from: usize, to: usize) {
        for (i, &(s, p, _, _)) in self.parts.iter().enumerate() {
            for rows in self.pool_rows(i) {
                let b = rows.span(BufId::State(s, p), from, to);
                if b.len > 0 {
                    io.bytes(b).fill(0);
                }
            }
        }
    }
    /// BAT-04. The pool's reference of `b`, a reference of this sequence's own state (rows
    /// `[0, max_ctx)`, then the fixed tail at `max_ctx × t`); other buffers are not changed.
    /// `Err` for rows outside the slot's region or a part the plan does not declare. The whole of
    /// a pooled tail is the region's rows of it.
    ///
    /// A reference to every position of a part (with fixed bytes after them or not: the attention
    /// KV and its slack rows, read up to the call's key count) is the slot's region, which holds
    /// every position the call touches, and as many bytes after it (read past the key count only,
    /// never written).
    pub fn map(&self, b: BufRef) -> Result<BufRef> {
        let BufId::State(s, p) = b.id else {
            return Ok(b);
        };
        let v = self.view;
        if v.slot == 0 && v.base == 0 && v.cap == self.max_ctx && v.len == self.max_ctx {
            return Ok(b);
        }
        let i = self
            .parts
            .iter()
            .position(|q| q.0 == s && q.1 == p)
            .ok_or_else(|| Error::Internal(format!("{b:?}: not a state part of the plan")))?;
        let (_, _, t, f) = self.parts[i];
        let rows = self.max_ctx as u64 * t;
        if b.off == 0 && t > 0 && b.len >= rows && b.len <= rows + f {
            return Ok(BufRef {
                off: v.base as u64 * t,
                len: v.len as u64 * t + (b.len - rows),
                ..b
            });
        }
        let off = if b.off < rows {
            if b.off + b.len > v.len as u64 * t {
                return Err(Error::InvalidInput(format!(
                    "{b:?}: past the {} positions of slot {}'s region",
                    v.len, v.slot
                )));
            }
            v.base as u64 * t + b.off
        } else {
            if b.off + b.len > rows + f {
                return Err(Error::InvalidInput(format!("{b:?}: past the fixed tail")));
            }
            if let Some((shared, _)) = self.shared_tail(i) {
                let own = shared.span(b.id, v.base, v.base + v.len);
                let at = b.off - rows;
                let len = if (at, b.len) == (0, f) {
                    own.len
                } else {
                    b.len
                };
                if at + len > own.len {
                    return Err(Error::InvalidInput(format!(
                        "{b:?}: past the pooled rows of slot {}'s region",
                        v.slot
                    )));
                }
                return Ok(BufRef {
                    off: own.off + at,
                    len,
                    ..b
                });
            }
            v.cap as u64 * t + v.slot as u64 * f + (b.off - rows)
        };
        Ok(BufRef { off, ..b })
    }
    pub fn pos(&self) -> usize {
        self.pos
    }
    /// Restore points are multiples of this.
    pub fn align(&self) -> usize {
        self.align
    }
    /// Raw positions a snapshot keeps before a restore point.
    pub fn window(&self) -> usize {
        self.window
    }
    /// `n` more positions were written.
    pub fn advance(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.max_ctx);
    }
    pub fn truncate(&mut self, pos: usize) {
        self.pos = self.pos.min(pos);
    }
    /// Raw rows `[lo, hi)` of part `i` and what `[0, hi)` wrote of its fixed tail.
    fn range(&self, i: usize, lo: usize, hi: usize) -> (BufRef, BufRef) {
        let (s, p, t, f) = self.parts[i];
        let id = BufId::State(s, p);
        let rows = BufRef {
            id,
            off: lo as u64 * t,
            len: (hi - lo) as u64 * t,
        };
        (
            rows,
            BufRef {
                id,
                off: self.max_ctx as u64 * t,
                len: self.tails[i].held(f, hi),
            },
        )
    }
    /// [`Seq::range`] as pool references, the tail as a snapshot copies it ([`Tail::copied`]).
    fn range_in_pool(
        &self,
        i: usize,
        lo: usize,
        hi: usize,
        undo: bool,
    ) -> Result<(BufRef, BufRef)> {
        let (rows, mut fixed) = self.range(i, lo, hi);
        fixed.len = self.tails[i].copied(self.parts[i].3, hi, undo);
        Ok((self.map(rows)?, self.map(fixed)?))
    }
    /// The parts whose tail is a state ([`Tail::State`]) of at least one byte.
    fn states(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.parts.len()).filter(|&i| self.parts[i].3 > 0 && self.tails[i] == Tail::State)
    }
    /// Bytes of the states [`Seq::save_states`] copies.
    pub fn state_bytes(&self) -> u64 {
        self.states().map(|i| self.parts[i].3).sum()
    }
    /// How the sections of [`Seq::export`] grow, one per part.
    pub fn layout(&self) -> Vec<SectionLayout> {
        self.parts
            .iter()
            .zip(&self.tails)
            .map(|(&(_, _, per_position, _), tail)| {
                let (ratio, pooled) = match *tail {
                    Tail::Pooled { ratio, row } => (ratio.max(1), row as usize),
                    Tail::State | Tail::Unused | Tail::Verify => (1, 0),
                };
                SectionLayout {
                    row: per_position as usize,
                    ratio,
                    pooled,
                }
            })
            .collect()
    }
    /// Bytes of a snapshot of positions `[0, hi)` with raw rows from `lo`.
    pub fn snapshot_bytes(&self, lo: usize, hi: usize) -> u64 {
        self.parts
            .iter()
            .zip(&self.tails)
            .map(|(&(_, _, t, f), tail)| (hi.saturating_sub(lo)) as u64 * t + tail.held(f, hi))
            .sum()
    }
    /// Bytes a snapshot with a rollback pending has beyond [`Seq::snapshot_bytes`].
    pub fn verify_bytes(&self) -> u64 {
        self.parts
            .iter()
            .zip(&self.tails)
            .filter(|(_, tail)| **tail == Tail::Verify)
            .map(|(part, _)| part.3)
            .sum()
    }
    /// Copy the states (as the last call left them) to `to`, one buffer each; buffers of an
    /// earlier copy are reused.
    pub fn save_states(&self, io: &mut dyn HostIo, to: &mut Vec<Vec<u8>>) -> Result<()> {
        to.resize_with(self.states().count(), Vec::new);
        for (i, copy) in self.states().zip(to) {
            let (_, state) = self.range_in_pool(i, 0, 0, false)?;
            copy.clear();
            copy.extend_from_slice(io.bytes(state));
        }
        Ok(())
    }
    /// Write back what [`Seq::save_states`] copied.
    pub fn load_states(&self, io: &mut dyn HostIo, from: &[Vec<u8>]) -> Result<()> {
        let refs = self
            .states()
            .map(|i| self.range_in_pool(i, 0, 0, false).map(|r| r.1))
            .collect::<Result<Vec<_>>>()?;
        if refs.len() != from.len() || refs.iter().zip(from).any(|(r, b)| r.len != b.len() as u64) {
            return Err(Error::Internal("saved states of another sequence".into()));
        }
        for (state, copy) in refs.into_iter().zip(from) {
            io.bytes(state).copy_from_slice(copy);
        }
        Ok(())
    }
    /// Zero what positions `[from, to)` wrote and a later call could read before it writes it:
    /// pooled rows, the rows of an attached part (a draft head reads positions it never ran), and
    /// with `states` every state.
    pub fn wipe(&self, io: &mut dyn HostIo, from: usize, to: usize, states: bool) -> Result<()> {
        for (i, &(state, _, t, f)) in self.parts.iter().enumerate() {
            let to = match self.shared_tail(i) {
                Some(_) => to.min(self.view.len),
                None => to,
            };
            let (rows, tail) = self.range(i, from.min(to), to);
            match self.tails[i] {
                Tail::State if states && f > 0 => io.bytes(self.map(tail)?).fill(0),
                Tail::Pooled { .. } => {
                    let kept = self.tails[i].held(f, from).min(tail.len);
                    let past = BufRef {
                        off: tail.off + kept,
                        len: tail.len - kept,
                        ..tail
                    };
                    if past.len > 0 {
                        io.bytes(self.map(past)?).fill(0);
                    }
                }
                Tail::State | Tail::Unused | Tail::Verify => {}
            }
            let last = to.min(self.view.len);
            if state >= PART_STATE && t > 0 && from < last {
                let rows = BufRef {
                    len: (last - from) as u64 * t,
                    ..rows
                };
                io.bytes(self.map(rows)?).fill(0);
            }
        }
        Ok(())
    }
    /// The state of positions `[0, hi)`, raw rows for `[lo, hi)`, read through `io` (pool
    /// references: [`Seq::map`]).
    pub fn export(&self, io: &mut dyn HostIo, lo: usize, hi: usize) -> Result<Snap> {
        self.export_with(io, lo, hi, None, false)
    }
    /// [`Seq::export`] with the states of [`Seq::save_states`] (taken at `hi`) in place of the
    /// live ones, which are those of the sequence's end. `undo`: these wait for a rollback, and
    /// what it reads goes along.
    pub fn export_with(
        &self,
        io: &mut dyn HostIo,
        lo: usize,
        hi: usize,
        saved: Option<&[Vec<u8>]>,
        undo: bool,
    ) -> Result<Snap> {
        if lo > hi || hi > self.pos || hi - lo > self.window {
            return Err(Error::InvalidInput(format!(
                "export [{lo}, {hi}) at {} (window {})",
                self.pos, self.window
            )));
        }
        let mut saved = saved.map(|s| s.iter());
        let sections = (0..self.parts.len())
            .map(|i| {
                let (rows, fixed) = self.range_in_pool(i, lo, hi, undo)?;
                let mut v = Vec::with_capacity((rows.len + fixed.len) as usize);
                v.extend_from_slice(io.bytes(rows));
                match saved.as_mut() {
                    Some(copies) if fixed.len > 0 && self.tails[i] == Tail::State => {
                        let copy = copies
                            .next()
                            .ok_or_else(|| Error::Internal("export: a state is missing".into()))?;
                        v.extend_from_slice(copy);
                    }
                    _ => v.extend_from_slice(io.bytes(fixed)),
                }
                Ok(v)
            })
            .collect::<Result<_>>()?;
        Ok(Snap {
            lo,
            hi,
            meta: vec![self.align as u64],
            sections,
        })
    }
    /// Whether the sequence can resume from `s` at `p`: its own layout, its end, and every raw
    /// row a later call reads ([`Seq::window`]).
    pub fn check(&self, s: &Snap, p: usize) -> Result<()> {
        self.check_parts(StatesOf::from(s), p)
    }
    /// [`Seq::check`] of a snapshot's state parts.
    pub(crate) fn check_parts(&self, s: StatesOf<'_>, p: usize) -> Result<()> {
        let fits = s.sections.len() == self.parts.len()
            && s.lo <= s.hi
            && s.hi == p
            && p <= self.max_ctx
            && (s.lo == 0 || p - s.lo >= self.window)
            && p.is_multiple_of(self.align)
            && s.meta == [self.align as u64]
            && self.parts.iter().zip(&self.tails).zip(s.sections).all(
                |((&(_, _, t, f), tail), v)| {
                    v.len() as u64 == (s.hi - s.lo) as u64 * t + tail.copied(f, p, s.undo)
                },
            );
        if fits {
            return Ok(());
        }
        Err(Error::InvalidInput(format!(
            "import at {p}: not a restore point or a foreign snapshot"
        )))
    }
    /// Resume from `s` at `p`; fails before it writes.
    pub fn import(&mut self, io: &mut dyn HostIo, s: &Snap, p: usize) -> Result<()> {
        self.import_parts(io, StatesOf::from(s), p)
    }
    /// [`Seq::import`] of a snapshot's state parts, straight from the snapshot's bytes.
    pub(crate) fn import_parts(
        &mut self,
        io: &mut dyn HostIo,
        s: StatesOf<'_>,
        p: usize,
    ) -> Result<()> {
        self.check_parts(s, p)?;
        if p > self.view.len {
            return Err(Error::InvalidInput(format!(
                "import at {p}: slot {}'s region holds {} positions",
                self.view.slot, self.view.len
            )));
        }
        let refs = (0..s.sections.len())
            .map(|i| self.range_in_pool(i, s.lo, s.hi, s.undo))
            .collect::<Result<Vec<_>>>()?;
        for (v, &(rows, fixed)) in s.sections.iter().zip(&refs) {
            let n = rows.len as usize;
            io.bytes(rows).copy_from_slice(&v[..n]);
            io.bytes(fixed).copy_from_slice(&v[n..]);
        }
        self.pos = p;
        Ok(())
    }
}
