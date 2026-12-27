// SPDX-License-Identifier: Apache-2.0

//! Prompt cache slots for a [`DeviceDecode`] model (one live sequence): the live sequence plus up
//! to `slots` host snapshots of earlier ones (LRU, bounded by a byte budget), and the disk tier's
//! snapshots ([`crate::persist`]). Contract of M3 W5-01 (`ds:pcache.rs`); stubs until it lands.

use crate::memory::{Hold, MemoryReservation};
use konyok_core::{Bytes, ErrorKind, Result};
use konyok_graph::{DeviceDecode, Snap};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A restore must beat the live sequence by this many positions.
pub const MIN_GAIN: usize = 64;
/// Raw keys are kept from this many positions before the end of the snapshot's prompt, and a
/// snapshot whose prompt a newer one shares up to this many positions is superseded by it.
pub const SUPERSEDE_SLACK: usize = 512;

/// What an entry holds: a host [`Snap`], or a reference the disk tier resolves
/// ([`crate::persist::Stored`]).
pub trait Held: Sized {
    fn new(s: Snap) -> Self;
    /// Host bytes held (0 for a file).
    fn bytes(&self) -> usize;
    /// Resume `dev` from it at `p`.
    fn load(&self, dev: &mut dyn DeviceDecode, p: usize) -> Result<()>;
}

impl Held for Snap {
    fn new(s: Snap) -> Self {
        s
    }
    fn bytes(&self) -> usize {
        Snap::bytes(self)
    }
    fn load(&self, dev: &mut dyn DeviceDecode, p: usize) -> Result<()> {
        dev.import(self, p)
    }
}

/// `[model.options.extra]` knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheOpts {
    /// Snapshots kept besides the live sequence (`prompt_cache_slots`; 0 = off).
    pub slots: usize,
    /// Host bytes all snapshots may hold (`prompt_cache_mib`).
    pub budget: usize,
    /// Shorter live sequences are not saved (`prompt_cache_min_tokens`).
    pub min_tokens: usize,
    /// Raw keys kept at least for the last `tail` positions (`prompt_cache_tail`).
    pub tail: usize,
    /// ... and for at most this many (`prompt_cache_tail_max`).
    pub tail_max: usize,
    /// The live sequence belongs to any prompt that starts like it: the only one there is. `false`:
    /// only to a prompt that holds its whole last prompt (its next turn, or the same prompt again).
    /// Any other prompt goes on from a copy of the positions both have in common
    /// ([`PromptCache::lend`]), so that no conversation loses its sequence to one that starts alike.
    pub share_prefix: bool,
}

impl Default for CacheOpts {
    fn default() -> Self {
        CacheOpts {
            slots: 3,
            budget: 4 << 30,
            min_tokens: 1024,
            tail: 1024,
            tail_max: 32768,
            share_prefix: true,
        }
    }
}

impl CacheOpts {
    /// From `[model.options.extra]`.
    pub fn from_extra(extra: &serde_json::Value) -> CacheOpts {
        let d = CacheOpts::default();
        let u = |k: &str, v: usize| {
            extra
                .get(k)
                .and_then(serde_json::Value::as_u64)
                .map_or(v, |x| x as usize)
        };
        CacheOpts {
            slots: u("prompt_cache_slots", d.slots),
            budget: u("prompt_cache_mib", d.budget >> 20) << 20,
            min_tokens: u("prompt_cache_min_tokens", d.min_tokens),
            tail: u("prompt_cache_tail", d.tail),
            tail_max: u("prompt_cache_tail_max", d.tail_max),
            share_prefix: d.share_prefix,
        }
    }
}

struct Entry<K, S> {
    /// What the sequence held when it was saved, at least the `hi` positions of the snapshot.
    keys: Vec<K>,
    /// The last prompt of the sequence, whole: longer than `keys` when its request ended early.
    prompt: Vec<K>,
    lo: usize,
    /// Positions of the snapshot.
    hi: usize,
    snap: S,
    /// Host bytes (a slot) or file bytes (a disk snapshot).
    bytes: usize,
    /// When it was last used; 0 for the copy of a conversation that runs on the device again and
    /// that no other one may use: the first to go.
    used: u64,
    /// The memory a slot's bytes are charged to, given back with the entry.
    _hold: Option<Hold>,
}

/// Why a snapshot was not taken or not restored ([`SnapStats::refused`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Refusal {
    /// The device refused to copy the positions out.
    Export,
    /// It does not fit in [`CacheOpts::budget`].
    Budget,
    /// The memory it needs was not granted.
    Memory,
    /// The device refused to resume from it.
    Restore,
}

impl Refusal {
    /// The label of the reason in the metrics.
    pub fn name(self) -> &'static str {
        match self {
            Refusal::Export => "export",
            Refusal::Budget => "budget",
            Refusal::Memory => "memory",
            Refusal::Restore => "restore",
        }
    }
}

/// Counters of a [`PromptCache`] since it was made.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapStats {
    /// Prompts that asked the cache.
    pub lookups: u64,
    /// ... and started past position 0.
    pub hits: u64,
    /// Prompt positions not run again.
    pub tokens_saved: u64,
    pub saved: u64,
    pub evicted: u64,
    pub refused: BTreeMap<Refusal, u64>,
}

/// A copy of the sequence of a paused request, which only that request goes on from.
#[allow(missing_debug_implementations)]
pub struct Aside {
    snap: Snap,
    bytes: usize,
    _hold: Option<Hold>,
}

impl Aside {
    /// Host bytes held.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Resume `dev` from it.
    pub fn load(&self, dev: &mut dyn DeviceDecode) -> Result<()> {
        dev.import(&self.snap, self.snap.hi)
    }
}

/// What [`PromptCache::prepare`] did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Outcome {
    /// Positions the sequence starts with.
    pub keep: usize,
    /// The live sequence alone would have kept this many.
    pub keep_live: usize,
    /// Restored from a snapshot: (positions, seconds).
    pub restored: Option<(usize, f64)>,
    /// The live sequence was saved: (positions, bytes, seconds).
    pub saved: Option<(usize, usize, f64)>,
    /// A restore failed (the snapshot was dropped; the live prefix was kept instead).
    pub load_error: Option<String>,
    /// Restored from a disk snapshot (not a slot).
    pub from_disk: bool,
    /// Snapshots and their bytes after this call.
    pub slots: usize,
    pub bytes: usize,
}

/// The snapshots and the live sequence's bookkeeping.
#[allow(missing_debug_implementations)]
pub struct PromptCache<K, S = Snap> {
    pub opts: CacheOpts,
    entries: Vec<Entry<K, S>>,
    /// Disk snapshots ([`crate::disk`]): restored like the slots, bounded by `disk_budget`
    /// (file bytes, LRU), never counted in `slots` / `budget`.
    disk: Vec<Entry<K, S>>,
    /// File bytes the disk snapshots may take.
    pub disk_budget: usize,
    /// Disk snapshots removed (superseded, over budget, failed to load): the caller deletes
    /// their files ([`PromptCache::take_dropped`]).
    dropped: Vec<S>,
    tick: u64,
    /// The prompt of the request the live sequence last ran.
    live_prompt: Vec<K>,
    stats: SnapStats,
    /// Who grants the snapshots' memory, and the owner it is granted to (`None`: nobody asks).
    memory: Option<(Arc<dyn MemoryReservation>, String)>,
}

fn lcp<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl<K: PartialEq + Clone, S: Held> PromptCache<K, S> {
    pub fn new(opts: CacheOpts) -> Self {
        PromptCache {
            opts,
            entries: Vec::new(),
            disk: Vec::new(),
            disk_budget: 0,
            dropped: Vec::new(),
            tick: 0,
            live_prompt: Vec::new(),
            stats: SnapStats::default(),
            memory: None,
        }
    }

    /// Charge every snapshot to `owner` in `memory`; one that is not granted, also after the
    /// least recently used ones are gone, is not taken.
    pub fn with_memory(mut self, memory: Arc<dyn MemoryReservation>, owner: String) -> Self {
        self.memory = Some((memory, owner));
        self
    }

    /// The counters since the cache was made.
    pub fn stats(&self) -> &SnapStats {
        &self.stats
    }

    /// Exchange the snapshots, their counters and their memory with `other`; what each knows
    /// about its own live sequence stays. Several live sequences share one store this way, each
    /// taking it for its [`PromptCache::prepare`].
    pub fn swap_store(&mut self, other: &mut Self) {
        std::mem::swap(self, other);
        std::mem::swap(&mut self.live_prompt, &mut other.live_prompt);
        std::mem::swap(&mut self.opts, &mut other.opts);
    }

    /// Drop the host snapshots; how many there were.
    pub fn drop_snapshots(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        count
    }

    /// Whether a sequence whose last prompt was `prompt` belongs to prompt `pk`, under the rule of
    /// [`CacheOpts::share_prefix`]. A sequence whose request ended early holds less than its
    /// prompt; the rule still asks for all of it.
    fn continues(&self, prompt: &[K], pk: &[K]) -> bool {
        self.opts.share_prefix || pk.starts_with(prompt)
    }

    /// Positions of `held` (whose last prompt was `prompt`) that prompt `pk` goes on from as the
    /// next turn of the same conversation.
    fn owned(&self, held: &[K], prompt: &[K], pk: &[K]) -> usize {
        if self.continues(prompt, pk) {
            lcp(held, pk)
        } else {
            0
        }
    }

    /// Positions of the live sequence (`keys`) that prompt `pk` goes on from as its next turn.
    pub fn live_shared(&self, keys: &[K], pk: &[K]) -> usize {
        self.owned(keys, &self.live_prompt, pk)
    }

    /// The position `dev`, whose live sequence holds `keys`, can go on from for prompt `pk`: never
    /// past the first key that differs, nor at the prompt's last one, which has to run.
    pub fn live_start(dev: &dyn DeviceDecode, keys: &[K], pk: &[K]) -> usize {
        dev.resume_point(lcp(keys, pk).min(pk.len().saturating_sub(1)))
    }

    /// The position a snapshot takes prompt `pk` to (0: none does).
    pub fn stored_start(&self, dev: &dyn DeviceDecode, pk: &[K]) -> usize {
        let grid = (dev.align().max(1), dev.window());
        let whole = dev.snapshot_point().is_some();
        self.best_for(pk, pk.len().saturating_sub(1), whole, grid)
            .map_or(0, |(_, _, at)| at)
    }

    /// Copy positions `[0, at)` of the live sequence `keys` into the snapshots, for a prompt that
    /// starts alike and runs on another device slot. The sequence stays as it is, so its copy is
    /// the first snapshot to go. `false`: it was refused.
    pub fn lend(&mut self, dev: &mut dyn DeviceDecode, keys: &[K], at: usize) -> bool {
        let copy = self.save(dev, keys, (0, at), None);
        let lent = copy.is_some();
        self.entries.extend(copy.map(|(entry, _)| entry));
        lent
    }

    fn refuse(&mut self, why: Refusal) {
        *self.stats.refused.entry(why).or_default() += 1;
    }

    /// Drop the least recently used snapshot; `false` when there is none.
    fn evict(&mut self) -> bool {
        let oldest = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.used)
            .map(|(i, _)| i);
        if let Some(i) = oldest {
            self.entries.swap_remove(i);
            self.stats.evicted += 1;
        }
        oldest.is_some()
    }

    /// The snapshots a sequence `keys` replaces: older states of the same conversation.
    fn supersede(&mut self, keys: &[K]) {
        let share = self.opts.share_prefix;
        self.entries.retain(|o| {
            if share {
                lcp(&o.keys, keys) < o.prompt.len().saturating_sub(SUPERSEDE_SLACK).max(1)
            } else {
                !keys.starts_with(&o.prompt)
            }
        });
    }

    /// Memory for a snapshot of `bytes` (`None`: nobody asks for it).
    fn charge(&mut self, bytes: usize) -> Result<Option<Hold>> {
        let Some((memory, owner)) = self.memory.clone() else {
            return Ok(None);
        };
        loop {
            match memory.reserve(&owner, Bytes(bytes as u64)) {
                Ok(hold) => return Ok(Some(hold)),
                Err(e) if e.kind() == ErrorKind::OutOfMemory && self.evict() => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// Copy positions `[0, hi)` of the live sequence `keys` out of `dev` (raw keys from `lo`),
    /// beside the `aside` bytes of a snapshot about to be restored. A device that knows the size
    /// first ([`DeviceDecode::snapshot_bytes`]) copies only what fits. `None`: refused.
    fn save(
        &mut self,
        dev: &mut dyn DeviceDecode,
        keys: &[K],
        (lo, hi): (usize, usize),
        aside: Option<usize>,
    ) -> Option<(Entry<K, S>, f64)> {
        let start = std::time::Instant::now();
        let skip = |this: &mut Self, why: Refusal, detail: String| {
            this.refuse(why);
            eprintln!("konyok-cache: prompt cache: snapshot of [{lo}, {hi}) skipped: {detail}");
        };
        let mut hold = None;
        let expected = dev.snapshot_bytes(lo, hi);
        if let Some(bytes) = expected {
            let (kept, held) = aside.map_or((0, 0), |held| (1, held));
            if bytes.saturating_add(held) > self.opts.budget || kept >= self.opts.slots {
                skip(
                    self,
                    Refusal::Budget,
                    format!("{bytes} bytes are over the budget"),
                );
                return None;
            }
            self.supersede(keys);
            while self.entries.len() + kept >= self.opts.slots
                || self.bytes() + held + bytes > self.opts.budget
            {
                if !self.evict() {
                    break;
                }
            }
            match self.charge(bytes) {
                Ok(granted) => hold = granted,
                Err(e) => {
                    skip(self, Refusal::Memory, e.to_string());
                    return None;
                }
            }
        }
        let snap = match dev.export(lo, hi) {
            Ok(snap) => S::new(snap),
            Err(e) => {
                skip(self, Refusal::Export, e.to_string());
                return None;
            }
        };
        let bytes = snap.bytes();
        if expected.is_none() {
            match self.charge(bytes) {
                Ok(granted) => hold = granted,
                Err(e) => {
                    skip(self, Refusal::Memory, e.to_string());
                    return None;
                }
            }
        }
        self.stats.saved += 1;
        let entry = Entry {
            keys: keys.to_vec(),
            prompt: self.live_prompt.clone(),
            lo,
            hi,
            snap,
            bytes,
            used: 0,
            _hold: hold,
        };
        Some((entry, start.elapsed().as_secs_f64()))
    }

    /// Copy the whole sequence of `dev` for its own paused request, beside the `held` bytes of
    /// earlier such copies: in the budget and the grant they come before the snapshots. `None`:
    /// the sequence is empty, or the copy is refused.
    pub fn set_aside(&mut self, dev: &mut dyn DeviceDecode, held: usize) -> Option<Aside> {
        let hi = dev.pos();
        if hi == 0 {
            return None;
        }
        let known = dev.snapshot_bytes(0, hi);
        let early = known.is_none().then(|| dev.export(0, hi));
        let bytes = match &early {
            Some(Ok(snap)) => snap.bytes(),
            _ => known.unwrap_or(0),
        };
        let total = bytes.saturating_add(held);
        while self.bytes().saturating_add(total) > self.opts.budget && self.evict() {}
        if total > self.opts.budget {
            self.refuse(Refusal::Budget);
            return None;
        }
        let Ok(hold) = self.charge(bytes) else {
            self.refuse(Refusal::Memory);
            return None;
        };
        match early.unwrap_or_else(|| dev.export(0, hi)) {
            Ok(snap) => Some(Aside {
                snap,
                bytes,
                _hold: hold,
            }),
            Err(e) => {
                self.refuse(Refusal::Export);
                eprintln!("konyok-cache: a paused request is not copied: {e}");
                None
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// Where raw keys start in a snapshot of `hi` positions answering a prompt of `prompt` tokens.
    fn lo_for(&self, hi: usize, prompt: usize) -> usize {
        let lo = hi
            .saturating_sub(self.opts.tail)
            .min(prompt.saturating_sub(SUPERSEDE_SLACK));
        lo.max(hi.saturating_sub(self.opts.tail_max.max(self.opts.tail)))
    }

    /// The restore point of `e` for a prompt sharing `m` positions with it.
    fn restore_point(e: &Entry<K, S>, m: usize, align: usize, window: usize) -> Option<usize> {
        let p = m.min(e.keys.len()) / align * align;
        (p > 0 && (e.lo == 0 || p >= e.lo + window)).then_some(p)
    }

    /// The snapshot that takes prompt `pk` furthest, within its first `lim` positions: on disk or
    /// not (a slot wins a tie), its index, the position. `whole`: snapshots resume only at their
    /// end; else at every position of the grid `align` that has `window` raw keys before it.
    fn best_for(
        &self,
        pk: &[K],
        lim: usize,
        whole: bool,
        (align, window): (usize, usize),
    ) -> Option<(bool, usize, usize)> {
        let mut best: Option<(bool, usize, usize)> = None;
        for (disk, list) in [(false, &self.entries), (true, &self.disk)] {
            for (i, e) in list.iter().enumerate() {
                let shared = lcp(&e.keys, pk).min(lim);
                let resumes = if whole {
                    (e.hi > 0 && shared >= e.hi).then_some(e.hi)
                } else {
                    Self::restore_point(e, shared, align, window)
                };
                if let Some(p) = resumes
                    && best.is_none_or(|(_, _, b)| p > b)
                {
                    best = Some((disk, i, p));
                }
            }
        }
        best
    }

    /// What a snapshot of the live sequence `keys` would hold, when it is worth one and no slot
    /// has it: raw keys from, positions, and how many of them a prompt has to keep for the
    /// sequence not to be lost. `point`: [`DeviceDecode::snapshot_point`].
    fn live_state(
        &self,
        keys: &[K],
        point: Option<usize>,
        window: usize,
    ) -> Option<(usize, usize, usize)> {
        let cur = keys.len();
        let (lo, hi, needed) = match point {
            Some(at) => (0, at.min(cur), at.min(cur)),
            None => {
                let lo = self
                    .lo_for(cur, self.live_prompt.len())
                    .min(cur.saturating_sub(window));
                (lo, cur, lo)
            }
        };
        let kept = |e: &Entry<K, S>| {
            let far = if point.is_some() {
                e.hi == hi
            } else {
                e.hi >= hi
            };
            far && e.lo <= lo && self.owned(&e.keys, &e.prompt, keys) >= hi
        };
        let on = self.opts.slots > 0 && self.opts.budget > 0;
        (on && hi > 0 && hi >= self.opts.min_tokens && !self.entries.iter().any(kept))
            .then_some((lo, hi, needed))
    }

    /// Set the device up for a sequence over `pk` (`keys`: what the live sequence's positions
    /// hold, at most the device's positions); returns where the prefill starts: at the position
    /// the live sequence can go on from ([`DeviceDecode::resume_point`]) or at a snapshot's, when
    /// that is further. A live sequence that loses its positions, or that a prompt of another
    /// conversation takes over, is saved first.
    pub fn prepare(
        &mut self,
        dev: &mut dyn DeviceDecode,
        keys: &mut Vec<K>,
        pk: &[K],
        use_cache: bool,
    ) -> Result<Outcome> {
        let lim = pk.len().saturating_sub(1);
        let point = dev.snapshot_point();
        let keep_live = if use_cache {
            Self::live_start(dev, keys, pk)
        } else {
            0
        };
        let best = if use_cache {
            self.best_for(pk, lim, point.is_some(), (dev.align().max(1), dev.window()))
                .filter(|&(_, _, p)| p > keep_live + MIN_GAIN)
        } else {
            None
        };
        let live = self.live_state(keys, point, dev.window());
        let mut out = Outcome {
            keep_live,
            ..Outcome::default()
        };
        let mut chosen = best.map(|(d, i, p)| {
            let list = if d { &mut self.disk } else { &mut self.entries };
            (d, list.swap_remove(i), p)
        });
        let mut saved = None;
        if let Some((live_lo, live_hi, needed)) = live
            && (keep_live < needed || chosen.is_some() || !self.continues(&self.live_prompt, pk))
        {
            let aside = match &chosen {
                Some((false, e, _)) => Some(e.bytes),
                _ => None,
            };
            if let Some((entry, seconds)) = self.save(dev, keys, (live_lo, live_hi), aside) {
                out.saved = Some((live_hi, entry.bytes, seconds));
                saved = Some(entry);
            }
        }
        self.tick += 1;
        let mut restored = false;
        if let Some((d, mut e, p)) = chosen.take() {
            let t0 = std::time::Instant::now();
            match e.snap.load(dev, p) {
                Ok(()) => {
                    keys.clear();
                    keys.extend_from_slice(&e.keys[..p]);
                    let moved = e.used == 0 || pk.starts_with(&e.prompt);
                    e.used = if self.opts.share_prefix || !moved {
                        self.tick
                    } else {
                        0
                    };
                    out.keep = p;
                    out.restored = Some((p, t0.elapsed().as_secs_f64()));
                    out.from_disk = d;
                    restored = true;
                    let list = if d { &mut self.disk } else { &mut self.entries };
                    list.push(e);
                }
                Err(err) => {
                    out.load_error = Some(err.to_string());
                    self.refuse(Refusal::Restore);
                    if d {
                        self.dropped.push(e.snap);
                    }
                }
            }
        }
        if !restored {
            dev.truncate(keep_live);
            let kept = dev.pos().min(keep_live);
            keys.truncate(kept);
            out.keep = kept;
            out.keep_live = kept;
        }
        if let Some(mut e) = saved {
            self.supersede(&e.keys);
            e.used = self.tick - 1;
            if e.bytes <= self.opts.budget {
                self.entries.push(e);
            }
        }
        while self.entries.len() > self.opts.slots || self.bytes() > self.opts.budget {
            if !self.evict() {
                break;
            }
        }
        if use_cache {
            self.stats.lookups += 1;
            self.stats.hits += u64::from(out.keep > 0);
            self.stats.tokens_saved += out.keep as u64;
        }
        self.live_prompt = pk.to_vec();
        out.slots = self.entries.len();
        out.bytes = self.bytes();
        Ok(out)
    }

    /// The live sequence is gone (a failed forward reset the device).
    pub fn live_lost(&mut self) {
        self.live_prompt.clear();
    }

    /// Raw-key start and prompt length of a snapshot of the live sequence (`cur` positions).
    pub fn live_range(&self, cur: usize) -> (usize, usize) {
        let prompt = self.live_prompt.len();
        (self.lo_for(cur, prompt), prompt)
    }

    /// Disk snapshots and their file bytes.
    pub fn disk_len(&self) -> usize {
        self.disk.len()
    }

    pub fn disk_bytes(&self) -> usize {
        self.disk.iter().map(|e| e.bytes).sum()
    }

    /// A disk snapshot holds exactly these positions, or a later state of the same conversation
    /// (one that would supersede a snapshot of them): writing them would add nothing.
    pub fn disk_covers(&self, keys: &[K], prompt_len: usize) -> bool {
        self.disk.iter().any(|o| {
            (o.keys.len() == keys.len() && o.keys == keys)
                || (o.keys.len() > keys.len()
                    && lcp(&o.keys, keys) >= prompt_len.saturating_sub(SUPERSEDE_SLACK).max(1))
        })
    }

    /// Add a disk snapshot (`bytes`: its file). It supersedes the older disk snapshots of its
    /// conversation, then the least recently used go until `disk_budget` holds. Returns false
    /// (and keeps nothing) when it alone exceeds the budget. Removed snapshots: [`Self::take_dropped`].
    pub fn add_disk(
        &mut self,
        keys: Vec<K>,
        prompt_len: usize,
        lo: usize,
        snap: S,
        bytes: usize,
    ) -> bool {
        if bytes > self.disk_budget {
            return false;
        }
        let mut i = 0;
        while i < self.disk.len() {
            let o = &self.disk[i];
            if lcp(&o.keys, &keys) >= o.prompt.len().saturating_sub(SUPERSEDE_SLACK).max(1) {
                let e = self.disk.swap_remove(i);
                self.dropped.push(e.snap);
            } else {
                i += 1;
            }
        }
        self.tick += 1;
        self.disk.push(Entry {
            hi: keys.len(),
            prompt: keys[..prompt_len.min(keys.len())].to_vec(),
            keys,
            lo,
            snap,
            bytes,
            used: self.tick,
            _hold: None,
        });
        while self.disk_bytes() > self.disk_budget {
            let Some(i) = self
                .disk
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.used)
                .map(|(i, _)| i)
            else {
                break;
            };
            let e = self.disk.swap_remove(i);
            self.dropped.push(e.snap);
        }
        true
    }

    /// Disk snapshots removed since the last call (their files are to be deleted).
    pub fn take_dropped(&mut self) -> Vec<S> {
        std::mem::take(&mut self.dropped)
    }

    /// The slots no disk snapshot covers: (keys, prompt length, raw-key start, snapshot).
    pub fn unpersisted(&self) -> Vec<(Vec<K>, usize, usize, S)>
    where
        S: Clone,
    {
        self.entries
            .iter()
            .filter(|e| !self.disk_covers(&e.keys, e.prompt.len()))
            .map(|e| (e.keys.clone(), e.prompt.len(), e.lo, e.snap.clone()))
            .collect()
    }
}
