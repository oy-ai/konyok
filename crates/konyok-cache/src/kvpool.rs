// SPDX-License-Identifier: Apache-2.0

//! A unified KV pool for a device that keeps several sequences ( §4):
//! one pool of `cap` positions per attention layer, shared by the slots as contiguous regions
//! (llama.cpp `--kv-unified`: any slot may use most of the pool while the others are short). The
//! position-indexed attention kernels read a slot's region as a sub-range at its base, so no
//! kernel changes; a page table is phase 2. This file is pure bookkeeping: [`RegionPool::grow`]
//! returns the copies the executor applies to every per-position state part (K, V, index keys,
//! pooled keys) before the next call.
//!
//! Task BAT-01 owns [`RegionPool::grow`]; the rest is the contract.

use konyok_core::{Error, Result};

/// A slot's region: positions `[base, base + len)` of the pool, the first `live` of them in use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub base: usize,
    pub len: usize,
    pub live: usize,
}

/// Copy positions `[from, from + len)` to `[to, to + len)` (overlap allowed: memmove), for
/// `slot`. Moves are applied in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    pub slot: usize,
    pub from: usize,
    pub to: usize,
    pub len: usize,
}

/// The regions of `slots` sequence slots in a pool of `cap` positions; bases and lengths are
/// multiples of `align` (the attention kernels' block, and the index pool's `kpool`).
#[derive(Debug, Clone)]
pub struct RegionPool {
    cap: usize,
    align: usize,
    regions: Vec<Option<Region>>,
}

impl RegionPool {
    /// `cap` is rounded down to `align`.
    pub fn new(cap: usize, align: usize, slots: usize) -> RegionPool {
        let align = align.max(1);
        RegionPool {
            cap: cap / align * align,
            align,
            regions: vec![None; slots],
        }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn align(&self) -> usize {
        self.align
    }

    pub fn slots(&self) -> usize {
        self.regions.len()
    }

    pub fn region(&self, slot: usize) -> Option<Region> {
        self.regions.get(slot).copied().flatten()
    }

    /// Positions held by regions.
    pub fn used(&self) -> usize {
        self.regions.iter().flatten().map(|r| r.len).sum()
    }

    /// The slot's first `live` positions are in use (`live <= len`).
    pub fn set_live(&mut self, slot: usize, live: usize) -> Result<()> {
        match self.regions.get_mut(slot).and_then(Option::as_mut) {
            Some(r) if live <= r.len => {
                r.live = live;
                Ok(())
            }
            _ => Err(Error::InvalidInput(format!(
                "slot {slot}: {live} live positions"
            ))),
        }
    }

    /// The slot holds nothing.
    pub fn free(&mut self, slot: usize) {
        if let Some(r) = self.regions.get_mut(slot) {
            *r = None;
        }
    }

    /// Give back the slot's positions past `max(len, live)` rounded up to `align`.
    pub fn shrink(&mut self, slot: usize, len: usize) {
        if let Some(Some(r)) = self.regions.get_mut(slot) {
            let n = len.max(r.live).next_multiple_of(self.align);
            r.len = r.len.min(n);
        }
    }

    /// Make the slot's region hold at least `need` positions (`n` = `need` rounded up to
    /// `align`), keeping the content of every slot's first `live` positions. The first that
    /// applies:
    /// 1. the region's `len >= n`: nothing changes;
    /// 2. in place: `[base, base + n)` is inside the pool and meets no other region: `len = n`;
    /// 3. a gap: the lowest base `b` such that `[b, b + n)` is inside the pool and meets no other
    ///    region (this slot's own positions count as free): the region becomes `[b, b + n)`,
    ///    one move of its live positions (a slot without a region gets `[b, b + n)`, `live` 0);
    /// 4. compaction: every region (this one with its old length) is packed to the front in
    ///    base order, moves in ascending order; then every region after this slot's shifts right
    ///    by the growth, moves in descending base order; then this region grows in place (a slot
    ///    without a region is placed after the packed ones).
    ///
    /// In 4. the order of the packed regions decides which ones shift, not their base: an empty
    /// region ([`RegionPool::shrink`] of a cleared slot) shares its base with the one behind it.
    ///
    /// Moves copy a region's `live` positions; moves of length 0 and moves onto themselves are
    /// left out. `Err`, with nothing changed, when `n` plus the other regions' lengths exceeds
    /// `cap`, or `slot` is out of range.
    pub fn grow(&mut self, slot: usize, need: usize) -> Result<Vec<Move>> {
        if slot >= self.regions.len() {
            return Err(Error::InvalidInput(format!(
                "slot {slot}: the pool has {} slots",
                self.regions.len()
            )));
        }
        let n = need.next_multiple_of(self.align);
        let others: usize = self
            .regions
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != slot)
            .filter_map(|(_, r)| *r)
            .map(|r| r.len)
            .sum();
        if n + others > self.cap {
            return Err(Error::OutOfMemory(format!(
                "slot {slot}: {need} positions do not fit in {} ({} held by others)",
                self.cap, others
            )));
        }
        let old = self.regions[slot];
        if let Some(r) = old {
            if r.len >= n {
                return Ok(Vec::new());
            }
            if r.base + n <= self.cap && !self.overlaps(slot, r.base, n) {
                self.regions[slot] = Some(Region { len: n, ..r });
                return Ok(Vec::new());
            }
        }
        if let Some(b) = self.gap(slot, n) {
            let live = old.map_or(0, |r| r.live);
            let mut moves = Vec::new();
            if let Some(r) = old
                && let Some(m) = move_of(slot, r.base, b, live)
            {
                moves.push(m);
            }
            self.regions[slot] = Some(Region {
                base: b,
                len: n,
                live,
            });
            return Ok(moves);
        }
        let mut by_base: Vec<(usize, Region)> = self
            .regions
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.map(|r| (i, r)))
            .collect();
        by_base.sort_unstable_by_key(|&(_, r)| r.base);
        let mut moves = Vec::new();
        let mut packed: Vec<(usize, Region, usize)> = Vec::new();
        let mut cur = 0;
        for &(i, r) in &by_base {
            if let Some(m) = move_of(i, r.base, cur, r.live) {
                moves.push(m);
            }
            packed.push((i, r, cur));
            cur += r.len;
        }
        let own = packed
            .iter()
            .position(|&(i, _, _)| i == slot)
            .unwrap_or(packed.len());
        let p = packed.get(own).map_or(cur, |&(_, _, b)| b);
        let growth = n - old.map_or(0, |r| r.len);
        for &(i, r, b) in packed.iter().skip(own + 1).rev() {
            if let Some(m) = move_of(i, b, b + growth, r.live) {
                moves.push(m);
            }
        }
        for (at, &(i, r, b)) in packed.iter().enumerate() {
            let base = if at <= own { b } else { b + growth };
            let len = if i == slot { n } else { r.len };
            self.regions[i] = Some(Region {
                base,
                len,
                live: r.live,
            });
        }
        if old.is_none() {
            self.regions[slot] = Some(Region {
                base: p,
                len: n,
                live: 0,
            });
        }
        Ok(moves)
    }

    /// Does `[from, from + len)` overlap a region of a slot other than `except`?
    fn overlaps(&self, except: usize, from: usize, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        self.regions.iter().enumerate().any(|(i, r)| {
            r.as_ref()
                .is_some_and(|r| i != except && r.base < from + len && from < r.base + r.len)
        })
    }

    /// The lowest aligned base `b` with `[b, b + n)` inside the pool that meets no region but
    /// `except`'s (whose own positions count as free).
    fn gap(&self, except: usize, n: usize) -> Option<usize> {
        let mut b = 0;
        while b + n <= self.cap {
            if !self.overlaps(except, b, n) {
                return Some(b);
            }
            b += self.align;
        }
        None
    }
}

/// A move of `live` positions from `from` to `to`, or `None` when it is empty or onto itself.
fn move_of(slot: usize, from: usize, to: usize, live: usize) -> Option<Move> {
    (live > 0 && from != to).then_some(Move {
        slot,
        from,
        to,
        len: live,
    })
}

/// Kani bounded proofs (`cargo kani`, nightly): `grow` keeps every region inside the pool and
/// disjoint from the others, and `move_of` skips empty or self moves.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Error messages are not proved: formatting them symbolically only costs solver time.
    fn no_format(_: std::fmt::Arguments<'_>) -> String {
        String::new()
    }

    /// The decision without the `Err` value: errors are discarded, their drop glue is solver time.
    fn keep<Value>(result: konyok_core::Result<Value>) -> Option<Value> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                std::mem::forget(error);
                None
            }
        }
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::unwind(16)]
    fn pool_regions_stay_inside_and_apart() {
        let mut pool = RegionPool::new(32, 8, 2);
        let need: usize = kani::any();
        kani::assume(need <= 32);
        let rounded = need.next_multiple_of(8);
        assert!(keep(pool.grow(0, need)).is_some());
        assert!(
            pool.region(0)
                == Some(Region {
                    base: 0,
                    len: rounded,
                    live: 0
                })
        );
        let more: usize = kani::any();
        kani::assume(more <= 32);
        if let Some(moves) = keep(pool.grow(1, more)) {
            let first = pool.region(0).unwrap();
            let second = pool.region(1).unwrap();
            assert!(first.base + first.len <= 32 && second.base + second.len <= 32);
            assert!(
                first.base + first.len <= second.base || second.base + second.len <= first.base
            );
            assert!(
                moves
                    .iter()
                    .all(|entry| entry.len > 0 && entry.from != entry.to)
            );
        }
        assert!(
            move_of(0, 4, 8, 3)
                == Some(Move {
                    slot: 0,
                    from: 4,
                    to: 8,
                    len: 3
                })
        );
        assert!(move_of(0, 4, 4, 3).is_none());
        assert!(move_of(0, 4, 8, 0).is_none());
    }
}
