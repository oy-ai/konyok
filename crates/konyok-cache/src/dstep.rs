// SPDX-License-Identifier: Apache-2.0

//! The step policy of a device that keeps several sequences ( §5): which
//! slots decode together in one call and with how many drafts, and whose prefill chunk runs
//! next. One rule keeps every sequence bit-identical to its solo run: a call is either decode /
//! verify rows of several slots (at most `rows` rows in all: `DeviceDecode::call_rows`) or one slot's
//! prefill chunk, never both.
//! Slots share a call whatever they sample with: the rows of a call choose their tokens apart.
//!
//! Task BAT-02 owns [`plan`]; the types are the contract.

use konyok_core::{Error, Result};

/// Rows the slots of one call share for their drafts: a call of more slots has one row each.
pub const VERIFY_ROWS: usize = 8;

/// What a slot is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// No request, or waiting for memory.
    Idle,
    /// `left` prompt positions to go.
    Prefill { left: usize },
    /// Choosing tokens.
    Decode,
}

/// One slot as the policy sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotView {
    pub slot: usize,
    pub phase: Phase,
    /// Drafts the slot's adaptive controller asks for (0: plain decode).
    pub want: usize,
}

/// One step: decode calls first, then at most one prefill chunk.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Step {
    /// Per call: `(slot, drafts)` in ascending slot order; a call's rows (one per slot plus its
    /// drafts) are at most `rows`.
    pub calls: Vec<Vec<(usize, usize)>>,
    /// The slot whose next prefill chunk runs after the decode calls.
    pub prefill: Option<usize>,
}

/// The step for `slots` with calls of at most `rows` rows (>= 1). The `g` decoding slots are cut,
/// in slot order, into `g.div_ceil(rows)` calls of `g / calls` or `g / calls + 1` slots (the larger
/// ones first); in a call of `m` slots each slot gets `min(want, rows / m - 1)` drafts. The prefill
/// slot is the first prefilling slot after `last_prefill` in cyclic slot order (the lowest one
/// when `last_prefill` is `None`), so long prompts take turns. `Err` when `rows` is 0 or a slot
/// index repeats.
pub fn plan(slots: &[SlotView], rows: usize, last_prefill: Option<usize>) -> Result<Step> {
    if rows == 0 {
        return Err(Error::InvalidInput(
            "dstep::plan: rows must be at least 1".into(),
        ));
    }
    let mut ids: Vec<usize> = slots.iter().map(|s| s.slot).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) {
        return Err(Error::InvalidInput(
            "dstep::plan: repeated slot index".into(),
        ));
    }

    let mut group: Vec<&SlotView> = slots.iter().filter(|s| s.phase == Phase::Decode).collect();
    group.sort_by_key(|s| s.slot);
    let g = group.len();
    let n = g.div_ceil(rows);
    let mut calls: Vec<Vec<(usize, usize)>> = Vec::with_capacity(n);
    let mut start = 0;
    for i in 0..n {
        let m = g / n + usize::from(i < g % n);
        let chunk = &group[start..start + m];
        let cap = (rows.min(VERIFY_ROWS) / m).saturating_sub(1);
        calls.push(chunk.iter().map(|s| (s.slot, s.want.min(cap))).collect());
        start += m;
    }

    let prefilling: Vec<usize> = slots
        .iter()
        .filter(|s| matches!(s.phase, Phase::Prefill { .. }))
        .map(|s| s.slot)
        .collect();
    let prefill = prefilling
        .iter()
        .copied()
        .filter(|&slot| last_prefill.is_none_or(|lp| slot > lp))
        .min()
        .or_else(|| prefilling.iter().copied().min());

    Ok(Step { calls, prefill })
}
