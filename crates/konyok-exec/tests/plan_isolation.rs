// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Slots of one pool that is full: a call over several slots gives every slot the tokens of its
//! solo run or is refused, and no slot writes a row of another. The device binds the rows of a
//! state part as the Metal kernels do (`q_attn_prep`: the whole part and the row's index), so a
//! region that is shorter than what the call writes shows in the neighbour's rows.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/twin.rs"]
mod twin;

use konyok_core::Result;
use konyok_exec::plan::device::{CallDev, Hint, RegEntry};
use konyok_exec::plan::opts::Opts;
use konyok_exec::plan::run::PlanModel;
use konyok_graph::{DeviceDecode, VerifyCall};
use konyok_ir::kernel::{BufId, BufRef, Encoder, StepCx};
use konyok_ir::ty::SeqRows;
use std::sync::{Arc, Mutex};
use twin::{RATIO, Shared, Twin};

const CHUNK: usize = 16;
const CONTEXT: usize = 1024;

/// The slots of every call over several sequences.
type Batches = Arc<Mutex<Vec<Vec<usize>>>>;

/// The twin with its rows bound as the Metal kernels bind them.
#[derive(Debug)]
struct Bound {
    twin: Twin,
    batches: Batches,
}

/// `row` through the reference to its whole part, as a kernel addresses it.
fn bound(row: BufRef, map: &dyn Fn(BufRef) -> Result<BufRef>) -> Result<BufRef> {
    let positional = twin::decls(CONTEXT)
        .state
        .into_iter()
        .find(|part| row.id == BufId::State(part.0, part.1))
        .map(|part| part.2 * CONTEXT as u64)
        .filter(|&rows| row.off + row.len <= rows);
    let Some(rows) = positional else {
        return map(row);
    };
    let whole = map(BufRef {
        off: 0,
        len: rows,
        ..row
    })?;
    Ok(BufRef {
        off: whole.off + row.off,
        ..row
    })
}

impl CallDev for Bound {
    fn bytes(&mut self, b: BufRef) -> &mut [u8] {
        self.twin.bytes(b)
    }
    fn run(
        &mut self,
        step: StepCx,
        history: &[u32],
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.twin.run(step, history, emit)
    }
    fn run_slot(
        &mut self,
        step: StepCx,
        history: &[u32],
        state: &dyn Fn(BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.twin
            .run_slot(step, history, &|row| bound(row, state), emit)
    }
    fn batches(&self) -> bool {
        true
    }
    fn run_seqs(
        &mut self,
        step: StepCx,
        seqs: &[SeqRows],
        histories: &[&[u32]],
        hints: &[Hint],
        state: &dyn Fn(usize, BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        let slots = seqs.iter().map(|s| s.slot).collect();
        self.batches.lock().unwrap().push(slots);
        let through = |slot: usize, row: BufRef| bound(row, &|whole| state(slot, whole));
        self.twin
            .run_seqs(step, seqs, histories, hints, &through, emit)
    }
    fn put_regs(&mut self, r: Vec<RegEntry>) {
        self.twin.put_regs(r);
    }
    fn take_regs(&mut self) -> Vec<RegEntry> {
        self.twin.take_regs()
    }
}

fn open(slots: usize, pool: usize, batches: &Batches) -> PlanModel {
    let row = m3::row("q4-t8");
    let context = CONTEXT;
    let opts = Opts {
        n_ctx: context,
        ubatch: CHUNK,
        mtp: true,
        ..Opts::default()
    };
    let mut model = PlanModel::load(row.r.clone(), row.src.clone(), opts).unwrap();
    if slots > 1 {
        model.with_slots(slots, pool, RATIO).unwrap();
    }
    let control = Shared::default();
    let vocab = model.n_vocab();
    let mut model = twin::on_twin(model, &control);
    model.set_device(Box::new(Bound {
        twin: Twin::new(vocab, CONTEXT, control),
        batches: batches.clone(),
    }));
    model
}

fn message(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (seed * 977 + i * 131) % 20_000)
        .collect()
}

fn prefill(model: &mut dyn DeviceDecode, prompt: &[u32]) -> u32 {
    let mut at = model.pos();
    while at < prompt.len() {
        let end = (at + CHUNK).min(prompt.len());
        model
            .prefill(&prompt[at..end], None, end == prompt.len(), None, &[])
            .unwrap();
        at = end;
    }
    model.chosen()
}

/// The first token after `prompt`, then `steps` greedy ones, alone on a fresh model.
fn solo(prompt: &[u32], steps: usize) -> Vec<u32> {
    let mut model = open(1, 0, &Batches::default());
    let mut out = vec![prefill(&mut model, prompt)];
    for _ in 0..steps {
        let last = *out.last().unwrap();
        out.push(model.verify(&[last], false, &[]).unwrap().chosen[0]);
    }
    out
}

/// `steps` rounds of one row per slot, all slots in one call; `Err`: a round was refused.
fn together(model: &mut PlanModel, out: &mut [Vec<u32>], steps: usize) -> Result<()> {
    let greedy: &[f32] = &[];
    for _ in 0..steps {
        let last: Vec<[u32; 1]> = out.iter().map(|o| [*o.last().unwrap()]).collect();
        let calls: Vec<VerifyCall<'_>> = last
            .iter()
            .enumerate()
            .map(|(slot, token)| VerifyCall {
                slot,
                toks: token,
                drafts: false,
                uni: greedy,
                fast: false,
                logits: false,
            })
            .collect();
        for (tokens, verified) in out.iter_mut().zip(model.verify_many(&calls)?) {
            tokens.push(verified.chosen[0]);
        }
    }
    Ok(())
}

/// Two running slots stand at the end of their regions and the pool has room for one more block;
/// the third slot's conversation is idle and may go. The first slot's block, taken for the row
/// this very call writes, must not be handed to the second.
#[test]
fn a_shared_call_in_a_full_pool_keeps_every_slot_its_own_rows() {
    let len = 2 * CHUNK;
    let batches = Batches::default();
    let mut model = open(3, 3 * len + RATIO, &batches);
    let prompts: Vec<Vec<u32>> = (0..3).map(|s| message(40 + s, len)).collect();
    let mut out = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        out.push(vec![prefill(&mut model, prompt)]);
    }
    model.set_idle(2, true);
    let running = &mut out[..2];
    let ran = together(&mut model, running, 1);
    let regions: Vec<_> = (0..3).map(|s| model.pool().unwrap().region(s)).collect();
    assert!(ran.is_ok(), "{ran:?} {regions:?}");
    assert_eq!(batches.lock().unwrap().concat(), [0, 1], "one shared call");
    for (slot, tokens) in running.iter().enumerate() {
        assert_eq!(
            tokens,
            &solo(&prompts[slot], 1),
            "slot {slot}, regions {regions:?}"
        );
    }
    for (slot, region) in regions.iter().enumerate().take(2) {
        let region = region.unwrap();
        assert!(
            region.live <= region.len,
            "slot {slot} holds {} positions in a region of {}",
            region.live,
            region.len
        );
        model.select(slot).unwrap();
        assert_eq!(model.pos(), len + 1);
        assert!(
            region.len > len,
            "slot {slot} wrote position {len} outside its region {region:?}"
        );
    }
}

/// No idle conversation to drop: the call is refused, or every slot gets its own tokens. Later
/// prompts of the three conversations, one at a time, give a fresh model's token.
#[test]
fn a_refused_shared_call_leaves_the_other_slots_whole() {
    let len = 2 * CHUNK;
    let batches = Batches::default();
    let mut model = open(3, 3 * len + RATIO, &batches);
    let prompts: Vec<Vec<u32>> = (0..3).map(|s| message(50 + s, len)).collect();
    let mut out = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        out.push(vec![prefill(&mut model, prompt)]);
    }
    if together(&mut model, &mut out[..2], 1).is_ok() {
        for (slot, tokens) in out[..2].iter().enumerate() {
            assert_eq!(tokens, &solo(&prompts[slot], 1), "slot {slot}");
        }
    }
    for slot in 0..prompts.len() {
        model.set_idle(slot, true);
    }
    for (slot, prompt) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        let kept = model.resume_point(prompt.len());
        model.truncate(kept);
        let next = [prompt.clone(), message(60, 3)].concat();
        assert_eq!(prefill(&mut model, &next), solo(&next, 0)[0], "slot {slot}");
    }
}

/// The same pressure for a long run: every slot crosses its block's end again and again, some of
/// them in the same call.
#[test]
fn many_shared_calls_in_a_tight_pool_give_the_solo_tokens() {
    let (len, steps) = (2 * CHUNK, 3 * RATIO);
    let mut wrong = Vec::new();
    for spare in 0..=2 * (steps + RATIO) / RATIO {
        let batches = Batches::default();
        let mut model = open(3, 3 * len + spare * RATIO, &batches);
        let prompts: Vec<Vec<u32>> = (0..3).map(|s| message(70 + s, len)).collect();
        let mut out = Vec::new();
        for (slot, prompt) in prompts.iter().enumerate() {
            model.select(slot).unwrap();
            out.push(vec![prefill(&mut model, prompt)]);
        }
        model.set_idle(2, true);
        let ran = together(&mut model, &mut out[..2], steps);
        for (slot, tokens) in out[..2].iter().enumerate() {
            if ran.is_err() || tokens != &solo(&prompts[slot], steps) {
                wrong.push((spare, slot, ran.is_err()));
            }
        }
    }
    assert!(wrong.is_empty(), "(spare blocks, slot, refused): {wrong:?}");
}
