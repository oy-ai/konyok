// SPDX-License-Identifier: Apache-2.0

//! A truncate into the last call of a sequence with a recurrent state (Qwen4's delta-net): the
//! verify snapshots cover calls of at most `GEMV_T` rows, so only such a call is rolled back into;
//! inside a wider prefill chunk the sequence starts over. The device is a recorder: every launch's
//! state references go through the slot's view, as the Metal device resolves them.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/plugged.rs"]
mod plugged;

use konyok_core::Result;
use konyok_exec::plan::device::{CallDev, GEMV_T, RegEntry, SEQ_REG};
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_exec::plan::opts::{Drafter, Opts};
use konyok_exec::plan::run::PlanModel;
use konyok_graph::DeviceDecode;
use konyok_ir::kernel::{BufId, BufRef, Encoder, Launch, StepCx};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

type Launches = Arc<Mutex<Vec<Launch>>>;

const CHUNK: usize = 128;
const CONTEXT: usize = 1024;

#[derive(Debug, Default)]
struct Recorder {
    host: HashMap<BufId, Vec<u8>>,
    start: Vec<RegEntry>,
    kept: Vec<RegEntry>,
    launches: Launches,
}

impl CallDev for Recorder {
    fn bytes(&mut self, range: BufRef) -> &mut [u8] {
        let buffer = self.host.entry(range.id).or_default();
        let end = (range.off + range.len) as usize;
        if buffer.len() < end {
            buffer.resize(end, 0);
        }
        &mut buffer[range.off as usize..end]
    }
    fn run(
        &mut self,
        step: StepCx,
        hist: &[u32],
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.run_slot(step, hist, &|range| Ok(range), emit)
    }
    fn run_slot(
        &mut self,
        step: StepCx,
        hist: &[u32],
        state: &dyn Fn(BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        let mut encoder = TraceEnc::new(step, None).with_history(hist);
        for (_, key, value) in self.start.drain(..) {
            *encoder.regs(key) = value;
        }
        emit(&mut encoder)?;
        let mut launches = encoder.launches().to_vec();
        for launch in &mut launches {
            for range in &mut launch.bufs {
                *range = state(*range)?;
            }
        }
        *self.launches.lock().unwrap() = launches;
        assert!(konyok_exec::plan::device::SEQ_RB.starts_with(SEQ_REG));
        let pending = *encoder.regs(konyok_exec::plan::device::SEQ_RB);
        self.kept = vec![(None, konyok_exec::plan::device::SEQ_RB, pending)];
        Ok(())
    }
    fn put_regs(&mut self, entries: Vec<RegEntry>) {
        self.start = entries;
    }
    fn take_regs(&mut self) -> Vec<RegEntry> {
        std::mem::take(&mut self.kept)
    }
}

fn model() -> (PlanModel, Launches) {
    drafting(true, Some(GEMV_T as u32 - 1))
}

/// A model whose requests draft from its own head (`head`), `draft_max` tokens at most.
fn drafting(head: bool, draft_max: Option<u32>) -> (PlanModel, Launches) {
    let source = plugged::header();
    let resolved = m3::resolve("qwen4exp", source.as_ref());
    let context = CONTEXT;
    let options = Opts {
        n_ctx: context,
        ubatch: CHUNK,
        slots: 2,
        pool_ctx: 2 * CONTEXT,
        mtp: head,
        drafter: Drafter::Auto,
        draft_max,
        ..Opts::default()
    };
    let mut model = PlanModel::load(resolved, source, options).unwrap();
    let recorder = Recorder::default();
    let launches = recorder.launches.clone();
    model.set_device(Box::new(recorder));
    (model, launches)
}

/// The launches named `name` of the last call.
fn named(launches: &Launches, name: &str) -> Vec<Launch> {
    let launches = launches.lock().unwrap();
    launches
        .iter()
        .filter(|one| one.name == name)
        .cloned()
        .collect()
}

/// The next request shares `keep` tokens with a chunk that was the slot's last call: a state after
/// `keep` rows of it was never saved, so the sequence starts over.
fn rewind_into_a_chunk(keep: usize) {
    let (mut model, launches) = model();
    model.select(1).unwrap();
    model.prefill(&[7; CHUNK], None, true, None, &[]).unwrap();
    model.truncate(keep);
    let at = model.pos();
    model.prefill(&[8; 16], None, true, None, &[]).unwrap();
    let restored = named(&launches, "rb_ssm");
    assert!(
        restored.is_empty(),
        "keep {keep}: a stale state is restored"
    );
    assert_eq!(at, 0, "keep {keep}");
}

#[test]
fn a_rewind_to_a_late_row_of_a_chunk_starts_over() {
    rewind_into_a_chunk(94);
}

/// Inside the range of the snapshots, where no bounds check can tell.
#[test]
fn a_rewind_to_an_early_row_of_a_chunk_starts_over() {
    rewind_into_a_chunk(3);
    rewind_into_a_chunk(GEMV_T - 1);
}

/// A verify's rows are rolled back into, from the slot's own snapshots.
#[test]
fn a_truncate_into_a_verify_restores_its_row() {
    let (mut model, launches) = model();
    let mut sources = Vec::new();
    for slot in 0..2 {
        model.select(slot).unwrap();
        model.prefill(&[7; 16], None, true, None, &[]).unwrap();
        model.verify(&[9; GEMV_T], true, &[]).unwrap();
        model.truncate(16 + 3);
        assert_eq!(model.pos(), 16 + 3);
        model.prefill(&[8], None, true, None, &[]).unwrap();
        let restored = named(&launches, "rb_ssm");
        assert!(!restored.is_empty());
        sources.push(restored[0].bufs[0]);
    }
    let row = sources[0].len;
    assert_eq!(sources[0].off, 2 * row);
    let slot_bytes = (GEMV_T as u64 - 1) * row;
    assert_eq!(sources[1].off, slot_bytes + 2 * row);
}

/// Every slot pays for the states of the rows it can go back into, and for no others.
#[test]
fn a_slot_holds_a_state_for_each_draft() {
    let held = |head, draft_max| {
        let (model, _) = drafting(head, draft_max);
        let rows = model.verify_cap(GEMV_T);
        let trunk = |part: &&(u32, u8, u64, u64)| part.0 < konyok_exec::plan::state::PART_STATE;
        let parts = model.seq().parts().iter().filter(trunk);
        (rows, parts.map(|part| part.3).sum::<u64>())
    };
    let (alone, none) = held(false, None);
    let (one_draft, one) = held(true, None);
    let (two_drafts, two) = held(true, Some(2));
    let (most_drafts, most) = held(true, Some(GEMV_T as u32 - 1));
    assert_eq!(
        (alone, one_draft, two_drafts, most_drafts),
        (1, 2, 3, GEMV_T)
    );
    assert!(none < one);
    let row = two - one;
    assert!(row > 0);
    assert_eq!(most - two, (GEMV_T as u64 - 3) * row);
}

/// With one draft a refused one is taken back, in either slot; without drafts nothing is.
#[test]
fn a_refused_draft_goes_back_one_row() {
    let (mut model, launches) = drafting(true, None);
    for slot in 0..2 {
        model.select(slot).unwrap();
        model.prefill(&[7; 16], None, true, None, &[]).unwrap();
        model.verify(&[9, 9], true, &[]).unwrap();
        model.truncate(17);
        assert_eq!(model.pos(), 17);
        model.prefill(&[8], None, true, None, &[]).unwrap();
        assert!(!named(&launches, "rb_ssm").is_empty());
    }
    assert!(model.verify(&[9; 3], true, &[]).is_err());
    let (mut plain, _) = drafting(false, None);
    plain.prefill(&[7; 16], None, true, None, &[]).unwrap();
    assert!(plain.verify(&[9; 2], true, &[]).is_err());
    plain.verify(&[9], false, &[]).unwrap();
    assert_eq!(plain.pos(), 17);
}
