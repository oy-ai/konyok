// SPDX-License-Identifier: Apache-2.0

//! The MTP head's pick also writes how sure it is of each draft (`rated_argmax`). The device is a
//! recorder.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/mk_q.rs"]
mod mk_q;
#[path = "common/mk_qb.rs"]
mod mk_qb;
#[path = "common/plugged.rs"]
mod plugged;

use konyok_core::Result;
use konyok_exec::plan::device::CallDev;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_exec::plan::opts::Opts;
use konyok_exec::plan::run::PlanModel;
use konyok_graph::{DeviceDecode, DraftSrc};
use konyok_ir::kernel::{BufId, BufRef, Encoder, StepCx};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Rates the drafts 0.75, then 0.25.
#[derive(Debug, Default)]
struct Rater {
    memory: HashMap<BufId, Vec<u8>>,
    passes: Arc<Mutex<usize>>,
}

impl CallDev for Rater {
    fn bytes(&mut self, range: BufRef) -> &mut [u8] {
        let buffer = self.memory.entry(range.id).or_default();
        let end = (range.off + range.len) as usize;
        if buffer.len() < end {
            buffer.resize(end, 0);
        }
        &mut buffer[range.off as usize..end]
    }
    fn run(
        &mut self,
        step: StepCx,
        history: &[u32],
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        let mut trace = TraceEnc::new(step, None).with_history(history);
        emit(&mut trace)?;
        let Some(pick) = trace.launches().iter().find(|l| l.name == "mtp_argmax") else {
            return Ok(());
        };
        let [_, draft, sure] = pick.bufs[..] else {
            panic!("the pick binds {} buffers", pick.bufs.len());
        };
        assert_eq!((draft.off, draft.len), (sure.off, sure.len));
        let rate: f32 = if sure.off == 0 { 0.75 } else { 0.25 };
        self.bytes(sure).copy_from_slice(&rate.to_le_bytes());
        *self.passes.lock().unwrap() += 1;
        Ok(())
    }
    fn run_slot(
        &mut self,
        step: StepCx,
        history: &[u32],
        _state: &dyn Fn(BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.run(step, history, emit)
    }
}

/// The probabilities have a place per draft, as the drafts do, and a pass past the end is an error.
#[test]
fn every_draft_has_a_place_for_its_probability() {
    let (row, resolved, graph) = mk_qb::mtp();
    let mut load = mk_qb::mtp_load(&row, &resolved, &graph);
    let pick = mk_qb::matches_on(&row, &graph, "q_mtp_pick").remove(0);
    let rows = row.max_t;
    assert!(rows > 8, "a call of more than eight rows");
    let mut pass = |first: usize| {
        let step = m3::step(1, 68, row.max_t, row.max_ctx);
        let regs = [("q.mtp.pass", [first as u64 + 1, 0, 1, 1, 0, 0])];
        mk_qb::emit(&graph, &mut load, "q_mtp_pick", &pick, step, &regs)
    };
    for first in [0, 8, rows - 1] {
        let launches = pass(first).unwrap();
        let argmax = launches.iter().find(|l| l.name == "mtp_argmax").unwrap();
        let range = (4 * first as u64, 4);
        for buffer in &argmax.bufs[1..=2] {
            assert_eq!((buffer.off, buffer.len), range);
        }
        assert_ne!(argmax.bufs[1].id, argmax.bufs[2].id);
    }
    let error = pass(rows).unwrap_err().to_string();
    assert!(error.contains("MTP head: drafts"), "{error}");
}

#[test]
fn drafts_come_with_their_probabilities() {
    let source = plugged::header();
    let options = Opts {
        n_ctx: 256,
        ubatch: 64,
        mtp: true,
        ..Opts::default()
    };
    let resolved = m3::resolve("qwen4exp", source.as_ref());
    let mut model = PlanModel::load(resolved, source, options).unwrap();
    let rater = Rater::default();
    let passes = rater.passes.clone();
    model.set_device(Box::new(rater));
    model.prefill(&[7; 16], None, true, None, &[]).unwrap();
    let (drafts, sure) = model.draft(DraftSrc::Mtp, 9, 3).unwrap();
    assert_eq!((drafts.len(), sure), (3, vec![0.75, 0.25, 0.25]));
    assert_eq!(*passes.lock().unwrap(), 3);
}
