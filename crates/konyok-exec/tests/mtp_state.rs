// SPDX-License-Identifier: Apache-2.0

//! The MTP head's state follows the sequence: whatever mix of prefill chunks, plain steps,
//! drafts, verifies and rewinds a request runs, before a draft the head holds, for every position,
//! the trunk row of that position paired with the token that follows it. A host twin of the device
//! reads which rows and tokens each pass takes from its launches.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;

use konyok_core::Result;
use konyok_exec::plan::device::CallDev;
use konyok_exec::plan::enc_trace::TraceEnc;
use konyok_graph::{DeviceDecode, DraftSrc};
use konyok_ir::kernel::{BufId, BufRef, Encoder, Io, StepCx};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// What the twin saw.
#[derive(Debug, Default)]
struct Seen {
    /// The position in each trunk row of the last target forward.
    trunk: Vec<usize>,
    /// Per position: the token the head's row was paired with.
    head: BTreeMap<usize, u32>,
    /// Rows of the passes that draft nothing.
    fills: Vec<usize>,
}

#[derive(Debug)]
struct Twin {
    mem: HashMap<BufId, Vec<u8>>,
    seen: Arc<Mutex<Seen>>,
}

/// The token the twin chooses after position `position`.
fn chosen_after(position: usize) -> u32 {
    500 + position as u32
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|word| u32::from_le_bytes(*word)).collect()
}

impl CallDev for Twin {
    fn run_slot(
        &mut self,
        step: StepCx,
        hist: &[u32],
        _state: &dyn Fn(BufRef) -> Result<BufRef>,
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        self.run(step, hist, emit)
    }
    fn bytes(&mut self, at: BufRef) -> &mut [u8] {
        let buffer = self.mem.entry(at.id).or_default();
        let end = (at.off + at.len) as usize;
        if buffer.len() < end {
            buffer.resize(end, 0);
        }
        &mut buffer[at.off as usize..end]
    }
    fn run(
        &mut self,
        step: StepCx,
        _hist: &[u32],
        emit: &mut dyn FnMut(&mut dyn Encoder) -> Result<()>,
    ) -> Result<()> {
        let mut trace = TraceEnc::new(step.clone(), None);
        emit(&mut trace)?;
        let find = |name: &str| trace.launches().iter().find(|l| l.name == name);
        let Some(stage) = find("mtp_stage") else {
            let first = find("mtp_keep_h").map_or(0, |keep| {
                keep.bufs[1].off / (keep.params[0] * 4 / step.nt as u64)
            });
            {
                let trunk = &mut self.seen.lock().unwrap().trunk;
                trunk.resize(first as usize, usize::MAX);
                trunk.extend(step.p0..step.p0 + step.nt);
            }
            let chosen: Vec<u8> = step
                .want
                .iter()
                .flat_map(|&row| chosen_after(step.p0 + row as usize).to_le_bytes())
                .collect();
            let rows = BufRef {
                id: BufId::Io(Io::Chosen),
                off: 0,
                len: chosen.len() as u64,
            };
            self.bytes(rows).copy_from_slice(&chosen);
            return Ok(());
        };
        if find("mtp_keep_r").is_none() {
            self.seen.lock().unwrap().fills.push(step.nt);
        }
        let source = stage.bufs[1];
        let row_bytes = stage.params[0] * stage.params[1] * 4;
        let embed = find("mtp_embed").expect("a pass embeds its tokens");
        let tokens = words(self.bytes(BufRef {
            len: 4 * step.nt as u64,
            ..embed.bufs[1]
        }));
        let trunk_pass = find("mtp_keep_r").is_none_or(|keep| keep.bufs[1].id != source.id);
        if trunk_pass {
            let mut seen = self.seen.lock().unwrap();
            for (row, token) in tokens.into_iter().enumerate() {
                let from = seen.trunk[(source.off / row_bytes) as usize + row];
                assert_eq!(from, step.p0 + row, "the trunk row of another position");
                seen.head.insert(step.p0 + row, token);
            }
        }
        Ok(())
    }
}

/// The head holds every position of `text` but the last, each with its next token.
fn holds(seen: &Arc<Mutex<Seen>>, text: &[u32], what: &str) {
    let seen = seen.lock().unwrap();
    for (position, next) in text.iter().skip(1).enumerate() {
        assert_eq!(seen.head.get(&position), Some(next), "{what}: {position}");
    }
}

/// Prefill `prompt` as `konyok-cache` does.
fn prefill(model: &mut dyn DeviceDecode, prompt: &[u32]) {
    let chunk = model.chunk();
    for start in (0..prompt.len()).step_by(chunk) {
        let end = (start + chunk).min(prompt.len());
        if let Some(&next) = prompt.get(end) {
            model.prefill_next(next);
        }
        let last = end == prompt.len();
        let part = &prompt[start..end];
        model.prefill(part, None, last, None, &[]).unwrap();
    }
}

fn request(drafts: bool) -> (impl DeviceDecode, Arc<Mutex<Seen>>, Vec<u32>) {
    let mut model = m3::row("q38-t8").model();
    let seen = Arc::new(Mutex::new(Seen::default()));
    model.set_device(Box::new(Twin {
        mem: HashMap::new(),
        seen: seen.clone(),
    }));
    model.will_draft(drafts);
    let prompt: Vec<u32> = (0..70).map(|token| 100 + token).collect();
    prefill(&mut model, &prompt);
    (model, seen, prompt)
}

#[test]
fn every_position_reaches_the_head() {
    let (mut model, seen, mut text) = request(true);
    holds(&seen, &text, "prompt");
    assert_eq!(seen.lock().unwrap().fills, [8, 8, 8, 8, 8, 8, 8, 8, 5]);

    let mut last = model.chosen();
    for round in 0..3 {
        text.push(last);
        let drafts = model.draft(DraftSrc::Mtp, last, 3).unwrap().0;
        assert_eq!(drafts.len(), 3);
        holds(&seen, &text, &format!("draft {round}"));
        let at = model.pos();
        let right = chosen_after(at);
        let verified = model.verify(&[last, right, 7, 8], true, &[]).unwrap();
        text.push(right);
        model.truncate(at + 2);
        last = verified.chosen[1];
    }
    text.push(last);
    let steps = model.stretch(last, 4, &[]).unwrap();
    text.extend(&steps);
    model.draft(DraftSrc::Mtp, steps[3], 2).unwrap();
    holds(&seen, &text, "plain steps");
}

/// Plain steps wait for a draft, for the end of the request or until there is no more room: then one
/// call of the head takes the rows of all of them.
#[test]
fn plain_steps_are_filled_together() {
    let (mut model, seen, mut text) = request(true);
    let filled = |model: &mut dyn DeviceDecode, text: &mut Vec<u32>, steps: usize| {
        seen.lock().unwrap().fills.clear();
        let last = model.chosen();
        text.push(last);
        text.extend(model.stretch(last, steps, &[]).unwrap());
        seen.lock().unwrap().fills.iter().sum::<usize>()
    };
    assert_eq!(filled(&mut model, &mut text, 20), 0);
    model
        .draft(DraftSrc::Mtp, *text.last().unwrap(), 2)
        .unwrap();
    holds(&seen, &text, "a draft after plain steps");
    text.pop();
    assert!(filled(&mut model, &mut text, 100) > 0, "the room ends");
    text.pop();
    model.draft(DraftSrc::Mtp, model.chosen(), 1).unwrap();
    assert_eq!(filled(&mut model, &mut text, 10), 0);
    model.set_idle(0, true);
    holds(&seen, &text[..model.pos()], "the end of the request");
}

/// A copy of the sequence holds the head's state too.
#[test]
fn a_snapshot_fills_the_head_first() {
    let (mut model, seen, mut text) = request(true);
    let last = model.chosen();
    text.push(last);
    text.extend(model.stretch(last, 10, &[]).unwrap());
    let at = model.pos();
    model.export(0, at).unwrap();
    holds(&seen, &text[..at], "the snapshot");
}

#[test]
fn a_late_draft_fills_the_last_forward_first() {
    let (mut model, seen, mut text) = request(false);
    assert!(seen.lock().unwrap().head.is_empty(), "no drafts, no fills");
    text.push(model.chosen());
    let last = model.chosen();
    model.draft(DraftSrc::Mtp, last, 2).unwrap();
    let seen = seen.lock().unwrap();
    let held: Vec<usize> = seen.head.keys().copied().collect();
    assert_eq!(held, (64..70).collect::<Vec<_>>());
}

/// A drafting request that goes on from the prompt of one that did not draft: the head gets the rows
/// from the last chunk before it, and its drafts run.
#[test]
fn a_reused_start_fills_only_the_new_rows() {
    let (mut model, seen, mut text) = request(false);
    model.will_draft(true);
    let more: Vec<u32> = (300..320).collect();
    prefill(&mut model, &more);
    text.extend(&more);
    let last = model.chosen();
    text.push(last);
    let drafts = model.draft(DraftSrc::Mtp, last, 2).unwrap().0;
    assert_eq!(drafts.len(), 2);
    let want: BTreeMap<usize, u32> = (64..90).map(|at| (at, text[at + 1])).collect();
    assert_eq!(seen.lock().unwrap().head, want);
}

/// A request that stops drafting and starts again: nothing is filled in between, and the first drafts
/// after it read the rows of the call before them.
#[test]
fn drafting_goes_on_after_a_pause() {
    let (mut model, seen, mut text) = request(true);
    let last = model.chosen();
    text.push(last);
    model.draft(DraftSrc::Mtp, last, 1).unwrap();
    let before = seen.lock().unwrap().head.clone();
    model.will_draft(false);
    let steps = model.stretch(last, 5, &[]).unwrap();
    text.extend(&steps);
    assert_eq!(seen.lock().unwrap().head, before);
    model.will_draft(true);
    let last = model.stretch(steps[4], 1, &[]).unwrap()[0];
    text.push(last);
    model.draft(DraftSrc::Mtp, last, 1).unwrap();
    let seen = seen.lock().unwrap();
    let position = text.len() - 2;
    assert_eq!(seen.head.get(&position), Some(&last));
}

/// A slot whose last request drafted fills nothing for the next one, which does not.
#[test]
fn a_new_request_does_not_draft_until_it_says_so() {
    let (mut model, seen, prompt) = request(true);
    let last = model.chosen();
    model.draft(DraftSrc::Mtp, last, 2).unwrap();
    model.truncate(0);
    seen.lock().unwrap().head.clear();
    prefill(&mut model, &prompt);
    assert!(seen.lock().unwrap().head.is_empty());
}
