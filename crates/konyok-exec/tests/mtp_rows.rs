// SPDX-License-Identifier: Apache-2.0

//! The MTP head drafts for several requests at once: every request gets the drafts it gets alone,
//! whatever the others want, and none leaves a trace in a text. On a host twin of the device
//! (`common/draft_twin.rs`).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/draft_twin.rs"]
mod draft_twin;

use draft_twin::{dice, greedy, guess, next, prompt, prompted};
use konyok_exec::plan::opts::CALL_ROWS;
use konyok_exec::plan::run::PlanModel;
use konyok_graph::{DeviceDecode, DraftSrc, VerifyCall};

/// One verify of `chunks` (`(slot, tokens)`), each cut back to its accepted drafts; the texts grow by
/// what the model chose.
fn verify(model: &mut PlanModel, texts: &mut [Vec<u32>], chunks: &[(usize, Vec<u32>)]) {
    let greedy_draws = Vec::new();
    let calls: Vec<VerifyCall<'_>> = chunks
        .iter()
        .map(|(slot, chunk)| VerifyCall {
            slot: *slot,
            toks: chunk,
            drafts: false,
            fast: false,
            logits: false,
            uni: greedy_draws.as_slice(),
        })
        .collect();
    let verified = model.verify_many(&calls).unwrap();
    for ((slot, chunk), one) in chunks.iter().zip(verified) {
        model.select(*slot).unwrap();
        let drafts = chunk[1..].iter().zip(&one.chosen);
        let kept = drafts.take_while(|(draft, chosen)| draft == chosen).count();
        texts[*slot].extend(&one.chosen[..=kept]);
        model.truncate(texts[*slot].len() - 1);
        assert_eq!(model.pos() + 1, texts[*slot].len());
    }
}

/// The prompts and the first token of each, after a plain step of all slots at once.
fn started(model: &mut PlanModel, slots: usize) -> Vec<Vec<u32>> {
    let mut texts: Vec<Vec<u32>> = (0..slots).map(prompt).collect();
    texts.iter_mut().for_each(|text| text.push(next(text)));
    let plain: Vec<(usize, Vec<u32>)> = (0..slots)
        .map(|slot| (slot, vec![*texts[slot].last().unwrap()]))
        .collect();
    verify(model, &mut texts, &plain);
    texts
}

/// The head's `count` drafts after `text`, one after the other.
fn drafts_after(text: &[u32], count: usize) -> Vec<u32> {
    let mut text = text.to_vec();
    let start = text.len();
    for _ in 0..count {
        text.push(guess(&text));
    }
    text.split_off(start)
}

/// Requests in any order that want different numbers of drafts: a pass runs all that want it, and
/// the host waits once.
#[test]
fn every_request_gets_the_drafts_it_gets_alone() {
    let counts = [2, 0, 3, 1, 3, 1, 2, 3, 1, 1, 2, 3];
    let slots = counts.len();
    let (mut together, seen) = prompted(slots, true, false);
    assert_eq!(together.call_rows(), CALL_ROWS.min(4 * slots));
    let texts = started(&mut together, slots);
    let (mut apart, _) = prompted(slots, true, false);
    assert_eq!(started(&mut apart, slots), texts);
    let calls: Vec<(usize, u32, usize)> = (0..slots)
        .rev()
        .map(|slot| (slot, *texts[slot].last().unwrap(), counts[slot]))
        .collect();
    let before = seen.lock().unwrap().waits;
    let drafted = together.draft_many(DraftSrc::Mtp, &calls).unwrap();
    for (&(slot, last, count), (drafts, _)) in calls.iter().zip(&drafted) {
        apart.select(slot).unwrap();
        let alone = apart.draft(DraftSrc::Mtp, last, count).unwrap().0;
        assert_eq!(*drafts, alone, "slot {slot}");
        assert_eq!(*drafts, drafts_after(&texts[slot], count), "slot {slot}");
    }
    let seen = seen.lock().unwrap();
    assert_eq!(seen.widths, [11, 7, 4]);
    assert_eq!(seen.waits, before + 1);
}

/// A device that cannot chain calls gives the same drafts.
#[test]
fn passes_run_one_by_one_without_a_chain() {
    let (mut model, seen) = prompted(3, false, false);
    let texts = started(&mut model, 3);
    let calls = [0, 1, 2].map(|slot| (slot, *texts[slot].last().unwrap(), 1 + slot));
    let drafted = model.draft_many(DraftSrc::Mtp, &calls).unwrap();
    for (slot, (drafts, _)) in drafted.iter().enumerate() {
        assert_eq!(*drafts, drafts_after(&texts[slot], 1 + slot));
    }
    assert_eq!(seen.lock().unwrap().widths, [3, 2, 1]);
}

/// A request whose last row is not one of the last forward's drafts nothing; the others do.
#[test]
fn a_request_without_its_row_costs_only_its_drafts() {
    let (mut model, _) = prompted(4, true, false);
    let mut texts = started(&mut model, 4);
    let some: Vec<(usize, Vec<u32>)> = [0, 1, 3]
        .map(|slot| (slot, vec![*texts[slot].last().unwrap()]))
        .to_vec();
    verify(&mut model, &mut texts, &some);
    let calls = [0, 1, 2, 3].map(|slot| (slot, *texts[slot].last().unwrap(), 2));
    let drafted = model.draft_many(DraftSrc::Mtp, &calls).unwrap();
    assert!(drafted[2].0.is_empty());
    for slot in [0, 1, 3] {
        assert_eq!(drafted[slot].0, drafts_after(&texts[slot], 2));
    }
    let twice = [calls[0], calls[0]];
    assert!(model.draft_many(DraftSrc::Mtp, &twice).is_err());
}

/// A refused pass gives no drafts and leaves the sequences as they were.
#[test]
fn a_refused_pass_changes_no_sequence() {
    let (mut model, seen) = prompted(3, true, false);
    let mut texts = started(&mut model, 3);
    let calls = [0, 1, 2].map(|slot| (slot, *texts[slot].last().unwrap(), 2));
    seen.lock().unwrap().head_fails = true;
    assert!(model.draft_many(DraftSrc::Mtp, &calls).is_err());
    let drafted = model.draft_many(DraftSrc::Mtp, &calls).unwrap();
    let chunks: Vec<(usize, Vec<u32>)> = drafted
        .into_iter()
        .zip(calls)
        .map(|((drafts, _), (slot, last, _))| (slot, [vec![last], drafts].concat()))
        .collect();
    verify(&mut model, &mut texts, &chunks);
    for (slot, text) in texts.iter().enumerate() {
        assert!(greedy(text, prompt(slot).len()), "slot {slot}");
    }
}

/// Requests that join, end and are replaced, with zero to three drafts each, some with a wrong first
/// draft: every token is the greedy one, every draft is made for its text,
/// and calls of more than eight rows occur.
#[test]
fn shared_rounds_give_the_tokens_of_plain_ones() {
    const SLOTS: usize = CALL_ROWS / 4;
    for seed in 0..6 {
        let state = &mut (seed + 1);
        let (mut model, _) = prompted(SLOTS, true, false);
        let mut texts = started(&mut model, SLOTS);
        let mut starts: Vec<usize> = (0..SLOTS).map(|slot| prompt(slot).len()).collect();
        let (mut widest, mut made) = (0, 0);
        let mut ran: Vec<usize> = (0..SLOTS).collect();
        for _ in 0..80 {
            if dice(state, 4) == 0 {
                let slot = dice(state, SLOTS);
                model.select(slot).unwrap();
                model.truncate(dice(state, starts[slot]));
                let held = model.pos();
                let mut text = texts[slot][..held].to_vec();
                text.extend((0..1 + dice(state, 60)).map(|_| dice(state, 30_000) as u32));
                model.prefill(&text[held..], None, true, None, &[]).unwrap();
                starts[slot] = text.len();
                text.push(next(&text));
                texts[slot] = text;
                ran = vec![slot];
            }
            let running: Vec<usize> = (0..SLOTS).filter(|_| dice(state, 5) > 0).collect();
            let calls: Vec<(usize, u32, usize)> = running
                .iter()
                .map(|&slot| (slot, *texts[slot].last().unwrap(), dice(state, 4)))
                .collect();
            let drafted = model.draft_many(DraftSrc::Mtp, &calls).unwrap();
            let mut chunks = Vec::new();
            for (&(slot, last, wanted), (mut drafts, _)) in calls.iter().zip(drafted) {
                let count = if ran.contains(&slot) { wanted } else { 0 };
                assert!(drafts.len() == count || (drafts.len(), wanted) == (1, 1));
                let expected = drafts_after(&texts[slot], drafts.len());
                assert_eq!(drafts, expected, "seed {seed}, slot {slot}");
                made += drafts.len();
                if dice(state, 4) == 0
                    && let Some(first) = drafts.first_mut()
                {
                    *first = 31_000;
                }
                chunks.push((slot, [vec![last], drafts].concat()));
            }
            let rows = chunks.iter().map(|(_, chunk)| chunk.len()).sum();
            widest = widest.max(rows);
            ran = running;
            verify(&mut model, &mut texts, &chunks);
        }
        for (slot, (text, start)) in texts.iter().zip(starts).enumerate() {
            assert!(greedy(text, start), "seed {seed}, slot {slot}");
        }
        assert!(widest > 12 && made > 100, "{widest} rows, {made} drafts");
    }
}
