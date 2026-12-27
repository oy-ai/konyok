// SPDX-License-Identifier: Apache-2.0

//! The MTP head's state of several requests that share calls: before a request drafts, the head
//! holds every position of its text with the token that follows it, whatever its neighbours do
//! (`common/draft_twin.rs`; one request alone: `mtp_state.rs`).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/draft_twin.rs"]
mod draft_twin;

use draft_twin::{Seen, dice, greedy, next, prompt, prompted};
use konyok_exec::plan::opts::CALL_ROWS;
use konyok_exec::plan::run::PlanModel;
use konyok_graph::{DeviceDecode, DraftSrc, VerifyCall};
use std::sync::{Arc, Mutex};

/// The head's state holds every position of `text`, the text of `slot`, but the last.
fn holds(seen: &Arc<Mutex<Seen>>, slot: usize, text: &[u32], what: &str) {
    let seen = seen.lock().unwrap();
    for (position, next) in text.iter().skip(1).enumerate() {
        let held = seen.state.get(&(slot, position));
        assert_eq!(held, Some(next), "{what}: slot {slot}, position {position}");
    }
}

/// The requests' texts, each with the token after its prompt.
fn texts(slots: usize) -> Vec<Vec<u32>> {
    let start = |slot| {
        let mut text = prompt(slot);
        text.push(next(&text));
        text
    };
    (0..slots).map(start).collect()
}

/// One shared verify of the `chunks` (slot, last token and drafts); the texts keep what is right.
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
        let pairs = chunk[1..].iter().zip(&one.chosen);
        let kept = pairs.take_while(|(draft, chosen)| draft == chosen).count();
        model.select(*slot).unwrap();
        model.truncate(texts[*slot].len() + kept);
        texts[*slot].extend(&one.chosen[..=kept]);
    }
}

/// `right` right tokens after `text`, then `wrong` wrong ones, behind its last token.
fn chunk(text: &[u32], right: usize, wrong: usize) -> Vec<u32> {
    let mut future = text.to_vec();
    for _ in 0..right {
        future.push(next(&future));
    }
    let mut chunk = future[text.len() - 1..].to_vec();
    chunk.extend((0..wrong).map(|_| 40_000));
    chunk
}

/// The drafts of every slot of `slots` that wants some, in shared passes.
fn draft(model: &mut PlanModel, texts: &[Vec<u32>], wanted: &[(usize, usize)]) {
    let calls: Vec<(usize, u32, usize)> = wanted
        .iter()
        .map(|&(slot, count)| (slot, *texts[slot].last().unwrap(), count))
        .collect();
    let made = model.draft_many(DraftSrc::Mtp, &calls).unwrap();
    for (&(slot, count), (drafts, _)) in wanted.iter().zip(made) {
        assert_eq!(drafts.len(), count, "slot {slot}");
    }
}

/// Requests keep one, two and three drafts of a shared verify: the pass that drafts next fills
/// what those rows left out, for all of them at once.
#[test]
fn a_shared_pass_leaves_no_gap() {
    for chains in [false, true] {
        let (mut model, seen) = prompted(3, chains, true);
        let mut texts = texts(3);
        let plain: Vec<_> = (0..3)
            .map(|slot| (slot, chunk(&texts[slot], 0, 0)))
            .collect();
        verify(&mut model, &mut texts, &plain);
        draft(&mut model, &texts, &[(0, 1), (1, 2), (2, 3)]);
        let kept: Vec<_> = (0..3)
            .map(|slot| (slot, chunk(&texts[slot], slot + 1, usize::from(slot < 2))))
            .collect();
        verify(&mut model, &mut texts, &kept);
        seen.lock().unwrap().fills.clear();
        draft(&mut model, &texts, &[(0, 3), (1, 1), (2, 2)]);
        for (slot, text) in texts.iter().enumerate() {
            holds(&seen, slot, text, "after the shared drafts");
        }
        assert_eq!(
            seen.lock().unwrap().fills,
            [1 + 2 + 3],
            "one pass fills all"
        );
    }
}

/// A request that gets no drafts while its neighbour does, and one whose rows another request's
/// prompt replaces, miss nothing when they draft later.
#[test]
fn rows_of_requests_that_wait_are_filled() {
    let (mut model, seen) = prompted(3, true, true);
    let mut texts = texts(3);
    for round in 0..3 {
        draft(&mut model, &texts, &[(2, 1)][..usize::from(round > 0)]);
        let chunks: Vec<_> = (0..3)
            .map(|slot| (slot, chunk(&texts[slot], slot, 1)))
            .collect();
        verify(&mut model, &mut texts, &chunks);
    }
    model.select(1).unwrap();
    model.truncate(0);
    model.will_draft(true);
    model.prefill(&prompt(1), None, true, None, &[]).unwrap();
    texts[1] = prompt(1);
    texts[1].push(next(&prompt(1)));
    let chunks: Vec<_> = (0..3)
        .map(|slot| (slot, chunk(&texts[slot], 0, 0)))
        .collect();
    verify(&mut model, &mut texts, &chunks);
    draft(&mut model, &texts, &[(0, 1), (1, 1), (2, 1)]);
    for (slot, text) in texts.iter().enumerate() {
        holds(&seen, slot, text, "after a neighbour's prompt");
    }
}

/// Any mix of shared and lone drafts, kept and refused ones, also where the rows
/// of a round take more than one call.
#[test]
fn no_mix_of_rounds_leaves_a_gap() {
    const SLOTS: usize = CALL_ROWS / 2;
    let mut split = 0;
    for seed in 1..=20 {
        let mut state = seed;
        let (mut model, seen) = prompted(SLOTS, seed % 2 == 0, true);
        let mut texts = texts(SLOTS);
        for round in 0..12 {
            let mut running: Vec<usize> = (0..SLOTS).filter(|_| dice(&mut state, 4) > 0).collect();
            if running.is_empty() {
                running.push(dice(&mut state, SLOTS));
            }
            if dice(&mut state, 3) > 0 {
                let wanted: Vec<(usize, usize)> = running
                    .iter()
                    .map(|&slot| (slot, 1 + dice(&mut state, 3)))
                    .collect();
                let calls: Vec<_> = wanted
                    .iter()
                    .map(|&(slot, count)| (slot, *texts[slot].last().unwrap(), count))
                    .collect();
                let made = model.draft_many(DraftSrc::Mtp, &calls).unwrap();
                for (&(slot, _), (drafts, _)) in wanted.iter().zip(made) {
                    if !drafts.is_empty() {
                        holds(&seen, slot, &texts[slot], &format!("seed {seed}, {round}"));
                    }
                }
            }
            let mut chunks = Vec::new();
            for &slot in &running {
                let (right, wrong) = (dice(&mut state, 3), dice(&mut state, 2));
                chunks.push((slot, chunk(&texts[slot], right, wrong)));
            }
            if dice(&mut state, 3) == 0 {
                let slot = dice(&mut state, SLOTS);
                model.select(slot).unwrap();
                let steps = 1 + dice(&mut state, 5);
                let last = *texts[slot].last().unwrap();
                texts[slot].extend(model.stretch(last, steps, &[]).unwrap());
                chunks.retain(|chunk| chunk.0 != slot);
                if chunks.is_empty() || dice(&mut state, 2) == 0 {
                    draft(&mut model, &texts, &[(slot, 1)]);
                    holds(
                        &seen,
                        slot,
                        &texts[slot],
                        &format!("seed {seed}, {round}, alone"),
                    );
                    continue;
                }
            }
            split += usize::from(chunks.iter().map(|one| one.1.len()).sum::<usize>() > CALL_ROWS);
            verify(&mut model, &mut texts, &chunks);
        }
        for (slot, text) in texts.iter().enumerate() {
            assert!(greedy(text, prompt(slot).len()));
        }
    }
    assert!(split > 0, "a round of several calls");
}

/// A call whose requests take all its rows has none for a draft: nothing is filled for it.
#[test]
fn a_full_call_fills_nothing() {
    const SLOTS: usize = CALL_ROWS;
    let (mut model, seen) = prompted(SLOTS, true, true);
    let mut texts = texts(SLOTS);
    seen.lock().unwrap().fills.clear();
    for _ in 0..3 {
        let chunks: Vec<_> = (0..SLOTS)
            .map(|slot| (slot, chunk(&texts[slot], 0, 0)))
            .collect();
        verify(&mut model, &mut texts, &chunks);
    }
    assert!(seen.lock().unwrap().fills.is_empty());
}
