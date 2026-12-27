// SPDX-License-Identifier: Apache-2.0

//! Shared decode calls with drafts on a truncated checkpoint, on the GPU: up to 64 rows, different
//! numbers of drafts per request, kept and refused ones. Every request gets the tokens of its plain
//! solo run, and the head's drafts for all requests at once are those of one after the other.
//!
//! The checkpoint is read from `KONYOK_M3_TRUNC`; the tests are ignored without `--ignored`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/real.rs"]
mod real;

use konyok_exec::plan::run::PlanModel;
use konyok_graph::{DeviceDecode, DraftSrc, VerifyCall};
use real::{checkpoint, open_drafting, open_pooled};

const STEPS: usize = 40;
const CONTEXT: usize = 1024;
const PREFILL_ROWS: usize = 64;
const MOST_DRAFTS: usize = 3;

/// `len` fixed pseudo-random token ids.
fn prompt(seed: u32, len: usize) -> Vec<u32> {
    let mut state = seed.wrapping_mul(2_654_435_761);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            10 + (state >> 8) % 30_000
        })
        .collect()
}

/// The token after `tokens` on the selected, empty slot.
fn prefill(model: &mut PlanModel, tokens: &[u32]) -> u32 {
    let calls = tokens.len().div_ceil(PREFILL_ROWS);
    for (place, chunk) in tokens.chunks(PREFILL_ROWS).enumerate() {
        let last = place + 1 == calls;
        model.prefill(chunk, None, last, None, &[]).unwrap();
    }
    model.chosen()
}

/// The plain greedy run after each prompt, each alone.
fn plain(prompts: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let path = checkpoint("qwen4-t8.gguf");
    let mut model = open_pooled("qwen4exp", &path, (1, CONTEXT), (CONTEXT, PREFILL_ROWS));
    let mut runs = Vec::new();
    for tokens in prompts {
        model.truncate(0);
        let mut run = vec![prefill(&mut model, tokens)];
        while run.len() <= STEPS + MOST_DRAFTS {
            let last = *run.last().unwrap();
            run.extend(model.verify(&[last], false, &[]).unwrap().chosen);
        }
        runs.push(run);
    }
    runs
}

/// The drafts of a request in a round: the first `count` tokens of `future`, from `wrong` on others.
fn drafts(future: &[u32], count: usize, wrong: usize) -> Vec<u32> {
    let known = future.iter().take(count).enumerate();
    known
        .map(|(place, &token)| if place < wrong { token } else { token + 1 })
        .collect()
}

fn shared_rounds_match(slots: usize) {
    let prompts: Vec<Vec<u32>> = (0..slots)
        .map(|slot| prompt(slot as u32 + 1, [17, 90, 40][slot % 3]))
        .collect();
    let want = plain(&prompts);
    let path = checkpoint("qwen4-t8.gguf");
    let pool = (slots, slots * CONTEXT);
    let mut model = open_drafting("qwen4exp", &path, pool, (CONTEXT, PREFILL_ROWS));
    assert!(model.call_rows() >= 2 * slots, "{}", model.call_rows());
    let per_request = (model.call_rows() / slots - 1).min(MOST_DRAFTS);
    let mut runs: Vec<Vec<u32>> = Vec::new();
    for (slot, tokens) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        runs.push(vec![prefill(&mut model, tokens)]);
    }
    for round in 0.. {
        let running: Vec<usize> = (0..slots)
            .filter(|&slot| runs[slot].len() < STEPS)
            .collect();
        if running.is_empty() {
            break;
        }
        let calls: Vec<(usize, u32, usize)> = running
            .iter()
            .map(|&slot| {
                let wanted = (slot + round) % (per_request + 1);
                (slot, *runs[slot].last().unwrap(), wanted)
            })
            .collect();
        let made = model.draft_many(DraftSrc::Mtp, &calls).unwrap();
        for (&(slot, last, wanted), (together, _)) in calls.iter().zip(&made) {
            model.select(slot).unwrap();
            if wanted > 0 && !together.is_empty() {
                let alone = model.draft(DraftSrc::Mtp, last, wanted).unwrap().0;
                assert_eq!(*together, alone, "round {round}, slot {slot}");
            }
        }
        let chunks: Vec<Vec<u32>> = calls
            .iter()
            .map(|&(slot, last, count)| {
                let future = &want[slot][runs[slot].len()..];
                let wrong = (slot + 2 * round) % 4;
                [vec![last], drafts(future, count, wrong)].concat()
            })
            .collect();
        let greedy_draws = Vec::new();
        let verifies: Vec<VerifyCall<'_>> = running
            .iter()
            .zip(&chunks)
            .map(|(&slot, chunk)| VerifyCall {
                slot,
                toks: chunk,
                drafts: false,
                fast: false,
                logits: false,
                uni: greedy_draws.as_slice(),
            })
            .collect();
        let verified = model.verify_many(&verifies).unwrap();
        for ((&slot, chunk), one) in running.iter().zip(&chunks).zip(verified) {
            model.select(slot).unwrap();
            let pairs = chunk[1..].iter().zip(&one.chosen);
            let kept = pairs.take_while(|(draft, chosen)| draft == chosen).count();
            runs[slot].extend(&one.chosen[..=kept]);
            model.truncate(prompts[slot].len() + runs[slot].len() - 1);
            let got = &runs[slot];
            assert_eq!(
                got[..],
                want[slot][..got.len()],
                "round {round}, slot {slot}"
            );
        }
    }
    eprintln!("{slots} slots: {STEPS} tokens each as alone");
}

#[test]
#[ignore = "needs a GPU and a truncated checkpoint in KONYOK_M3_TRUNC"]
fn shared_calls_with_drafts_give_the_plain_tokens() {
    for slots in [2, 4, 8, 16, 32] {
        shared_rounds_match(slots);
    }
}
