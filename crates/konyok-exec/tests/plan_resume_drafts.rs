// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! With `prompt_cache_exact = false` a conversation goes on from the end of its last answer, also when
//! that answer was written with drafts: from the same position as without them, with the same tokens.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/agents.rs"]
mod agents;
#[path = "common/guessed.rs"]
mod guessed;
#[path = "common/m3.rs"]
mod m3;
#[path = "common/twin.rs"]
mod twin;

use agents::{DeviceLm, Greedy, message, request, results, scheduler};
use burn::tensor::Tensor;
use konyok_cache::{DeviceStream, SelectOutcome, SlotId, TokenSelector};
use konyok_core::Result;
use konyok_exec::plan::run::PlanModel;
use konyok_graph::{DeviceDecode, DeviceSampling};

const CHUNK: usize = 64;
const CONTEXT: usize = 2048;
/// The token a chat template writes behind an answer.
const END: u32 = 19_999;
const TURNS: usize = 3;

fn model(slots: usize) -> PlanModel {
    let row = m3::row("q4-t8");
    let mut model = PlanModel::header(row.r.clone(), row.src.clone(), CHUNK, CONTEXT).unwrap();
    model.set_undo_rows(8);
    model.set_exact_resume(false);
    if slots > 1 {
        model.with_slots(slots, slots * CONTEXT, 16).unwrap();
    }
    twin::on_twin(model, &Default::default())
}

/// Greedy, and the answer ends by itself behind so many tokens.
struct Ends(usize);

impl TokenSelector for Ends {
    fn select(&mut self, slot: SlotId, logits: Tensor<2>) -> Result<SelectOutcome> {
        Greedy.select(slot, logits)
    }
    fn device_sampling(&self) -> Option<DeviceSampling> {
        Greedy.device_sampling()
    }
    fn accept_chosen(&mut self, slot: SlotId, id: u32) -> Result<SelectOutcome> {
        let Some(left) = self.0.checked_sub(1) else {
            return Ok(SelectOutcome::Stop);
        };
        self.0 = left;
        Greedy.accept_chosen(slot, id)
    }
}

/// One token in every round, without a draft.
struct Alone;

impl DeviceStream for Alone {
    fn next(
        &mut self,
        device: &mut dyn DeviceDecode,
        last: u32,
        _: usize,
        _: &mut dyn FnMut() -> f32,
    ) -> Result<Vec<u32>> {
        Ok(device.verify(&[last], false, &[])?.chosen)
    }
}

/// Per turn and conversation: the tokens and the reused positions.
type Turns = Vec<Vec<(Vec<u32>, usize)>>;

/// Conversations of [`TURNS`] turns, all at once, whose answers have `answer` tokens or a few more.
/// Also every prompt with its answer.
fn converse(lm: &DeviceLm, slots: usize, answer: usize, drafts: bool) -> (Turns, Vec<Vec<u32>>) {
    let mut scheduler = scheduler(lm);
    let mut prompts: Vec<Vec<u32>> = (0..slots as u32)
        .map(|of| message(300 + of, 150 + 37 * of as usize))
        .collect();
    let (mut turns, mut texts) = (Vec::new(), Vec::new());
    for turn in 0..TURNS as u32 {
        for (of, prompt) in prompts.iter().enumerate() {
            let mut job = request(of as u64, prompt.clone());
            job.max_tokens = 100;
            job.selector = Box::new(Ends(answer + of));
            job.stream = Some(match drafts {
                true => Box::new(guessed::Drafts),
                false => Box::new(Alone),
            });
            scheduler.submit(job).unwrap();
        }
        let out = results(&scheduler.run_until_idle(lm, 10_000).unwrap());
        for (of, prompt) in prompts.iter_mut().enumerate() {
            prompt.extend(&out[&(of as u64)].0);
            texts.push(prompt.clone());
            prompt.push(END);
            prompt.extend(message(400 + 10 * of as u32 + turn, 80 + 9 * of));
        }
        turns.push(out.into_values().collect());
    }
    (turns, texts)
}

#[test]
fn a_conversation_goes_on_from_the_end_of_an_answer_with_drafts() {
    for slots in [1, 3] {
        for answer in 1..10 {
            let plain = DeviceLm::new(guessed::on(model(slots), Vec::new()).0);
            let (expected, texts) = converse(&plain, slots, answer, false);
            for (turn, conversations) in expected.iter().enumerate().skip(1) {
                for (of, (_, reused)) in conversations.iter().enumerate() {
                    let before = &texts[(turn - 1) * slots + of];
                    assert_eq!(*reused, before.len(), "{slots} slots, {answer} tokens");
                }
            }
            let (device, seen) = guessed::on(model(slots), texts);
            let (drafted, _) = converse(&DeviceLm::new(device), slots, answer, true);
            assert_eq!(drafted, expected, "{slots} slots, {answer} tokens");
            assert!(
                answer < 3 || seen.lock().unwrap().refused > 0,
                "no refused draft"
            );
        }
    }
}
