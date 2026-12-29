// SPDX-License-Identifier: Apache-2.0

//! Ten exact answers beside each other keep the bits of one: the scheduler holds at most eight
//! decoding rows in one call, so a tenth request changes no other request's logits.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_cache::{
    Scheduler, SchedulerConfig, SelectOutcome, SeqRequest, SlotConfig, StepReport, TokenSelector,
    Unlimited,
};
use konyok_core::Result;
use konyok_graph::{LoadOptions, Model, ScheduleRegistry};
use konyok_ops::NumericsProfile;
use std::sync::{Arc, Mutex};

const VOCAB: usize = 277;
const ANSWER: usize = 24;

/// The logits of every token chosen, as bits.
type Seen = Arc<Mutex<Vec<Vec<u32>>>>;

struct Best(Seen);

impl TokenSelector for Best {
    fn select(
        &mut self,
        _slot: konyok_cache::SlotId,
        logits: burn::tensor::Tensor<2>,
    ) -> Result<SelectOutcome> {
        let row: Vec<f32> = logits.into_data().iter::<f32>().collect();
        let best = (0..row.len()).fold(0, |a, b| if row[b] > row[a] { b } else { a });
        let bits = row.iter().map(|x| x.to_bits()).collect();
        self.0.lock().unwrap().push(bits);
        Ok(SelectOutcome::Token {
            id: best as u32,
            logprob: None,
        })
    }
}

fn request(id: u64, prompt: Vec<u32>) -> (SeqRequest, Seen) {
    let seen = Seen::default();
    let request = SeqRequest {
        id,
        prompt,
        max_tokens: ANSWER,
        selector: Box::new(Best(seen.clone())),
        adapter: None,
        lease: None,
        use_prompt_cache: false,
        fast: false,
        drafter: None,
        stream: None,
        media: Vec::new(),
    };
    (request, seen)
}

/// The logits of each prompt's answer and the step reports; prompt `i` is submitted before step
/// `prompts[i].0`.
fn run(model: &dyn Model, prompts: &[(usize, Vec<u32>)]) -> (Vec<Vec<Vec<u32>>>, Vec<StepReport>) {
    let lm = model.as_causal_lm().unwrap();
    let settings = SchedulerConfig {
        slots: SlotConfig {
            n_slots: 10,
            step_tokens: 16,
            prefill_chunk: 16,
        },
        n_ctx: 256,
        page_tokens: 16,
        ..SchedulerConfig::default()
    };
    let schedule = ScheduleRegistry::require("sequential").unwrap();
    let mut scheduler =
        Scheduler::new(lm, schedule, settings, &dev().0, Arc::new(Unlimited)).unwrap();
    let mut seen = Vec::new();
    let mut reports = Vec::new();
    for step in 0..100 {
        for (at, prompt) in prompts {
            if *at == step {
                let (request, logits) = request(seen.len() as u64, prompt.clone());
                scheduler.submit(request).unwrap();
                seen.push(logits);
            }
        }
        reports.push(scheduler.step(lm).unwrap());
    }
    assert!(scheduler.is_idle());
    (
        seen.iter().map(|s| s.lock().unwrap().clone()).collect(),
        reports,
    )
}

fn same_beside_others(prompts: &[(usize, Vec<u32>)]) {
    link();
    let dir = konyok_testkit::tiny::scratch_dir(&format!("same-beside-many-{}", prompts.len()));
    let ternary = konyok_testkit::tiny::qwen35::write(&dir, 7).unwrap();
    let options = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    let model = load_graph("qwen35", &ternary, &options);
    let (together, reports) = run(model.as_ref(), prompts);
    assert!(
        reports
            .iter()
            .any(|r| r.planned.iter().filter(|p| !p.is_prefill).count() > 8)
    );
    for (i, (_, prompt)) in prompts.iter().enumerate() {
        let (alone, _) = run(model.as_ref(), &[(0, prompt.clone())]);
        assert_eq!(alone[0].len(), ANSWER);
        let differ: Vec<usize> = (0..ANSWER)
            .filter(|&t| together[i].get(t) != alone[0].get(t))
            .collect();
        assert!(differ.is_empty(), "request {i}: tokens {differ:?} differ");
    }
}

/// Ten exact requests decode beside each other: a step plans more than eight decoding rows, yet no
/// call holds more than eight, and every answer keeps the bits of one.
#[test]
fn ten_answers_have_the_bits_of_one() {
    if !dev().1.cubecl_kernels {
        return skipped("not a CubeCL device");
    }
    let prompts: Vec<(usize, Vec<u32>)> = (5..=14).map(|len| (0, prompt(len, VOCAB))).collect();
    same_beside_others(&prompts);
}
