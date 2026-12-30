// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Running answers that together outgrow the slots' pool: the youngest are paused and come back,
//! and every answer is whole, token for token what it is alone.

#![cfg(target_vendor = "apple")]

use crate::{guessed, m3, twin};

use crate::agents;
use agents::{DeviceLm, Greedy, message, request, results, scheduler, scheduler_with};
use burn::tensor::Tensor;
use konyok_cache::snap::CacheOpts;
use konyok_cache::{
    Budget, Event, PromptCacheConfig, Scheduler, SelectOutcome, SeqRequest, SlotId, SlotState,
    StepReport, TokenSelector,
};
use konyok_core::{Bytes, ErrorKind, Result};
use konyok_exec::plan::run::PlanModel;
use konyok_graph::DeviceSampling;
use std::sync::Arc;

const CHUNK: usize = 64;
const CONTEXT: usize = 2048;
const SLOTS: u64 = 8;
const ANSWER: usize = 90;
/// The largest prompt and its answer: more would never fit alone.
const SMALLEST: usize = 352;

fn model(slots: usize, pool: usize) -> PlanModel {
    let row = m3::row("q4-t8");
    let mut model = PlanModel::header(row.r.clone(), row.src.clone(), CHUNK, CONTEXT).unwrap();
    model.set_undo_rows(8);
    model.with_slots(slots, pool, 16).unwrap();
    twin::on_twin(model, &Default::default())
}

fn open(slots: usize, pool: usize) -> DeviceLm {
    DeviceLm::new(model(slots, pool))
}

fn prompt(id: u64) -> Vec<u32> {
    message(200 + id as u32, 70 + 23 * (id % SLOTS) as usize)
}

/// Draws on the device, with a repeatable stream of uniforms.
struct Draws(u64);

impl TokenSelector for Draws {
    fn select(&mut self, slot: SlotId, logits: Tensor<2>) -> Result<SelectOutcome> {
        Greedy.select(slot, logits)
    }
    fn device_sampling(&self) -> Option<DeviceSampling> {
        Greedy.device_sampling().map(|greedy| DeviceSampling {
            temperature: 1.0,
            top_k: 40,
            ..greedy
        })
    }
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn accept_chosen(&mut self, slot: SlotId, id: u32) -> Result<SelectOutcome> {
        Greedy.accept_chosen(slot, id)
    }
}

/// Every other request draws its tokens.
fn job(id: u64) -> SeqRequest {
    let mut job = request(id, prompt(id));
    job.max_tokens = ANSWER;
    if id % 2 == 1 {
        job.selector = Box::new(Draws(id));
    }
    job
}

fn alone(id: u64) -> Vec<u32> {
    let lm = open(1, CONTEXT);
    let mut scheduler = scheduler(&lm);
    scheduler.submit(job(id)).unwrap();
    results(&scheduler.run_until_idle(&lm, 10_000).unwrap())[&id]
        .0
        .clone()
}

/// The pool all prompts of [`SLOTS`] requests take, but for one block.
fn prompts_and_a_block() -> usize {
    (0..SLOTS)
        .map(|id| (prompt(id).len() + 1).next_multiple_of(16))
        .sum::<usize>()
        + 16
}

/// The requests that are paused now.
fn paused(scheduler: &Scheduler) -> Vec<u64> {
    let slots = scheduler.status().slots;
    let paused = slots.iter().filter(|s| s.state == SlotState::Paused);
    paused.filter_map(|s| s.request).collect()
}

/// Runs what is submitted; the most requests that were paused at once.
fn run(lm: &DeviceLm, scheduler: &mut Scheduler) -> (Vec<StepReport>, usize) {
    let (mut reports, mut most) = (Vec::new(), 0);
    while !scheduler.is_idle() {
        reports.push(scheduler.step(lm).unwrap());
        assert!(reports.len() < 100_000, "no end");
        let paused = paused(scheduler);
        assert!(!paused.contains(&0), "the oldest request was paused");
        most = most.max(paused.len());
    }
    (reports, most)
}

fn all_whole(reports: &[StepReport], ids: impl IntoIterator<Item = u64>) {
    let out = results(reports);
    for id in ids {
        assert_eq!(out[&id].0, alone(id), "request {id}");
    }
}

#[test]
fn answers_that_outgrow_the_pool_together_are_all_whole() {
    for pool in [prompts_and_a_block(), SMALLEST] {
        let lm = open(SLOTS as usize, pool);
        let mut scheduler = scheduler(&lm);
        (0..SLOTS).for_each(|id| scheduler.submit(job(id)).unwrap());
        let (reports, most) = run(&lm, &mut scheduler);
        assert!(most > 0, "pool of {pool}: nothing was paused");
        all_whole(&reports, 0..SLOTS);
    }
}

/// The pool fills again while requests are paused, and each of those waits its turn.
#[test]
fn several_requests_are_paused_at_once() {
    let lm = open(SLOTS as usize, prompts_and_a_block());
    let mut scheduler = scheduler(&lm);
    (0..SLOTS).for_each(|id| scheduler.submit(job(id)).unwrap());
    let (reports, most) = run(&lm, &mut scheduler);
    assert!(most > 1, "{most} paused at once");
    all_whole(&reports, 0..SLOTS);
}

/// Requests whose last draft was refused are paused and come back from their copies; `budget` 0:
/// they have none and run again. A call of eight rows holds two requests with all their drafts.
#[test]
fn requests_with_refused_drafts_are_paused_and_whole() {
    const REQUESTS: u64 = 2;
    let texts: Vec<Vec<u32>> = (0..REQUESTS)
        .map(|id| [prompt(2 * id), alone(2 * id)].concat())
        .collect();
    for budget in [1 << 30, 0] {
        let (device, seen) = guessed::on(model(REQUESTS as usize, SMALLEST), texts.clone());
        let lm = DeviceLm::new(device);
        let options = CacheOpts {
            budget,
            ..CacheOpts::default()
        };
        let mut scheduler = scheduler_with(&lm, copies(options), Arc::new(konyok_cache::Unlimited));
        for id in 0..REQUESTS {
            let mut job = job(2 * id);
            job.stream = Some(Box::new(guessed::Drafts));
            scheduler.submit(job).unwrap();
        }
        let (reports, most) = run(&lm, &mut scheduler);
        assert!(most > 0, "nothing was paused");
        all_whole(&reports, (0..REQUESTS).map(|id| 2 * id));
        let refused = scheduler.status().prompt_cache.checkpoints_refused;
        let seen = seen.lock().unwrap();
        assert!(seen.refused > 0, "{seen:?}");
        if budget > 0 {
            assert!(seen.copied_behind_a_refusal > 0, "{seen:?}");
            assert_eq!(refused, 0);
        } else {
            assert_eq!(seen.copied_behind_a_refusal, 0);
        }
    }
}

/// A prompt cache whose copies of sequences obey `device`.
fn copies(device: CacheOpts) -> PromptCacheConfig {
    PromptCacheConfig {
        device,
        ..PromptCacheConfig::default()
    }
}

/// Runs [`SLOTS`] requests whose copies get `budget` bytes of a grant of `granted`: the most
/// bytes the copies held, and how many were refused.
fn with_copies_in(budget: usize, granted: u64) -> (u64, u64) {
    let lm = open(SLOTS as usize, prompts_and_a_block());
    let memory = Budget::new(Bytes(1 << 40));
    let options = CacheOpts {
        budget,
        ..CacheOpts::default()
    };
    let mut scheduler = scheduler_with(&lm, copies(options), Arc::new(memory.clone()));
    let before = memory.used();
    memory.set_budget(Bytes(before.0 + granted));
    (0..SLOTS).for_each(|id| scheduler.submit(job(id)).unwrap());
    let (mut reports, mut most) = (Vec::new(), 0);
    while !scheduler.is_idle() {
        reports.push(scheduler.step(&lm).unwrap());
        most = most.max(memory.used().0 - before.0);
    }
    all_whole(&reports, 0..SLOTS);
    let refused = scheduler.status().prompt_cache.checkpoints_refused;
    scheduler.drop_prompt_cache();
    assert_eq!(memory.used(), before, "a copy outlived its request");
    (most, refused)
}

/// Copies take no more than the budget and the grant; a request without one runs again.
#[test]
fn a_request_without_room_for_its_copy_runs_again() {
    let plenty = 1 << 30;
    let (whole, refused) = with_copies_in(plenty, plenty as u64);
    assert!(
        whole > 0 && refused == 0,
        "{whole} bytes, {refused} refused"
    );
    let half = whole / 2;
    for (budget, granted) in [(half, u64::MAX >> 24), (plenty as u64, half), (0, 0)] {
        let (most, refused) = with_copies_in(budget as usize, granted);
        assert!(most <= half, "{most} bytes of {half}");
        assert!(refused > 0, "budget {budget}, grant {granted}: all copied");
    }
}

/// Steps until a request is paused.
fn until_paused(lm: &DeviceLm, scheduler: &mut Scheduler, reports: &mut Vec<StepReport>) -> u64 {
    loop {
        if let Some(&id) = paused(scheduler).first() {
            return id;
        }
        assert!(!scheduler.is_idle(), "nothing was paused");
        reports.push(scheduler.step(lm).unwrap());
    }
}

#[test]
fn a_client_that_leaves_while_paused_costs_nobody() {
    let lm = open(SLOTS as usize, prompts_and_a_block());
    let memory = Budget::new(Bytes(1 << 40));
    let mut scheduler = scheduler_with(&lm, PromptCacheConfig::default(), Arc::new(memory.clone()));
    let before = memory.used();
    (0..SLOTS).for_each(|id| scheduler.submit(job(id)).unwrap());
    let mut reports = Vec::new();
    let gone = until_paused(&lm, &mut scheduler, &mut reports);
    assert!(scheduler.cancel(gone));
    reports.push(scheduler.step(&lm).unwrap());
    assert_eq!(scheduler.in_flight() as u64, SLOTS - 1);
    scheduler.submit(job(100 + SLOTS)).unwrap();
    reports.extend(run(&lm, &mut scheduler).0);
    let ended = |r: &StepReport| {
        r.events
            .iter()
            .any(|e| e.request() == gone && !matches!(e, Event::Token { .. }))
    };
    assert!(
        !reports.iter().any(ended),
        "an event for a client that left"
    );
    all_whole(
        &reports,
        (0..SLOTS).filter(|&id| id != gone).chain([100 + SLOTS]),
    );
    scheduler.drop_prompt_cache();
    assert_eq!(memory.used(), before);
}

/// Every place on the device goes to a paused request first.
#[test]
fn no_request_starts_while_one_is_paused() {
    let lm = open(SLOTS as usize, prompts_and_a_block());
    let mut scheduler = scheduler(&lm);
    (0..SLOTS).for_each(|id| scheduler.submit(job(id)).unwrap());
    let mut reports = Vec::new();
    until_paused(&lm, &mut scheduler, &mut reports);
    let late = 100..104;
    late.clone()
        .for_each(|id| scheduler.submit(job(id)).unwrap());
    let running = |scheduler: &Scheduler| -> Vec<u64> {
        let slots = scheduler.status().slots;
        slots.iter().filter_map(|s| s.request).collect()
    };
    while !scheduler.is_idle() {
        let (waited, before) = (!paused(&scheduler).is_empty(), running(&scheduler));
        reports.push(scheduler.step(&lm).unwrap());
        let still = !paused(&scheduler).is_empty();
        let started = running(&scheduler).iter().any(|id| !before.contains(id));
        assert!(
            !(waited && still && started),
            "a request went ahead of a paused one"
        );
    }
    all_whole(&reports, (0..SLOTS).chain(late));
}

/// A request that alone outgrows the pool says so, and the next ones are served.
#[test]
fn an_answer_the_pool_can_never_hold_fails_with_the_reason() {
    let lm = open(2, 160);
    let mut scheduler = scheduler(&lm);
    scheduler.submit(job(3)).unwrap();
    let reports = scheduler.run_until_idle(&lm, 10_000).unwrap();
    let kinds: Vec<ErrorKind> = reports
        .iter()
        .flat_map(|r| &r.events)
        .filter_map(|e| match e {
            Event::Failed { error, .. } => Some(error.kind()),
            _ => None,
        })
        .collect();
    assert_eq!(kinds, [ErrorKind::OutOfMemory]);
    scheduler.submit(job(0)).unwrap();
    all_whole(&scheduler.run_until_idle(&lm, 10_000).unwrap(), [0]);
}
