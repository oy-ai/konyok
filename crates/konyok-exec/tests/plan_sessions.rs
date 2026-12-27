// SPDX-License-Identifier: Apache-2.0

//! Agent conversations on the slots of a plan model with recurrent state, through the scheduler:
//! every turn's prompt is the last one, a reply that is not token for token what the model chose
//! (a tool call the chat template writes its own way) and a new message. A turn starts from its
//! own conversation's prefix, whichever slot ran it, and gives the tokens of a fresh model; a prompt
//! that only starts like another one uses that beginning and nothing after it.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/agents.rs"]
mod agents;
#[path = "common/m3.rs"]
mod m3;
#[path = "common/twin.rs"]
mod twin;

use agents::{DeviceLm, Greedy, follow_up, last_chunk, message, request, results, scheduler};
use burn::tensor::Tensor;
use konyok_cache::{Event, Scheduler, SelectOutcome, SlotId, StepReport, TokenSelector};
use konyok_core::{Error, Result};
use konyok_exec::plan::run::PlanModel;
use konyok_graph::DeviceSampling;
use std::collections::BTreeMap;

const CHUNK: usize = 64;
const CONTEXT: usize = 8192;
/// A first prompt every conversation shares, as agents share a system prompt.
const SYSTEM: usize = 1100;

fn open(slots: usize, pool: usize, control: &twin::Shared) -> DeviceLm {
    let row = m3::row("q4-t8");
    let mut model = PlanModel::header(row.r.clone(), row.src.clone(), CHUNK, CONTEXT).unwrap();
    if slots > 1 {
        model.with_slots(slots, pool, 16).unwrap();
    }
    DeviceLm::new(twin::on_twin(model, control))
}

fn cold(prompt: &[u32]) -> Vec<u32> {
    let lm = open(1, 0, &Default::default());
    let mut one = scheduler(&lm);
    one.submit(request(0, prompt.to_vec())).unwrap();
    let out = results(&one.run_until_idle(&lm, 1000).unwrap());
    out[&0].0.clone()
}

/// `conversations` for three turns each, `together` requests at a time, in another order every
/// turn. Every turn has to give the tokens of a fresh model, from its own prefix or from 0; the
/// lengths of the prefixes that were not reused.
fn converse(slots: usize, conversations: u32, together: usize, pool: usize) -> Vec<usize> {
    let lm = open(slots, pool, &Default::default());
    let mut scheduler = scheduler(&lm);
    let system = message(1, SYSTEM);
    let mut prompts: Vec<Vec<u32>> = (0..conversations)
        .map(|of| [system.clone(), message(50 + of, 120 + 17 * of as usize)].concat())
        .collect();
    let mut before: Vec<usize> = vec![0; prompts.len()];
    let mut missed = Vec::new();
    for turn in 0..3 {
        let order: Vec<u32> = (0..conversations)
            .map(|i| (i * 7 + turn * 3) % conversations)
            .collect();
        let mut out = BTreeMap::new();
        for group in order.chunks(together) {
            for &of in group {
                let prompt = prompts[of as usize].clone();
                scheduler.submit(request(u64::from(of), prompt)).unwrap();
            }
            out.extend(results(&scheduler.run_until_idle(&lm, 10_000).unwrap()));
        }
        assert_eq!(out.len(), prompts.len());
        for of in 0..conversations {
            let prompt = &mut prompts[of as usize];
            let (tokens, cached) = &out[&u64::from(of)];
            assert_eq!(tokens, &cold(prompt), "conversation {of}, turn {turn}");
            let own = before[of as usize];
            assert!(
                *cached == own || *cached <= SYSTEM,
                "conversation {of}: {cached} of {own}"
            );
            if *cached < own {
                missed.push(own);
            }
            before[of as usize] = last_chunk(prompt, CHUNK);
            *prompt = follow_up(prompt, tokens, of, turn);
        }
    }
    missed
}

#[test]
fn a_follow_up_goes_on_from_its_own_prefix() {
    assert!(converse(1, 1, 1, 0).is_empty());
}

#[test]
fn eight_interleaved_conversations_each_keep_their_prefix() {
    assert!(converse(8, 8, 8, 8 * CONTEXT).is_empty());
}

#[test]
fn a_conversation_comes_back_on_another_slot() {
    assert!(converse(3, 5, 5, 3 * CONTEXT).is_empty());
}

#[test]
fn a_full_pool_costs_idle_conversations_not_requests() {
    let missed = converse(8, 6, 2, 6 * 1024);
    assert!(!missed.is_empty(), "the pool was never full");
    assert!(missed.len() < 2 * 6, "no conversation kept its prefix");
}

#[test]
fn a_cancelled_request_leaves_no_trace() {
    let lm = open(2, 2 * CONTEXT, &Default::default());
    let mut scheduler = scheduler(&lm);
    let first = message(3, 1500);
    scheduler.submit(request(1, first.clone())).unwrap();
    let reply = results(&scheduler.run_until_idle(&lm, 1000).unwrap())[&1]
        .0
        .clone();
    let next = follow_up(&first, &reply, 1, 1);
    for steps in [1, 5] {
        scheduler.submit(request(2, next.clone())).unwrap();
        scheduler.submit(request(3, message(4, 700))).unwrap();
        let mut reports: Vec<StepReport> =
            (0..steps).map(|_| scheduler.step(&lm).unwrap()).collect();
        assert!(scheduler.cancel(2));
        reports.extend(scheduler.run_until_idle(&lm, 1000).unwrap());
        let out = results(&reports);
        assert_eq!(out[&3].0, cold(&message(4, 700)));
    }
    scheduler.submit(request(4, next.clone())).unwrap();
    let out = results(&scheduler.run_until_idle(&lm, 1000).unwrap());
    assert_eq!(out[&4].0, cold(&next));
    assert!(
        out[&4].1 >= last_chunk(&first, CHUNK),
        "{} reused",
        out[&4].1
    );
}

#[test]
fn unrelated_conversations_take_turns_on_one_slot() {
    let lm = open(1, 0, &Default::default());
    let mut scheduler = scheduler(&lm);
    let first = message(5, 1500);
    let mut run = |id: u64, prompt: &[u32]| {
        scheduler.submit(request(id, prompt.to_vec())).unwrap();
        let out = results(&scheduler.run_until_idle(&lm, 1000).unwrap());
        assert_eq!(out[&id].0, cold(prompt), "request {id}");
        out[&id].clone()
    };
    let (reply, _) = run(1, &first);
    run(2, &message(6, 1500));
    let (_, cached) = run(3, &follow_up(&first, &reply, 1, 1));
    let cache = scheduler.status().prompt_cache;
    assert_eq!(cached, last_chunk(&first, CHUNK), "{cache:?}");
    assert_eq!((cache.hits, cache.checkpoints_refused), (1, 0));
}

/// A first request that shares only the system prompt with `other` and ends early must not lend
/// `other` any state past it (docs/scheduler.md, "Prompt cache of batched slots").
fn lends_only_the_start(own: usize, end_early: impl Fn(&DeviceLm, &mut Scheduler, &twin::Shared)) {
    let control = twin::Shared::default();
    let lm = open(2, 2 * CONTEXT, &control);
    let mut scheduler = scheduler(&lm);
    let system = message(1, SYSTEM);
    let first = [system.clone(), message(61, own)].concat();
    scheduler.submit(request(1, first)).unwrap();
    end_early(&lm, &mut scheduler, &control);
    let other = [system, message(62, 300)].concat();
    scheduler.submit(request(2, other.clone())).unwrap();
    let out = results(&scheduler.run_until_idle(&lm, 1000).unwrap());
    assert_eq!(out[&2].0, cold(&other));
    assert!(out[&2].1 <= SYSTEM, "positions of another conversation");
}

#[test]
fn a_cancelled_prompt_lends_only_the_common_start() {
    lends_only_the_start(400, |lm, scheduler, _| {
        for _ in 0..5 {
            scheduler.step(lm).unwrap();
        }
        assert!(scheduler.cancel(1));
        scheduler.run_until_idle(lm, 10).unwrap();
    });
}

/// The failed call leaves the sequence at its checkpoint, inside the system prompt.
#[test]
fn a_failed_reply_lends_only_the_common_start() {
    let own = 20;
    lends_only_the_start(own, |lm, scheduler, control| {
        while !matches!(
            scheduler.step(lm).unwrap().planned[..],
            [ref call] if !call.is_prefill
        ) {}
        control.lock().unwrap().fail_next = true;
        let report = scheduler.step(lm).unwrap();
        assert!(
            report
                .events
                .iter()
                .any(|e| matches!(e, Event::Failed { .. }))
        );
    });
}

/// A request that is cancelled inside the prompt every conversation starts with leaves a sequence
/// shorter than its prompt; another conversation, which only starts alike, goes on from what ran of
/// that beginning at most.
#[test]
fn a_prompt_cancelled_at_any_step_lends_only_what_ran() {
    let system = message(1, SYSTEM);
    let of = |seed: u32| [system.clone(), message(seed, 300)].concat();
    for steps in [1, 2, 9, SYSTEM / CHUNK] {
        let lm = open(2, 2 * CONTEXT, &Default::default());
        let mut scheduler = scheduler(&lm);
        scheduler.submit(request(1, of(60))).unwrap();
        for _ in 0..steps {
            scheduler.step(&lm).unwrap();
        }
        assert!(scheduler.cancel(1));
        scheduler.run_until_idle(&lm, 1000).unwrap();
        scheduler.submit(request(2, of(61))).unwrap();
        let out = results(&scheduler.run_until_idle(&lm, 1000).unwrap());
        assert_eq!(out[&2].0, cold(&of(61)), "after {steps} steps");
        assert!(
            out[&2].1 <= SYSTEM.min(steps * CHUNK),
            "after {steps} steps"
        );
    }
}

/// Runs `prompts` one after another on a model with `slots` slots; each reply has to be that of a
/// fresh model. The prompt positions each of them reused.
fn reused(slots: usize, prompts: &[Vec<u32>]) -> Vec<usize> {
    let lm = open(slots, slots * CONTEXT, &Default::default());
    let mut scheduler = scheduler(&lm);
    let mut positions = Vec::new();
    for (id, prompt) in (0..).zip(prompts) {
        scheduler.submit(request(id, prompt.clone())).unwrap();
        let out = results(&scheduler.run_until_idle(&lm, 1000).unwrap());
        assert_eq!(out[&id].0, cold(prompt), "{slots} slots, prompt {id}");
        positions.push(out[&id].1);
    }
    positions
}

/// The user rewrites the end of the last message, twice.
#[test]
fn an_edited_last_message_keeps_what_stands_before_it() {
    let start = message(1, 2000);
    let prompts: Vec<Vec<u32>> = (0..3)
        .map(|edit| [start.clone(), message(30 + edit, 40)].concat())
        .collect();
    let kept = last_chunk(&start, CHUNK);
    for slots in [1, 2, 3, 8] {
        assert_eq!(reused(slots, &prompts), [0, kept, kept], "{slots} slots");
    }
}

/// The part two prompts have in common ends before the only state the first one can go back to, or
/// is shorter than what is worth a copy: nothing is taken over.
#[test]
fn a_common_start_before_the_kept_state_is_read_again() {
    for common in [600, 1500] {
        let start = message(1, common);
        let prompts: Vec<Vec<u32>> = (0..2)
            .map(|of| [start.clone(), message(30 + of, 700)].concat())
            .collect();
        assert_eq!(reused(4, &prompts), [0, 0], "{common} in common");
    }
    let start = message(1, 600);
    let prompts: Vec<Vec<u32>> = (0..2)
        .map(|of| [start.clone(), message(30 + of, 10)].concat())
        .collect();
    assert_eq!(reused(4, &prompts), [0, 0], "too short for a copy");
}

/// A tool writes a note at the end of the last message and leaves it out in the next turn, with a
/// short request of its own between the turns. Where the note lies on both sides of a chunk's end, the
/// newest kept state is past the common part, and the turn goes on from the one before.
#[test]
fn a_note_at_the_end_of_each_turn_costs_the_last_two_turns_at_most() {
    let mut history = message(1, 1500);
    let (mut prompts, mut least) = (Vec::new(), Vec::new());
    for turn in 0..10 {
        least.push(if turn == 0 {
            0
        } else {
            history.len() - 600 - 2 * CHUNK
        });
        prompts.push([history.clone(), message(70 + turn, 20)].concat());
        prompts.push(message(90 + turn, 30));
        history.extend(message(40 + turn, 300));
    }
    for slots in [2, 3, 8] {
        let positions = reused(slots, &prompts);
        for (turn, least) in least.iter().enumerate() {
            assert!(
                positions[2 * turn] >= *least,
                "{slots} slots, turn {turn}: {positions:?}"
            );
        }
    }
}

/// Two chats with the same 2,000 tokens at the start: the second goes on from a copy of the first
/// one's beginning, then both run at once, each from its own prefix.
#[test]
fn chats_with_one_system_prompt_share_it_and_keep_their_own() {
    let lm = open(4, 4 * CONTEXT, &Default::default());
    let mut scheduler = scheduler(&lm);
    let system = message(1, 2000);
    let prompts = [
        [system.clone(), message(50, 30)].concat(),
        [system.clone(), message(51, 500)].concat(),
    ];
    let mut replies = Vec::new();
    for (id, prompt) in (0..).zip(&prompts) {
        scheduler.submit(request(id, prompt.clone())).unwrap();
        let out = results(&scheduler.run_until_idle(&lm, 1000).unwrap());
        assert_eq!(out[&id].0, cold(prompt));
        replies.push(out[&id].clone());
    }
    assert_eq!(
        [replies[0].1, replies[1].1],
        [0, last_chunk(&system, CHUNK)]
    );
    let next: Vec<Vec<u32>> = (0..)
        .zip(prompts.iter().zip(&replies))
        .map(|(of, (prompt, reply))| follow_up(prompt, &reply.0, of, 1))
        .collect();
    for (id, prompt) in (0..).zip(&next) {
        scheduler.submit(request(id, prompt.clone())).unwrap();
    }
    let out = results(&scheduler.run_until_idle(&lm, 1000).unwrap());
    for (id, (prompt, before)) in (0..).zip(next.iter().zip(&prompts)) {
        let own = last_chunk(before, CHUNK);
        assert_eq!(out[&id], (cold(prompt), own), "chat {id}");
    }
}

/// Tokens of the requests that finished and the errors of those that failed.
fn outcome(reports: &[StepReport]) -> (BTreeMap<u64, usize>, BTreeMap<u64, String>) {
    let (mut done, mut failed) = (BTreeMap::new(), BTreeMap::new());
    for event in reports.iter().flat_map(|r| &r.events) {
        match event {
            Event::Finished { stats, .. } => {
                done.insert(event.request(), stats.generated);
            }
            Event::Failed { error, .. } => {
                failed.insert(event.request(), error.to_string());
            }
            Event::Token { .. } => {}
        }
    }
    (done, failed)
}

/// Eight running conversations that together outgrow the pool by one block: the pool still holds
/// seven of them, so at most one request pays for it.
#[test]
fn a_pool_one_block_too_small_costs_one_request() {
    let len = 4 * CHUNK;
    let lm = open(8, 8 * len + 7 * 16, &Default::default());
    let mut scheduler = scheduler(&lm);
    for id in 0..8 {
        scheduler
            .submit(request(id, message(80 + id as u32, len)))
            .unwrap();
    }
    let (done, failed) = outcome(&scheduler.run_until_idle(&lm, 10_000).unwrap());
    assert_eq!(done.len() + failed.len(), 8);
    assert!(failed.len() <= 1, "{} failed: {failed:?}", failed.len());
}

/// Eight prompts of which the pool holds three and a half: they take turns, none fails.
#[test]
fn prompts_larger_than_the_pool_together_wait_for_room() {
    let len = 16 * CHUNK;
    let lm = open(8, 7 * len / 2, &Default::default());
    let mut scheduler = scheduler(&lm);
    for id in 0..8 {
        scheduler
            .submit(request(id, message(90 + id as u32, len)))
            .unwrap();
    }
    let (done, failed) = outcome(&scheduler.run_until_idle(&lm, 10_000).unwrap());
    assert_eq!(done.len(), 8, "{} failed: {failed:?}", failed.len());
}

/// The device chooses the first `on_device` tokens; then a lazy grammar asks for host logits.
struct Switches {
    on_device: usize,
}

impl TokenSelector for Switches {
    fn select(&mut self, _: SlotId, _: Tensor<2>) -> Result<SelectOutcome> {
        Err(Error::Internal("host rows only".into()))
    }
    fn select_host(&mut self, _: SlotId, logits: &[f32]) -> Option<Result<SelectOutcome>> {
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        Some(Ok(SelectOutcome::Token {
            id: best.unwrap() as u32,
            logprob: None,
        }))
    }
    fn device_sampling(&self) -> Option<DeviceSampling> {
        Greedy.device_sampling().filter(|_| self.on_device > 0)
    }
    fn accept_chosen(&mut self, slot: SlotId, id: u32) -> Result<SelectOutcome> {
        self.on_device -= 1;
        Greedy.accept_chosen(slot, id)
    }
}

/// One slot runs its rows ahead of the selector, several slots one at a time. A change to host
/// logits inside a stretch, which a recurrent state cannot be cut at, gives the same tokens.
#[test]
fn a_switch_to_host_logits_inside_a_stretch_keeps_the_tokens() {
    for len in [20, CHUNK, 3 * CHUNK + 5] {
        for on_device in [1, 2, 7, 33, 40] {
            let run = |slots: usize| {
                let lm = open(slots, slots * CONTEXT, &Default::default());
                let mut scheduler = scheduler(&lm);
                let mut job = request(1, message(70, len));
                job.max_tokens = 48;
                job.selector = Box::new(Switches { on_device });
                scheduler.submit(job).unwrap();
                results(&scheduler.run_until_idle(&lm, 1000).unwrap())[&1]
                    .0
                    .clone()
            };
            assert_eq!(run(1), run(2), "prompt {len}, {on_device} on the device");
        }
    }
}

/// The same prompt again after its request was cancelled inside it goes on from what ran.
#[test]
fn a_cancelled_prompt_goes_on_when_it_comes_again() {
    let lm = open(2, 2 * CONTEXT, &Default::default());
    let mut scheduler = scheduler(&lm);
    let prompt = message(77, 1500);
    scheduler.submit(request(1, prompt.clone())).unwrap();
    for _ in 0..9 {
        scheduler.step(&lm).unwrap();
    }
    assert!(scheduler.cancel(1));
    scheduler.submit(request(2, prompt.clone())).unwrap();
    let out = results(&scheduler.run_until_idle(&lm, 1000).unwrap());
    assert_eq!(out[&2], (cold(&prompt), 9 * CHUNK));
}

/// A repeatable stream of choices.
struct Choices(u64);

impl Choices {
    fn below(&mut self, count: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % count as u64) as usize
    }
}

/// One conversation of [`random_load`].
struct Talk {
    prompt: Vec<u32>,
    /// No request of it has run yet: nothing in the cache is its own.
    new: bool,
    running: Option<u64>,
    reply: Vec<u32>,
}

/// Six conversations that start alike on slots whose pool is too small for all of them, with
/// cancels, failed calls and rewritten last messages. Every reply is that of a fresh model, and the
/// first prompt of a conversation reuses at most the common beginning.
fn random_load(seed: u64) -> (usize, usize) {
    let mut choices = Choices(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let control = twin::Shared::default();
    control.lock().unwrap().binds_whole_parts = true;
    let slots = 2 + choices.below(7);
    let lm = open(slots, 2048 + 16 * choices.below(200), &control);
    let mut scheduler = scheduler(&lm);
    let system = message(1, SYSTEM);
    let start = |choices: &mut Choices| Talk {
        prompt: [
            system.clone(),
            message(choices.0 as u32, 40 + choices.below(300)),
        ]
        .concat(),
        new: true,
        running: None,
        reply: Vec::new(),
    };
    let mut talks: Vec<Talk> = (0..6).map(|_| start(&mut choices)).collect();
    let (mut finished, mut reused) = (0, 0);
    for id in 0..80u64 {
        let of = choices.below(talks.len());
        match talks[of].running {
            None => {
                let prompt = talks[of].prompt.clone();
                scheduler.submit(request(id, prompt)).unwrap();
                talks[of].running = Some(id);
            }
            Some(request) if choices.below(4) == 0 => {
                assert!(scheduler.cancel(request));
                talks[of].running = None;
                talks[of].reply.clear();
                talks[of].new = false;
            }
            Some(_) => {}
        }
        let fails = choices.below(12) == 0;
        control.lock().unwrap().fail_next = fails;
        for _ in 0..choices.below(14) {
            for event in scheduler.step(&lm).unwrap().events {
                let running = Some(event.request());
                let Some(of) = talks.iter().position(|t| t.running == running) else {
                    continue;
                };
                let talk = &mut talks[of];
                match event {
                    Event::Token { id, .. } => {
                        talk.reply.push(id);
                        continue;
                    }
                    Event::Failed { error, .. } => {
                        assert!(error.to_string().contains("as asked"), "{error}");
                    }
                    Event::Finished { stats, .. } => {
                        let want = cold(&talk.prompt);
                        assert!(
                            want == talk.reply,
                            "seed {seed}, request {running:?}: {stats:?}, {:?} of {want:?}",
                            talk.reply
                        );
                        assert!(!talk.new || stats.cached_tokens <= SYSTEM, "seed {seed}");
                        finished += 1;
                        reused += usize::from(stats.cached_tokens > 0);
                        if want.len() == talk.reply.len() {
                            talk.prompt = follow_up(&talk.prompt, &want, of as u32, id as u32);
                        }
                    }
                }
                talk.reply.clear();
                (talk.new, talk.running) = (false, None);
                if choices.below(5) == 0 {
                    let kept = talk.prompt.len() - 1 - choices.below(80);
                    talk.prompt.truncate(kept);
                    talk.prompt.extend(message(choices.0 as u32, 25));
                }
                if talk.prompt.len() > 1900 {
                    talks[of] = start(&mut choices);
                }
            }
        }
    }
    (finished, reused)
}

#[test]
fn random_loads_give_every_request_its_own_tokens() {
    let (mut finished, mut reused) = (0, 0);
    for seed in 1..=60 {
        let counts = random_load(seed);
        finished += counts.0;
        reused += counts.1;
    }
    eprintln!("{finished} requests finished, {reused} of them went on from their own prefix");
    assert!(5 * reused > finished, "{reused} of {finished}");
}
