// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Eight agent conversations at once on the slots of a truncated real checkpoint on Metal: a
//! follow-up prompt runs its new part and less than one prefill chunk of the old, and gives the
//! tokens of a model that never saw the conversation. Prints how much of the prompts was reused and
//! the time to the first token. Skipped without the checkpoint (`KONYOK_M3_TRUNC`).

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

#[path = "common/agents.rs"]
mod agents;
#[path = "common/real.rs"]
mod real;

use agents::{DeviceLm, follow_up, last_chunk, message, request, results, scheduler};
use konyok_cache::{Event, Scheduler};
use real::{checkpoint, open_pooled};
use std::collections::BTreeMap;
use std::time::Instant;

const SLOTS: usize = 8;
const CHUNK: usize = 512;
const CONTEXT: usize = 16384;
const SYSTEM: usize = 6000;

/// Tokens and reused positions per request, and the seconds to each first token, shortest first.
type Turn = (BTreeMap<u64, (Vec<u32>, usize)>, Vec<f64>);

fn turn(lm: &DeviceLm, scheduler: &mut Scheduler, prompts: &[Vec<u32>]) -> Turn {
    let start = Instant::now();
    for (id, prompt) in prompts.iter().enumerate() {
        scheduler
            .submit(request(id as u64, prompt.clone()))
            .unwrap();
    }
    let mut first: BTreeMap<u64, f64> = BTreeMap::new();
    let mut reports = Vec::new();
    while !scheduler.is_idle() {
        let report = scheduler.step(lm).unwrap();
        for event in &report.events {
            if let Event::Token { request, .. } = event {
                let seconds = start.elapsed().as_secs_f64();
                first.entry(*request).or_insert(seconds);
            }
        }
        reports.push(report);
    }
    let mut seconds: Vec<f64> = first.into_values().collect();
    seconds.sort_by(f64::total_cmp);
    (results(&reports), seconds)
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn eight_conversations_reuse_their_prompts() {
    let (id, file) = ("qwen4exp", "qwen4-t8.gguf");
    let path = checkpoint(file);
    let open = |slots: usize| {
        let sizes = (slots, slots * CONTEXT);
        DeviceLm::new(open_pooled(id, &path, sizes, (CONTEXT, CHUNK)))
    };
    let mut prompts: Vec<Vec<u32>> = (0..SLOTS as u32)
        .map(|of| {
            [
                message(1, SYSTEM),
                message(50 + of, 1900 + 97 * of as usize),
            ]
            .concat()
        })
        .collect();
    let lm = open(SLOTS);
    let mut agents = scheduler(&lm);
    let mut want_reuse = 0;
    let (mut reused, mut last) = (0, 0);
    for number in 0..3 {
        let (out, seconds) = turn(&lm, &mut agents, &prompts);
        let all: usize = prompts.iter().map(Vec::len).sum();
        reused = out.values().map(|o| o.1).sum();
        eprintln!(
            "turn {number}: {reused} of {all} prompt tokens reused ({:.1} %), first token after \
             {:.3} s (median), {:.3} s (last)",
            100.0 * reused as f64 / all as f64,
            seconds[seconds.len() / 2],
            seconds[seconds.len() - 1],
        );
        last = want_reuse;
        want_reuse = prompts.iter().map(|p| last_chunk(p, CHUNK)).sum();
        if number == 2 {
            let fresh = open(1);
            for (of, prompt) in prompts.iter().enumerate() {
                let mut alone = scheduler(&fresh);
                let mut job = request(0, prompt.clone());
                job.use_prompt_cache = false;
                alone.submit(job).unwrap();
                let want = results(&alone.run_until_idle(&fresh, 1000).unwrap());
                assert_eq!(out[&(of as u64)].0, want[&0].0, "conversation {of}");
            }
        }
        for (of, prompt) in prompts.iter_mut().enumerate() {
            *prompt = follow_up(prompt, &out[&(of as u64)].0, of as u32, number);
        }
    }
    assert_eq!(reused, last, "positions reused in the last turn");
}
