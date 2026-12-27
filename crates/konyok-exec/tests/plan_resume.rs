// SPDX-License-Identifier: Apache-2.0

//! Where a sequence with recurrent state can be cut, saved and resumed, on a host twin that keeps
//! one of every kind of state (`common/twin.rs`). Every test compares the last logits and the
//! tokens after them with those of a model that prefilled the whole prompt.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/m3.rs"]
mod m3;
#[path = "common/twin.rs"]
mod twin;

use konyok_exec::plan::opts::{Drafter, Opts};
use konyok_exec::plan::run::PlanModel;
use konyok_exec::plan::state::Tail;
use konyok_graph::{DeviceDecode, Snap};
use twin::Shared;

const CHUNK: usize = 16;
const CONTEXT: usize = 1024;

/// As the load path opens it (verify snapshots on), with the twin's states.
fn open(slots: usize, pool: usize, control: &Shared) -> PlanModel {
    let context = CONTEXT;
    let row = m3::row("q4-t8");
    let opts = Opts {
        n_ctx: context,
        ubatch: CHUNK,
        mtp: true,
        drafter: Drafter::Ngram,
        draft_max: Some(7),
        ..Opts::default()
    };
    let mut model = PlanModel::load(row.r.clone(), row.src.clone(), opts).unwrap();
    if slots > 1 {
        model.with_slots(slots, pool, RATIO).unwrap();
    }
    twin::on_twin(model, control)
}

const RATIO: usize = twin::RATIO;

fn single() -> PlanModel {
    open(1, 0, &Shared::default())
}

fn message(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (seed * 977 + i * 131) % 20_000)
        .collect()
}

/// Prefill the rest of `prompt` from the sequence's position; the last logits.
fn prefill(model: &mut dyn DeviceDecode, prompt: &[u32]) -> Vec<f32> {
    let mut logits = Vec::new();
    let mut at = model.pos();
    while at < prompt.len() {
        let end = (at + CHUNK).min(prompt.len());
        logits = model
            .prefill(&prompt[at..end], None, end == prompt.len(), None, &[])
            .unwrap();
        at = end;
    }
    logits
}

/// Five greedy tokens after a prefilled prompt: two one-row verifies, then rounds of a verify with
/// wrong drafts and its rollback.
fn decode(model: &mut dyn DeviceDecode) -> Vec<u32> {
    let mut out = vec![model.chosen()];
    for round in 0..4 {
        let last = *out.last().unwrap();
        let at = model.pos();
        let rows = if round < 2 {
            vec![last]
        } else {
            vec![last, 20_001, 20_002]
        };
        out.push(model.verify(&rows, false, &[]).unwrap().chosen[0]);
        model.truncate(at + 1);
        assert_eq!(model.pos(), at + 1);
    }
    out
}

type Run = (Vec<f32>, Vec<u32>);

fn finish(model: &mut dyn DeviceDecode, prompt: &[u32]) -> Run {
    (prefill(model, prompt), decode(model))
}

fn cold(prompt: &[u32]) -> Run {
    finish(&mut single(), prompt)
}

/// The next request of the selected slot, sharing `shared` tokens with it, as the prompt cache
/// sets it up; where it resumed.
fn resume(model: &mut dyn DeviceDecode, shared: usize) -> usize {
    let keep = model.resume_point(shared);
    model.truncate(keep);
    assert_eq!(model.pos(), keep, "resume point of {shared}");
    keep
}

#[test]
fn a_follow_up_resumes_before_the_last_chunk_of_the_prompt_before_it() {
    for len in [5 * CHUNK + 7, 5 * CHUNK + 1, 6 * CHUNK, 5 * CHUNK + 9] {
        let mut model = single();
        let prompt = message(1, len);
        assert_eq!(finish(&mut model, &prompt), cold(&prompt));
        let next = [prompt.clone(), message(2, 40)].concat();
        assert_eq!(resume(&mut model, len), 5 * CHUNK, "{len}");
        assert_eq!(finish(&mut model, &next), cold(&next), "{len}");
        let third = [next.clone(), message(3, 21)].concat();
        assert_eq!(
            resume(&mut model, next.len()),
            (next.len() - 1) / CHUNK * CHUNK
        );
        assert_eq!(finish(&mut model, &third), cold(&third), "{len}");
    }
}

#[test]
fn every_shared_length_gives_a_fresh_prefill() {
    let prompt = message(4, 3 * CHUNK + 5);
    for shared in 0..=prompt.len() + 3 {
        let mut model = single();
        let run = finish(&mut model, &prompt);
        let held = [prompt.clone(), run.1].concat();
        let next = [held[..shared].to_vec(), vec![20_003], message(5, 30)].concat();
        let kept = resume(&mut model, shared);
        assert_eq!(kept, if shared < 3 * CHUNK { 0 } else { 3 * CHUNK });
        assert_eq!(finish(&mut model, &next), cold(&next), "shared {shared}");
    }
}

/// Slots 0 and 1 of one pool; 1 is dirty with another conversation, longer than any other here.
fn pair() -> PlanModel {
    let mut model = open(2, 2 * CONTEXT, &Shared::default());
    model.select(1).unwrap();
    finish(&mut model, &message(77, 9 * CHUNK + 3));
    model.select(0).unwrap();
    model
}

fn save(model: &mut dyn DeviceDecode) -> Snap {
    let at = model.snapshot_point().unwrap();
    let snap = model.export(0, at).unwrap();
    assert_eq!(
        model.snapshot_bytes(0, at),
        Some(snap.bytes() - regs(&snap))
    );
    snap
}

/// Bytes of the kept registers in `snap`, which the device does not count ahead.
fn regs(snap: &Snap) -> usize {
    snap.sections.last().unwrap().len()
}

#[test]
fn a_snapshot_resumes_on_another_slot_at_every_chunk() {
    for len in (1..=5 * CHUNK).chain([5 * CHUNK + 1, 7 * CHUNK + 2]) {
        let mut model = pair();
        let prompt = message(6, len);
        prefill(&mut model, &prompt);
        let at = model.snapshot_point().unwrap();
        assert_eq!(at, len / CHUNK * CHUNK, "{len}");
        if at == 0 {
            continue;
        }
        let snap = save(&mut model);
        model.select(1).unwrap();
        model.import(&snap, at).unwrap();
        assert_eq!(model.pos(), at);
        assert_eq!(model.export(0, at).unwrap(), snap, "{len}");
        let next = [prompt[..at].to_vec(), message(7, 35)].concat();
        assert_eq!(finish(&mut model, &next), cold(&next), "{len}");
    }
}

#[test]
fn a_snapshot_taken_after_decoding_is_the_checkpoint() {
    let mut model = pair();
    let prompt = message(8, 4 * CHUNK + 6);
    finish(&mut model, &prompt);
    let last = model.chosen();
    let at = model.pos();
    model.verify(&[last, 1, 2, 3], false, &[]).unwrap();
    model.truncate(at + 2);
    let snap = save(&mut model);
    assert_eq!(snap.hi, 4 * CHUNK);
    model.select(1).unwrap();
    model.import(&snap, snap.hi).unwrap();
    let next = [prompt, message(9, 50)].concat();
    assert_eq!(finish(&mut model, &next), cold(&next));
}

/// A request whose last drafts were refused leaves its slot and goes on elsewhere: the rollback
/// happens there.
#[test]
fn a_pending_rollback_goes_along() {
    let prompt = message(12, 4 * CHUNK + 6);
    let wanted = cold(&prompt).1;
    for right in 0..3 {
        let mut model = pair();
        prefill(&mut model, &prompt);
        let mut rows = wanted[..=right].to_vec();
        rows.extend([20_001, 20_002]);
        let at = model.pos();
        let verified = model.verify(&rows, true, &[]).unwrap();
        model.truncate(at + right + 1);
        let hi = model.pos();
        let snap = model.export(0, hi).unwrap();
        assert_eq!(
            model.snapshot_bytes(0, hi),
            Some(snap.bytes() - regs(&snap))
        );
        let mut cut = snap.clone();
        cut.sections.pop();
        cut.meta.pop();
        model.select(1).unwrap();
        assert!(model.import(&cut, hi).is_err(), "no register says so");
        model.import(&snap, hi).unwrap();
        assert_eq!(model.export(0, hi).unwrap(), snap, "still pending");
        let next = verified.chosen[right];
        let there = model.stretch(next, 6, &[]).unwrap();
        let after = model.export(0, hi + 6).unwrap();
        model.select(0).unwrap();
        let here = model.stretch(next, 6, &[]).unwrap();
        assert_eq!(there, here, "{right} right drafts");
        assert_eq!(model.export(0, hi + 6).unwrap(), after);
    }
}

#[test]
fn a_refused_snapshot_changes_nothing() {
    let mut model = pair();
    let prompt = message(10, 4 * CHUNK + 6);
    prefill(&mut model, &prompt);
    let good = save(&mut model);
    let before = model.export(0, model.pos()).unwrap();
    let change = |f: &dyn Fn(&mut Snap)| {
        let mut bad = good.clone();
        f(&mut bad);
        bad
    };
    let hist = good.sections.len() - 2;
    let bad = [
        change(&|s| s.lo = CHUNK),
        change(&|s| s.hi -= CHUNK),
        change(&|s| s.meta[0] = 9),
        change(&|s| s.meta[2] = CHUNK as u64 / 2),
        change(&|s| s.meta[3] = u64::MAX),
        change(&|s| s.meta.truncate(1)),
        change(&|s| drop(s.sections.pop())),
        change(&|s| drop(s.sections.remove(0))),
        change(&|s| s.sections[0].truncate(8)),
        change(&|s| s.sections[hist].truncate(4)),
        change(&|s| s.sections[hist].truncate(5)),
        change(&|s| s.sections[hist + 1].truncate(3)),
    ];
    for (i, snap) in bad.iter().enumerate() {
        assert!(model.import(snap, good.hi).is_err(), "snapshot {i}");
        assert!(model.import(&good, good.hi - RATIO).is_err());
        assert_eq!(
            model.export(0, model.pos()).unwrap(),
            before,
            "snapshot {i}"
        );
    }
    assert_eq!(decode(&mut model), cold(&prompt).1);
}

#[test]
fn a_failed_call_goes_back_to_a_whole_state() {
    let control = Shared::default();
    for (len, ran) in [(3 * CHUNK + 5, 0), (3 * CHUNK + 5, 2), (CHUNK - 3, 1)] {
        let mut model = open(1, 0, &control);
        let prompt = message(11, len);
        let mut out = Vec::new();
        if ran == 0 {
            prefill(&mut model, &prompt[..2 * CHUNK]);
            control.lock().unwrap().fail_next = true;
            let rest = &prompt[2 * CHUNK..3 * CHUNK];
            assert!(model.prefill(rest, None, false, None, &[]).is_err());
        } else {
            prefill(&mut model, &prompt);
            out.push(model.chosen());
            control.lock().unwrap().fail_next = true;
            assert!(model.verify(&[out[0], 5, 6], false, &[]).is_err());
        }
        let at = model.pos();
        assert!(at <= prompt.len() && at.is_multiple_of(CHUNK), "{at}");
        assert_eq!(resume(&mut model, at), at);
        assert_eq!(finish(&mut model, &prompt), cold(&prompt), "{len} {ran}");
    }
}

#[test]
fn a_full_pool_drops_the_idle_sequence_that_ran_first() {
    let control = Shared::default();
    let mut model = open(4, 256, &control);
    let prompts: Vec<Vec<u32>> = (0..3).map(|s| message(20 + s, 3 * CHUNK + 4)).collect();
    for (slot, prompt) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        finish(&mut model, prompt);
    }
    model.set_idle(1, true);
    model.set_idle(2, true);
    model.select(3).unwrap();
    let long = message(30, 128);
    assert_eq!(finish(&mut model, &long), cold(&long));
    assert_eq!(model.resume_counters().dropped, 1);
    for (slot, prompt) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        assert_eq!(model.pos() == 0, slot == 1, "slot {slot}");
        if slot != 1 {
            let next = [prompt.clone(), vec![9]].concat();
            assert_eq!(resume(&mut model, prompt.len()), 3 * CHUNK);
            assert_eq!(prefill(&mut model, &next), cold(&next).0, "slot {slot}");
        }
    }
    model.select(3).unwrap();
    let pos = model.pos();
    model.set_idle(2, false);
    let more = [long, message(31, 100)].concat();
    let refused = more[pos..]
        .chunks(CHUNK)
        .any(|c| model.prefill(c, None, false, None, &[]).is_err());
    assert!(refused);
    assert_eq!(model.resume_counters().dropped, 1);
    model.select(2).unwrap();
    assert!(model.pos() > 0);
}

#[test]
fn without_the_exact_rule_the_live_end_is_a_resume_point() {
    let mut model = single();
    model.set_exact_resume(false);
    let prompt = message(12, 2 * CHUNK + 5);
    prefill(&mut model, &prompt);
    assert_eq!(model.resume_point(prompt.len()), prompt.len());
    assert_eq!(model.resume_point(prompt.len() - 1), 2 * CHUNK);
    model.set_exact_resume(true);
    assert_eq!(model.resume_point(prompt.len()), 2 * CHUNK);
}

/// An answer whose last call held four right tokens and ended behind the first `kept` of them, or, with
/// `alone`, the same answer in calls of one row. The positions it ends at.
fn answered(model: &mut PlanModel, prompt: &[u32], kept: usize, alone: bool) -> Vec<u32> {
    let mut reference = single();
    prefill(&mut reference, prompt);
    let mut text = [prompt, &[reference.chosen()]].concat();
    for _ in 0..4 {
        let last = *text.last().unwrap();
        text.push(reference.verify(&[last], false, &[]).unwrap().chosen[0]);
    }
    prefill(model, prompt);
    let end = prompt.len() + kept;
    if alone {
        for at in prompt.len()..end {
            model.verify(&text[at..=at], false, &[]).unwrap();
        }
    } else {
        model
            .verify(&text[prompt.len()..prompt.len() + 4], false, &[])
            .unwrap();
        model.truncate(end);
    }
    text.truncate(end);
    text
}

#[test]
fn without_the_exact_rule_an_answer_with_drafts_is_a_resume_point_too() {
    for slots in [1, 3] {
        for kept in 1..=4 {
            let run = |alone: bool, copied: bool| -> Vec<Run> {
                let mut model = open(slots, slots * CONTEXT, &Shared::default());
                model.set_exact_resume(false);
                let mut texts = Vec::new();
                for slot in 0..slots {
                    model.select(slot).unwrap();
                    let prompt = message(40 + slot as u32, 2 * CHUNK + 5 + slot);
                    texts.push(answered(&mut model, &prompt, kept, alone));
                }
                let mut out = Vec::new();
                for (slot, text) in texts.iter().enumerate() {
                    model.select(slot).unwrap();
                    let next = [text.clone(), message(60 + slot as u32, CHUNK + 3)].concat();
                    if copied {
                        assert_eq!(model.snapshot_point(), Some(text.len()));
                        let copy = model.export(0, text.len()).unwrap();
                        model.truncate(0);
                        model.import(&copy, text.len()).unwrap();
                    }
                    assert_eq!(resume(&mut model, text.len()), text.len());
                    out.push(finish(&mut model, &next));
                }
                out
            };
            let expected = run(true, false);
            assert_eq!(run(false, false), expected, "{slots} slots, {kept} kept");
            assert_eq!(
                run(false, true),
                expected,
                "{slots} slots, {kept} kept, copied"
            );
        }
    }
}

/// The kernels of a real hybrid model say what their fixed bytes are: a snapshot leaves out the
/// index rows past its end, the slack and the verify snapshots.
#[test]
fn a_snapshot_holds_only_what_was_written() {
    let row = m3::row("q4-t8");
    let context = 1 << 20;
    let opts = Opts {
        n_ctx: context,
        ubatch: 512,
        mtp: true,
        drafter: Drafter::Ngram,
        draft_max: Some(7),
        ..Opts::default()
    };
    let model = PlanModel::load(row.r.clone(), row.src.clone(), opts).unwrap();
    let seq = model.seq();
    assert!(seq.recurrent());
    let fixed: u64 = seq.parts().iter().map(|p| p.3).sum();
    let per_position: u64 = seq.parts().iter().map(|p| p.2).sum();
    let states = seq.state_bytes();
    let at = |hi: usize| seq.snapshot_bytes(0, hi);
    eprintln!("fixed {fixed}, states {states}, per position {per_position}");
    assert!(states > 0 && 4 * states < fixed);
    assert_eq!(at(0), states);
    let pooled = at(4096) - states - 4096 * per_position;
    assert!(pooled > 0 && pooled <= 4096 * per_position);
    assert_eq!(at(8192) - states, 2 * (at(4096) - states));
    let row = m3::row("ds-t4");
    let opts = Opts {
        n_ctx: row.max_ctx,
        ubatch: row.max_t,
        ..Opts::default()
    };
    let positional = PlanModel::load(row.r.clone(), row.src.clone(), opts).unwrap();
    assert!(!positional.seq().recurrent());
    assert_eq!(positional.seq().state_bytes(), 0);
    assert_eq!(Tail::default(), Tail::State);
}

/// Two running conversations whose next rows both need a new block of a full pool, beside an idle
/// one that can be dropped: the shared call gives each the tokens it gives alone.
#[test]
fn a_shared_call_that_grows_two_regions_gives_each_its_solo_tokens() {
    use konyok_graph::VerifyCall;
    let block = 4 * CHUNK;
    let control = Shared::default();
    control.lock().unwrap().binds_whole_parts = true;
    let row = m3::row("q4-t8");
    let context = CONTEXT;
    let opts = Opts {
        n_ctx: context,
        ubatch: CHUNK,
        mtp: true,
        drafter: Drafter::Ngram,
        draft_max: Some(7),
        ..Opts::default()
    };
    let mut model = PlanModel::load(row.r.clone(), row.src.clone(), opts).unwrap();
    model.with_slots(3, 4 * block, block).unwrap();
    let mut model = twin::on_twin(model, &control);
    let prompts: Vec<Vec<u32>> = (40..43).map(|seed| message(seed, block)).collect();
    let mut last = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        prefill(&mut model, prompt);
        last.push([model.chosen()]);
    }
    model.set_idle(2, true);
    let greedy: &[f32] = &[];
    let calls: Vec<VerifyCall<'_>> = last[..2]
        .iter()
        .enumerate()
        .map(|(slot, tokens)| VerifyCall {
            slot,
            toks: tokens,
            drafts: false,
            uni: greedy,
            fast: false,
            logits: false,
        })
        .collect();
    let got: Vec<u32> = model
        .verify_many(&calls)
        .unwrap()
        .iter()
        .map(|v| v.chosen[0])
        .collect();
    let want: Vec<u32> = (0..2)
        .map(|slot| {
            let mut alone = single();
            prefill(&mut alone, &prompts[slot]);
            alone.verify(&last[slot], false, &[]).unwrap().chosen[0]
        })
        .collect();
    assert_eq!(got, want);
}
