// SPDX-License-Identifier: Apache-2.0

//! The Metal plan executor ([`PlanModel::open_metal`]) on truncated real checkpoints (the first
//! layers of a release GGUF), one greedy run compared with itself three ways: a second model
//! gives the same tokens and drafts, a rollback into the last call leaves no trace, and the slots
//! of one model give the tokens of their solo runs: any number of them, joining and leaving while
//! others decode, steps encoded ahead or not.
//!
//! The checkpoints are read from `KONYOK_M3_TRUNC`; the tests are ignored
//! without `--ignored`, and an absent file fails. Accept: `cargo gpu -p konyok-exec --test
//! plan_solo_real -- --ignored --nocapture`.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "common/real.rs"]
mod real;

use konyok_exec::plan::run::PlanModel;
use konyok_graph::{BAN_MAX, DeviceDecode, DeviceSampling, DraftSrc, NO_BAN, Verified, VerifyCall};
use real::{checkpoint, open_pooled};
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::time::Instant;

const DECODE_STEPS: usize = 12;
const PREFILL_ROWS: usize = 64;
const CONTEXT: usize = 1024;
/// Prompt lengths of the slots: below, above and across one prefill call.
const PROMPT_LENGTHS: [usize; 3] = [17, 90, 40];

fn open(id: &str, path: &Path, slots: usize) -> PlanModel {
    open_with(id, path, slots, PREFILL_ROWS)
}

fn open_with(id: &str, path: &Path, slots: usize, prefill_rows: usize) -> PlanModel {
    open_sized(id, path, slots, prefill_rows, CONTEXT)
}

fn open_sized(
    id: &str,
    path: &Path,
    slots: usize,
    prefill_rows: usize,
    context: usize,
) -> PlanModel {
    open_pooled(id, path, (slots, slots * context), (context, prefill_rows))
}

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

/// Prefill `tokens` on the selected slot; the chosen token. The logits must be finite: a run of
/// NaN picks token 0 forever and would pass every comparison below. The token the device chose must
/// be their argmax.
fn prefill(model: &mut dyn DeviceDecode, tokens: &[u32]) -> u32 {
    let rows = model.chunk();
    let calls = tokens.len().div_ceil(rows);
    let mut logits = Vec::new();
    for (i, chunk) in tokens.chunks(rows).enumerate() {
        if let Some(&next) = tokens.get((i + 1) * rows) {
            model.prefill_next(next);
        }
        logits = model
            .prefill(chunk, None, i + 1 == calls, None, &[])
            .unwrap();
    }
    assert!(!logits.is_empty(), "no logits after the prompt");
    assert!(logits.iter().all(|x| x.is_finite()), "logits not finite");
    let best = (0..logits.len())
        .rev()
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
    assert_eq!(Some(model.chosen() as usize), best, "chosen token");
    model.chosen()
}

/// The greedy run of `tokens` alone. `detour`: every step verifies two wrong tokens too and rolls
/// back over them.
fn solo(model: &mut dyn DeviceDecode, tokens: &[u32], detour: bool) -> Vec<u32> {
    let mut out = vec![prefill(model, tokens)];
    for _ in 0..DECODE_STEPS {
        let last = *out.last().unwrap();
        let at = model.pos();
        let chosen = if detour {
            let got = model.verify(&[last, 11, 12], false, &[]).unwrap();
            model.truncate(at + 1);
            assert_eq!(model.pos(), at + 1, "rollback into the last call");
            got.chosen[0]
        } else {
            model.verify(&[last], false, &[]).unwrap().chosen[0]
        };
        out.push(chosen);
    }
    out
}

fn drafts(model: &mut dyn DeviceDecode, after: &[u32]) -> Vec<u32> {
    let last = *after.last().unwrap();
    model.draft(DraftSrc::Mtp, last, 3).unwrap().0
}

fn repeats(id: &str, file: &str, head: bool) {
    let path = checkpoint(file);
    let tokens = prompt(1, PROMPT_LENGTHS[1]);
    let run = || {
        let mut model = open(id, &path, 1);
        let out = solo(&mut model, &tokens, false);
        let drafted = head.then(|| drafts(&mut model, &out));
        (out, drafted)
    };
    let first = run();
    eprintln!("{file}: {first:?}");
    assert_eq!(first, run(), "{file}: two solo runs differ");
}

fn rolls_back(id: &str, file: &str) {
    let path = checkpoint(file);
    let tokens = prompt(2, PROMPT_LENGTHS[2]);
    let straight = solo(&mut open(id, &path, 1), &tokens, false);
    let mut model = open(id, &path, 1);
    prefill(&mut model, &tokens);
    let chosen = model.verify(&straight[..4], false, &[]).unwrap().chosen;
    assert_eq!(chosen, straight[1..5], "{file}: one token per verified row");
    let detour = solo(&mut open(id, &path, 1), &tokens, true);
    assert_eq!(straight, detour, "{file}: a rollback changed the run");
}

/// A prompt that shares `keep` tokens with the prefill call its slot ran last gives what it gives
/// after nothing: below, at and above the rows whose recurrent state is saved. The slot verified
/// eight rows before, so those saved states are another request's.
fn rewinds_into_a_prefill(id: &str, file: &str) {
    let path = checkpoint(file);
    let mut model = open(id, &path, 2);
    model.select(1).unwrap();
    let chunk = prompt(4, PREFILL_ROWS);
    for keep in [1, 3, 7, 8, 9, 27, 63] {
        let mut next = chunk[..keep].to_vec();
        next.extend(prompt(100 + keep as u32, PROMPT_LENGTHS[0]));
        model.truncate(0);
        let fresh = solo(&mut model, &next, false);
        model.verify(&prompt(5, 8), false, &[]).unwrap();
        model.truncate(0);
        prefill(&mut model, &chunk);
        model.truncate(keep);
        let kept = model.pos();
        let after = solo(&mut model, &next[kept..], false);
        assert_eq!(after, fresh, "{file}: {keep} shared tokens, {kept} kept");
    }
}

/// Prefill calls narrow enough for the row-by-row matmul and wide ones choose the same token.
fn prefill_widths_agree(id: &str, file: &str) {
    let path = checkpoint(file);
    for (seed, len) in (1..).zip(PROMPT_LENGTHS) {
        let tokens = prompt(seed, len);
        let first = |rows| prefill(&mut open_with(id, &path, 1, rows), &tokens);
        assert_eq!(first(8), first(PREFILL_ROWS), "{file}: {len} tokens");
    }
}

/// The greedy runs of `prompts` on the first slots of one model, `steps` calls after the prompts,
/// and the seconds those took.
fn together(model: &mut PlanModel, prompts: &[Vec<u32>], steps: usize) -> (Vec<Vec<u32>>, f64) {
    decode(model, prompts, steps, prompts.len())
}

/// [`together`] with at most `width` slots in a call.
fn decode(
    model: &mut PlanModel,
    prompts: &[Vec<u32>],
    steps: usize,
    width: usize,
) -> (Vec<Vec<u32>>, f64) {
    let greedy: &[f32] = &[];
    let mut got = Vec::new();
    for (slot, tokens) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        model.truncate(0);
        got.push(vec![prefill(model, tokens)]);
    }
    let start = Instant::now();
    for _ in 0..steps {
        let last: Vec<[u32; 1]> = got.iter().map(|run| [*run.last().unwrap()]).collect();
        let calls: Vec<VerifyCall<'_>> = last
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
        let steps = calls
            .chunks(width)
            .flat_map(|calls| model.verify_many(calls).unwrap());
        for (run, step) in got.iter_mut().zip(steps) {
            run.extend(step.chosen);
        }
    }
    (got, start.elapsed().as_secs_f64())
}

fn prompts(count: usize) -> Vec<Vec<u32>> {
    (1..)
        .zip(PROMPT_LENGTHS.into_iter().cycle())
        .take(count)
        .map(|(seed, len)| prompt(seed, len))
        .collect()
}

/// How [`throughput`] decodes its slots.
#[derive(Debug, Clone, Copy)]
enum Calls {
    /// Every slot in one call.
    Shared,
    /// [`Calls::Shared`], the next step encoded while the device runs.
    Ahead,
    /// One call per slot: what a model gives that does not batch.
    Single,
}

/// Tokens per second of slot counts on one loaded model, interleaved: every round runs every arm,
/// starting one arm later than the round before. Arms listed twice show the noise. Prints every
/// round, then the median. Every arm gives the tokens of its slots run one at a time.
fn throughput(id: &str, file: &str) {
    const ROUNDS: usize = 5;
    const STEPS: usize = 32;
    let arms = [
        (1, Calls::Shared),
        (1, Calls::Shared),
        (2, Calls::Shared),
        (2, Calls::Single),
        (4, Calls::Shared),
        (4, Calls::Single),
        (6, Calls::Shared),
        (6, Calls::Single),
        (8, Calls::Shared),
        (8, Calls::Shared),
        (8, Calls::Single),
        (8, Calls::Ahead),
    ];
    let path = checkpoint(file);
    let prompts = prompts(8);
    let mut model = open(id, &path, 8);
    let mut want = Vec::new();
    for tokens in &prompts {
        let (mut alone, _) = together(&mut model, std::slice::from_ref(tokens), STEPS);
        want.append(&mut alone);
    }
    let mut seconds = vec![Vec::new(); arms.len()];
    for round in 0..ROUNDS {
        for turn in 0..arms.len() {
            let arm = (round + turn) % arms.len();
            let (count, calls) = arms[arm];
            model.set_encode_ahead(matches!(calls, Calls::Ahead));
            let width = if matches!(calls, Calls::Single) {
                1
            } else {
                count
            };
            let (got, took) = decode(&mut model, &prompts[..count], STEPS, width);
            assert_eq!(got, want[..count], "{file}: {count} slots, {calls:?}");
            seconds[arm].push(took);
        }
    }
    for ((count, calls), mut took) in arms.into_iter().zip(seconds) {
        let rate = |seconds: f64| (count * STEPS) as f64 / seconds;
        let rounds: Vec<f64> = took.iter().map(|&seconds| rate(seconds).round()).collect();
        took.sort_by(f64::total_cmp);
        let median = rate(took[ROUNDS / 2]);
        let stream = median / count as f64;
        eprintln!(
            "{file}: {count} slots, {calls:?}: {rounds:?}, median {median:.1} tokens/s, \
             {stream:.1} per slot"
        );
    }
}

/// Every slot count of `counts` gives the solo tokens, with and without encode-ahead.
fn slots_match(id: &str, file: &str, counts: &[usize]) {
    let path = checkpoint(file);
    let prompts = prompts(counts.iter().copied().max().unwrap());
    let mut alone = open(id, &path, 1);
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|tokens| {
            alone.truncate(0);
            solo(&mut alone, tokens, false)
        })
        .collect();
    drop(alone);
    for &count in counts {
        for ahead in [false, true] {
            let mut pooled = open(id, &path, count);
            pooled.set_encode_ahead(ahead);
            let (got, _) = together(&mut pooled, &prompts[..count], DECODE_STEPS);
            assert_eq!(got, want[..count], "{file}: {count} slots, ahead {ahead}");
            let held = pooled.holds_step();
            assert!(ahead || !held, "{file}: a step held with encode-ahead off");
            eprintln!("{file}: {count} slots, encode-ahead {ahead}: next step held {held}");
        }
    }
}

/// Every number of slots in use, one to all eight of one model, gives the solo tokens.
fn slots_in_use_match(id: &str, file: &str) {
    let path = checkpoint(file);
    let prompts = prompts(8);
    let mut alone = open(id, &path, 1);
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|tokens| {
            alone.truncate(0);
            solo(&mut alone, tokens, false)
        })
        .collect();
    drop(alone);
    let mut pooled = open(id, &path, prompts.len());
    for ahead in [false, true] {
        pooled.set_encode_ahead(ahead);
        for count in 1..=prompts.len() {
            let (got, _) = together(&mut pooled, &prompts[..count], DECODE_STEPS);
            assert_eq!(got, want[..count], "{file}: {count} slots, ahead {ahead}");
        }
    }
}

/// A request of [`slots_join_and_leave`]: it waits for a slot from round `start` on and leaves
/// after `steps` tokens past its first. `detour` as in [`solo`].
#[derive(Debug, Clone, Copy)]
struct Request {
    prompt: usize,
    steps: usize,
    start: usize,
    detour: bool,
}

const fn request(prompt: usize, steps: usize, start: usize) -> Request {
    Request {
        prompt,
        steps,
        start,
        detour: false,
    }
}

/// More requests than slots. Prompts of one token, over several prefill calls, up to a split
/// attention and across the indexer's selection (2048 positions) while they decode.
const REQUESTS: [Request; 12] = [
    request(2040, 24, 0),
    request(17, 30, 0),
    request(90, 36, 0),
    request(250, 22, 1),
    Request {
        detour: true,
        ..request(40, 16, 2)
    },
    request(1, 28, 3),
    request(500, 20, 4),
    request(64, 26, 5),
    request(130, 16, 6),
    request(5, 14, 12),
    Request {
        detour: true,
        ..request(300, 10, 18)
    },
    request(63, 12, 24),
];

/// Runs `requests` as the scheduler does (`konyok_cache::dstep`): each round admits into the free
/// slots, decodes every slot past its prompt in one [`DeviceDecode::verify_many`], in another
/// order each round, then prefills one chunk of one slot. The runs, and the most slots of a round.
fn serve(model: &mut PlanModel, requests: &[(Request, Vec<u32>)]) -> (Vec<Vec<u32>>, usize) {
    let greedy: &[f32] = &[];
    let mut waiting: VecDeque<usize> = (0..requests.len()).collect();
    let mut slots: Vec<Option<(usize, usize)>> = vec![None; model.slots()];
    let mut runs = vec![Vec::new(); requests.len()];
    let (mut round, mut widest, mut prefilled) = (0, 0, 0);
    while !waiting.is_empty() || slots.iter().any(Option::is_some) {
        for (slot, held) in slots.iter_mut().enumerate() {
            let due = waiting
                .front()
                .is_some_and(|&next| requests[next].0.start <= round);
            if held.is_none() && due {
                model.select(slot).unwrap();
                model.truncate(0);
                *held = waiting.pop_front().map(|next| (next, 0));
            }
        }
        let mut rows: Vec<(usize, usize, usize, Vec<u32>)> = Vec::new();
        for (slot, held) in slots.iter().enumerate() {
            let Some((which, _)) = held.filter(|&(which, ran)| ran == requests[which].1.len())
            else {
                continue;
            };
            model.select(slot).unwrap();
            let mut tokens = vec![*runs[which].last().unwrap()];
            if requests[which].0.detour {
                tokens.extend([11, 12]);
            }
            rows.push((slot, which, model.pos(), tokens));
        }
        widest = widest.max(rows.len());
        let first = round % rows.len().max(1);
        rows.rotate_left(first);
        let calls: Vec<VerifyCall<'_>> = rows
            .iter()
            .map(|(slot, _, _, tokens)| VerifyCall {
                slot: *slot,
                toks: tokens,
                drafts: false,
                uni: greedy,
                fast: false,
                logits: false,
            })
            .collect();
        for ((slot, which, at, _), step) in rows.iter().zip(model.verify_many(&calls).unwrap()) {
            if requests[*which].0.detour {
                model.select(*slot).unwrap();
                model.truncate(at + 1);
                assert_eq!(model.pos(), at + 1, "rollback into the last call");
            }
            runs[*which].push(step.chosen[0]);
            if runs[*which].len() > requests[*which].0.steps {
                slots[*slot] = None;
            }
        }
        let next = (1..=slots.len())
            .map(|step| (prefilled + step) % slots.len())
            .find_map(|slot| {
                let (which, ran) = slots[slot]?;
                (ran < requests[which].1.len()).then_some((slot, which, ran))
            });
        if let Some((slot, which, ran)) = next {
            let prompt = &requests[which].1;
            let end = prompt.len().min(ran + model.chunk());
            let last = end == prompt.len();
            model.select(slot).unwrap();
            model
                .prefill(&prompt[ran..end], None, last, None, greedy)
                .unwrap();
            if last {
                runs[which].push(model.chosen());
            }
            slots[slot] = Some((which, end));
            prefilled = slot;
        }
        round += 1;
    }
    (runs, widest)
}

/// Requests that join and leave the slots of one model while others decode give the tokens of
/// their solo runs.
fn slots_join_and_leave(id: &str, file: &str) {
    const SLOTS: usize = 8;
    const LONG_CONTEXT: usize = 2304;
    const WIDE_PREFILL: usize = 512;
    let path = checkpoint(file);
    let requests: Vec<(Request, Vec<u32>)> = (1..)
        .zip(REQUESTS)
        .map(|(seed, request)| (request, prompt(seed, request.prompt)))
        .collect();
    let mut alone = open_sized(id, &path, 1, WIDE_PREFILL, LONG_CONTEXT);
    let want: Vec<Vec<u32>> = requests
        .iter()
        .map(|(request, tokens)| {
            let (mut run, _) = together(&mut alone, std::slice::from_ref(tokens), request.steps);
            run.remove(0)
        })
        .collect();
    drop(alone);
    let mut pooled = open_sized(id, &path, SLOTS, WIDE_PREFILL, LONG_CONTEXT);
    for ahead in [false, true] {
        pooled.set_encode_ahead(ahead);
        let (got, widest) = serve(&mut pooled, &requests);
        assert_eq!(widest, SLOTS, "{file}: every slot decodes in some round");
        for (which, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(got, want, "{file}: {:?}, ahead {ahead}", REQUESTS[which]);
        }
    }
}

const TRACE: &str = "KONYOK_DISPATCH_TRACE";

/// The launches of one decode step of `count` slots at one position, by kernel, from the trace
/// this process writes to `trace`.
fn step_launches(model: &mut PlanModel, count: usize, trace: &Path) -> BTreeMap<String, usize> {
    let prompts: Vec<Vec<u32>> = (1..)
        .take(count)
        .map(|seed| prompt(seed, PROMPT_LENGTHS[0]))
        .collect();
    let greedy: &[f32] = &[];
    let lines = || std::fs::read_to_string(trace).unwrap();
    let (runs, _) = together(model, &prompts, 1);
    let before = lines().len();
    let last: Vec<[u32; 1]> = runs.iter().map(|run| [*run.last().unwrap()]).collect();
    let calls: Vec<VerifyCall<'_>> = last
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
    model.verify_many(&calls).unwrap();
    let mut launches = BTreeMap::new();
    for line in lines()[before..].lines() {
        let name = line.split('"').nth(3).unwrap().to_string();
        *launches.entry(name).or_default() += 1;
    }
    launches
}

/// A decode step launches the same kernels as often for two slots as for eight: nothing runs once
/// per slot. The trace is a process's, so the test `name` runs itself again with one.
fn slots_share_launches(name: &str, id: &str, file: &str) {
    let path = checkpoint(file);
    let Some(trace) = std::env::var_os(TRACE) else {
        let trace = std::env::temp_dir().join(format!("{name}-{}.jsonl", std::process::id()));
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", name, "--nocapture"])
            .env(TRACE, &trace)
            .status()
            .unwrap();
        std::fs::remove_file(&trace).unwrap();
        assert!(status.success(), "{name} with {TRACE}");
        return;
    };
    let mut model = open(id, &path, 8);
    let [one, two, eight] =
        [1, 2, 8].map(|count| step_launches(&mut model, count, Path::new(&trace)));
    eprintln!("{file}: launches of a step of 1 slot {one:?}, of 8 {eight:?}");
    assert!(!two.is_empty(), "no launch in the trace");
    assert_eq!(two, eight, "{file}: launches of 2 and of 8 slots");
}

/// The last logits of `tokens` prefilled from the sequence's position on, as bits.
fn logits(model: &mut dyn DeviceDecode, tokens: &[u32]) -> Vec<u32> {
    let rows = model.chunk();
    let mut out = Vec::new();
    let mut at = model.pos();
    while at < tokens.len() {
        let end = (at + rows).min(tokens.len());
        out = model
            .prefill(&tokens[at..end], None, end == tokens.len(), None, &[])
            .unwrap();
        at = end;
    }
    assert!(out.iter().all(|x| x.is_finite()), "logits not finite");
    out.iter().map(|x| x.to_bits()).collect()
}

/// The next turn of a conversation starts where its last prompt's last whole prefill call began,
/// on its own slot and on another one that ran something else before and was cancelled inside a
/// prompt of `other` tokens, and gives the logits and tokens of a fresh prefill bit for bit. The
/// first prompt is `calls` prefill calls and a part of one.
fn follow_up_matches_a_fresh_prefill(
    id: &str,
    file: &str,
    (context, rows): (usize, usize),
    (calls, other): (usize, usize),
) {
    let path = checkpoint(file);
    let open = |slots| open_sized(id, &path, slots, rows, context);
    let first = prompt(5, calls * rows + 21);
    let next = [first.clone(), prompt(6, 90)].concat();
    let decode = |model: &mut dyn DeviceDecode| -> Vec<u32> {
        let mut out = vec![model.chosen()];
        for _ in 0..DECODE_STEPS {
            let last = *out.last().unwrap();
            out.push(model.verify(&[last], false, &[]).unwrap().chosen[0]);
        }
        out
    };
    let want = {
        let mut fresh = open(1);
        (logits(&mut fresh, &next), decode(&mut fresh))
    };
    let mut pooled = open(2);
    let model: &mut dyn DeviceDecode = &mut pooled;
    model.select(1).unwrap();
    solo(model, &prompt(7, 300), true);
    model.truncate(0);
    for chunk in prompt(8, other).chunks_exact(rows) {
        model.prefill(chunk, None, false, None, &[]).unwrap();
    }
    model.select(0).unwrap();
    solo(model, &first, true);
    let point = model.snapshot_point().unwrap();
    assert_eq!(point, calls * rows, "{file}: snapshot point");
    let snap = model.export(0, point).unwrap();
    for slot in [0, 1] {
        model.select(slot).unwrap();
        if slot == 0 {
            model.truncate(model.resume_point(first.len()));
        } else {
            model.import(&snap, point).unwrap();
        }
        assert_eq!(model.pos(), point, "{file}: slot {slot} resumes");
        let got = (logits(model, &next), decode(model));
        assert!(got.0 == want.0, "{file}: slot {slot}: logits differ");
        assert_eq!(got.1, want.1, "{file}: slot {slot}: tokens differ");
    }
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_follow_up_matches_a_fresh_prefill() {
    follow_up_matches_a_fresh_prefill(
        "qwen4exp",
        "qwen4-t8.gguf",
        (CONTEXT, PREFILL_ROWS),
        (3, 400),
    );
}

/// The snapshot, the rows after it and the cancelled prompt lie past the length where the index
/// selects blocks; the cancelled prompt leaves rows behind the snapshot's position.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_follow_up_past_the_index_selection_matches_a_fresh_prefill() {
    follow_up_matches_a_fresh_prefill("qwen4exp", "qwen4-t8.gguf", (8192, 512), (5, 6000));
}

/// A request cancelled inside a prompt past the length where the index selects blocks, then another
/// one in its slot, leave the tokens of a neighbour past that length alone.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_cancelled_prompt_past_the_index_selection_changes_no_other_slot() {
    let (context, rows) = (8192, 512);
    let path = checkpoint("qwen4-t8.gguf");
    let tokens = prompt(1, 5 * rows + 77);
    let step = |model: &mut dyn DeviceDecode, run: &mut Vec<u32>| {
        let last = *run.last().unwrap();
        run.push(model.verify(&[last], false, &[]).unwrap().chosen[0]);
    };
    let want = solo(
        &mut open_sized("qwen4exp", &path, 1, rows, context),
        &tokens,
        false,
    );
    let mut pooled = open_sized("qwen4exp", &path, 2, rows, context);
    let model: &mut dyn DeviceDecode = &mut pooled;
    let mut run = vec![prefill(model, &tokens)];
    for chunk in prompt(8, 12 * rows).chunks_exact(rows).take(7) {
        model.select(1).unwrap();
        model.prefill(chunk, None, false, None, &[]).unwrap();
        model.select(0).unwrap();
        step(model, &mut run);
    }
    model.select(1).unwrap();
    model.truncate(0);
    prefill(model, &prompt(9, 90));
    model.select(0).unwrap();
    while run.len() < want.len() {
        step(model, &mut run);
    }
    assert_eq!(run, want);
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn hyper_connection_model_follow_up_matches_a_fresh_prefill() {
    follow_up_matches_a_fresh_prefill("hy_v4", "hy4-l3.gguf", (CONTEXT, PREFILL_ROWS), (3, 400));
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_repeats() {
    repeats("qwen4exp", "qwen4-t8.gguf", true);
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_rolls_back() {
    rolls_back("qwen4exp", "qwen4-t8.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_rewinds_into_a_prefill() {
    rewinds_into_a_prefill("qwen4exp", "qwen4-t8.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_slots_match_solo() {
    slots_match("qwen4exp", "qwen4-t8.gguf", &[2, 4, 6, 8]);
}

/// Calls of more than eight rows: whole groups of eight and a rest of one, four and seven.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_wide_calls_match_solo() {
    slots_match("qwen4exp", "qwen4-t8.gguf", &[9, 12, 16, 31, 32]);
}

/// The same on a second model of the family, of other widths, expert counts and weight formats.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_second_model_wide_calls_match_solo() {
    slots_match("qwen4exp", "qwen38fn-t8.gguf", &[8, 12, 32]);
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_slots_in_use_match_solo() {
    slots_in_use_match("qwen4exp", "qwen4-t8.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_slots_join_and_leave() {
    slots_join_and_leave("qwen4exp", "qwen4-t8.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_slots_share_launches() {
    slots_share_launches(
        "delta_net_model_slots_share_launches",
        "qwen4exp",
        "qwen4-t8.gguf",
    );
}

#[test]
#[ignore = "a measurement: `cargo heavy`, the GPU idle, checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_throughput() {
    throughput("qwen4exp", "qwen4-t8.gguf");
}

#[test]
#[ignore = "a measurement on the whole checkpoint: `cargo heavy`, the GPU idle, checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_full_throughput() {
    throughput("qwen4exp", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn hyper_connection_model_repeats() {
    repeats("hy_v4", "hy4-l3.gguf", false);
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn hyper_connection_model_rolls_back() {
    rolls_back("hy_v4", "hy4-l3.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn hyper_connection_model_slots_match_solo() {
    slots_match("hy_v4", "hy4-l3.gguf", &[3]);
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn hyper_connection_model_slots_join_and_leave() {
    slots_join_and_leave("hy_v4", "hy4-l3.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn engram_model_repeats() {
    repeats("deepseek41", "ds41-l4.gguf", false);
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn engram_model_rolls_back() {
    rolls_back("deepseek41", "ds41-l4.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn engram_model_rewinds_into_a_prefill() {
    rewinds_into_a_prefill("deepseek41", "ds41-l4.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn engram_model_slots_match_solo() {
    slots_match("deepseek41", "ds41-l4.gguf", &[3]);
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn engram_model_slots_join_and_leave() {
    slots_join_and_leave("deepseek41", "ds41-l4.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn engram_model_prefill_width_keeps_the_token() {
    prefill_widths_agree("deepseek41", "ds41-l4.gguf");
}

/// One greedy row on each of `runs`' slots as one shared call.
fn shared_step(model: &mut dyn DeviceDecode, runs: &mut [(usize, Vec<u32>)]) {
    let last: Vec<(usize, [u32; 1])> = runs
        .iter()
        .map(|(slot, run)| (*slot, [*run.last().unwrap()]))
        .collect();
    let greedy: &[f32] = &[];
    let calls: Vec<VerifyCall<'_>> = last
        .iter()
        .map(|(slot, tokens)| VerifyCall {
            slot: *slot,
            toks: tokens,
            drafts: false,
            uni: greedy,
            fast: false,
            logits: false,
        })
        .collect();
    for ((_, run), step) in runs.iter_mut().zip(model.verify_many(&calls).unwrap()) {
        run.extend(step.chosen);
    }
}

/// Two running conversations whose next rows both need a new block of a full pool, beside an idle
/// one that can be dropped: each gives the tokens of its solo run, and the rows it already holds
/// stay as they are.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn a_shared_call_that_grows_two_regions_keeps_both() {
    let (id, file) = ("qwen4exp", "qwen4-t8.gguf");
    let path = checkpoint(file);
    let block = konyok_exec::plan::run::POOL_ALIGN;
    let prompts: Vec<Vec<u32>> = (31..34).map(|seed| prompt(seed, block)).collect();
    let want: Vec<Vec<u32>> = prompts[..2]
        .iter()
        .map(|tokens| solo(&mut open(id, &path, 1), tokens, false))
        .collect();
    let mut pooled = open_pooled(id, &path, (3, 4 * block), (CONTEXT, PREFILL_ROWS));
    let model: &mut dyn DeviceDecode = &mut pooled;
    let mut runs = Vec::new();
    for (slot, tokens) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        runs.push((slot, vec![prefill(model, tokens)]));
    }
    model.set_idle(2, true);
    runs.truncate(2);
    let held = |model: &mut dyn DeviceDecode, slot: usize| {
        model.select(slot).unwrap();
        model.export(0, block - PREFILL_ROWS).unwrap()
    };
    let before: Vec<_> = (0..2).map(|slot| held(model, slot)).collect();
    for _ in 0..DECODE_STEPS {
        shared_step(model, &mut runs);
    }
    for (slot, snap) in before.iter().enumerate() {
        let after = held(model, slot);
        assert!(after == *snap, "slot {slot}: rows it held have changed");
    }
    let got: Vec<Vec<u32>> = runs.into_iter().map(|run| run.1).collect();
    assert_eq!(got, want, "the shared calls differ from the solo runs");
}

/// Follow-ups of prompts that end on, just after and inside a prefill call, past the length where
/// the index selects blocks, decoded on the device or on host logits, beside another slot's rows:
/// the logits and tokens of a fresh prefill, bit for bit.
fn long_follow_ups(id: &str, file: &str, (context, rows): (usize, usize), lengths: &[usize]) {
    let path = checkpoint(file);
    let mut fresh = open_pooled(id, &path, (1, context), (context, rows));
    let mut pooled = open_pooled(id, &path, (2, 2 * context), (context, rows));
    let model: &mut dyn DeviceDecode = &mut pooled;
    model.select(1).unwrap();
    let mut other = vec![prefill(model, &prompt(90, rows + 9))];
    let mut wrong = Vec::new();
    for (case, &len) in lengths.iter().enumerate() {
        for (more, host) in [(1, false), (8, true), (9, false), (rows + 3, true)] {
            let first = prompt(40 + case as u32, len);
            model.select(0).unwrap();
            model.truncate(0);
            prefill(model, &first);
            for _ in 0..3 {
                let last = model.chosen();
                if host {
                    model.prefill(&[last], None, true, None, &[]).unwrap();
                } else {
                    model.verify(&[last, 5, 6], false, &[]).unwrap();
                    model.truncate(model.pos() - 2);
                }
            }
            let next = [first.clone(), prompt(60 + more as u32, more)].concat();
            let at = model.resume_point(len);
            assert!(at > 0 && at.is_multiple_of(rows), "{file}: resumes at {at}");
            model.truncate(at);
            assert_eq!(model.pos(), at);
            let resumed = logits(model, &next);
            let mut runs = vec![(1, std::mem::take(&mut other)), (0, vec![model.chosen()])];
            for _ in 0..DECODE_STEPS {
                shared_step(model, &mut runs);
            }
            other = runs.remove(0).1;
            let cold: &mut dyn DeviceDecode = &mut fresh;
            cold.truncate(0);
            let want = logits(cold, &next);
            let mut run = vec![cold.chosen()];
            for _ in 0..DECODE_STEPS {
                let last = *run.last().unwrap();
                run.push(cold.verify(&[last], false, &[]).unwrap().chosen[0]);
            }
            let same = (resumed == want, runs[0].1 == run);
            eprintln!("{file}: {len} + {more} (host {host}) from {at}: logits, tokens {same:?}");
            if same != (true, true) {
                wrong.push((len, more, host, same));
            }
        }
    }
    let cold: &mut dyn DeviceDecode = &mut fresh;
    cold.truncate(0);
    let mut alone = vec![prefill(cold, &prompt(90, rows + 9))];
    while alone.len() < other.len() {
        let last = *alone.last().unwrap();
        alone.push(cold.verify(&[last], false, &[]).unwrap().chosen[0]);
    }
    assert!(other == alone, "{file}: the neighbour's tokens differ");
    assert!(wrong.is_empty(), "{file}: {wrong:?}");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_follow_ups_past_the_index_selection() {
    let lengths = [1024, 1025, 2048, 2560 + 300, 4096, 4608 + 77];
    long_follow_ups("qwen4exp", "qwen4-t8.gguf", (8192, 512), &lengths);
}

/// A chat that grows over the depth where the attention changes from every key to listed pools.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_follow_ups_over_the_list_depth() {
    let lengths = [24_570, 24_576, 24_577 + 77];
    long_follow_ups("qwen4exp", "qwen4-t8.gguf", (26_624, 512), &lengths);
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn hyper_connection_model_follow_ups_at_long_context() {
    let lengths = [1024, 2048 + 77, 4608 + 77];
    long_follow_ups("hy_v4", "hy4-l3.gguf", (8192, 512), &lengths);
}

/// The head's draft rows past the end of a full region go into the slot's own new block.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn drafts_at_the_end_of_a_region_leave_the_next_slot_alone() {
    let (id, file) = ("qwen4exp", "qwen4-t8.gguf");
    let path = checkpoint(file);
    let block = konyok_exec::plan::run::POOL_ALIGN;
    let mut pooled = open_pooled(id, &path, (2, 4 * block), (CONTEXT, PREFILL_ROWS));
    let model: &mut dyn DeviceDecode = &mut pooled;
    let held = |model: &mut dyn DeviceDecode| {
        model.select(1).unwrap();
        let snap = model.export(0, model.snapshot_point().unwrap()).unwrap();
        model.select(0).unwrap();
        snap
    };
    let last = prefill(model, &prompt(51, block - 1));
    model.select(1).unwrap();
    prefill(model, &prompt(52, block - 1));
    let before = held(model);
    let next = model.verify(&[last], false, &[]).unwrap().chosen[0];
    assert_eq!(model.pos(), block);
    assert_eq!(drafts(model, &[next]).len(), 3);
    assert!(held(model) == before, "the neighbour's rows have changed");
}

/// The rows of a call in the order of the slots.
fn verify_calls<'a>(
    rows: &'a [(usize, Vec<u32>)],
    uniforms: &'a [Vec<f32>],
) -> Vec<VerifyCall<'a>> {
    rows.iter()
        .zip(uniforms)
        .map(|((slot, tokens), draws)| VerifyCall {
            slot: *slot,
            toks: tokens,
            drafts: false,
            uni: draws,
            fast: false,
            logits: false,
        })
        .collect()
}

/// A slot's sampling: greedy, two chains, a greedy pick with banned tokens, a draw with them.
fn sampling_of(slot: usize, banned: &[u32]) -> Option<DeviceSampling> {
    let mut ban = [NO_BAN; BAN_MAX];
    let warm = DeviceSampling {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        ban,
    };
    for (entry, &token) in ban.iter_mut().zip(banned) {
        *entry = token;
    }
    match slot {
        0 | 5 => None,
        1 | 3 => Some(warm),
        2 | 7 => Some(DeviceSampling {
            temperature: 1.3,
            top_k: 200,
            top_p: 1.0,
            min_p: 0.02,
            ..warm
        }),
        4 => Some(DeviceSampling {
            temperature: 0.0,
            ban,
            ..warm
        }),
        _ => Some(DeviceSampling { ban, ..warm }),
    }
}

/// Two draws for `slot` at `step`.
fn draws(slot: usize, step: usize) -> Vec<f32> {
    prompt((slot * 97 + step + 1) as u32, 2)
        .iter()
        .map(|&token| (token % 1000) as f32 / 1000.0)
        .collect()
}

/// `lanes` (slot, prompt, sampling) decoded together, `steps` calls; `seeds` name their draws.
fn sampled(
    model: &mut PlanModel,
    lanes: &[(usize, Vec<u32>, Option<DeviceSampling>)],
    seeds: &[usize],
    steps: usize,
) -> Vec<Vec<u32>> {
    let mut runs = Vec::new();
    for ((slot, tokens, sampling), &seed) in lanes.iter().zip(seeds) {
        model.select(*slot).unwrap();
        model.truncate(0);
        let calls = tokens.len().div_ceil(PREFILL_ROWS);
        for (call, chunk) in tokens.chunks(PREFILL_ROWS).enumerate() {
            let last = call + 1 == calls;
            model
                .prefill(chunk, None, last, *sampling, &draws(seed, 0))
                .unwrap();
        }
        runs.push(vec![model.chosen()]);
    }
    for step in 1..=steps {
        let rows: Vec<(usize, Vec<u32>)> = lanes
            .iter()
            .zip(&runs)
            .map(|(lane, run)| (lane.0, vec![*run.last().unwrap()]))
            .collect();
        let uniforms: Vec<Vec<f32>> = seeds.iter().map(|&seed| draws(seed, step)).collect();
        let got = model.verify_many(&verify_calls(&rows, &uniforms)).unwrap();
        for (run, step) in runs.iter_mut().zip(got) {
            run.extend(step.chosen);
        }
    }
    runs
}

/// The token after `tokens`, prefilled with the sampling of `slot` on the selected sequence.
fn prefill_sampled(model: &mut PlanModel, slot: usize, tokens: &[u32], banned: &[u32]) -> u32 {
    let calls = tokens.len().div_ceil(PREFILL_ROWS);
    for (call, chunk) in tokens.chunks(PREFILL_ROWS).enumerate() {
        let sampling = sampling_of(slot, banned);
        model
            .prefill(chunk, None, call + 1 == calls, sampling, &draws(slot, 0))
            .unwrap();
    }
    model.chosen()
}

/// Whether `slot` asks for its logits at `step`: slot 0 from the start, the other even ones from
/// the middle on, as a tool call does when it opens.
fn asks_logits(slot: usize, step: usize) -> bool {
    slot.is_multiple_of(2) && step > slot
}

/// Slots that ask for their logits ([`asks_logits`]), whatever they sampled with before: in the
/// call of all slots these are the bits of a call of the row alone, and the rows that ask for none
/// choose what they choose alone.
fn logits_rows_match(id: &str, file: &str) {
    const SLOTS: usize = 8;
    let path = checkpoint(file);
    let tokens = prompts(SLOTS);
    let mut shared = open(id, &path, SLOTS);
    let mut alone = open(id, &path, 1);
    let banned = [11, 12];
    let mut last = Vec::new();
    for (slot, tokens) in tokens.iter().enumerate() {
        shared.select(slot).unwrap();
        last.push(prefill_sampled(&mut shared, slot, tokens, &banned));
    }
    let mut fed: Vec<Vec<u32>> = last.iter().map(|&token| vec![token]).collect();
    let mut rows: Vec<Vec<Verified>> = vec![Vec::new(); SLOTS];
    for step in 1..=DECODE_STEPS {
        let row: Vec<(usize, Vec<u32>)> = fed
            .iter()
            .enumerate()
            .map(|(slot, run)| (slot, vec![*run.last().unwrap()]))
            .collect();
        let uniforms: Vec<Vec<f32>> = (0..SLOTS).map(|slot| draws(slot, step)).collect();
        let mut calls = verify_calls(&row, &uniforms);
        for call in &mut calls {
            call.logits = asks_logits(call.slot, step);
        }
        for (slot, got) in shared.verify_many(&calls).unwrap().into_iter().enumerate() {
            fed[slot].push(got.chosen[0]);
            rows[slot].push(got);
        }
    }
    for (slot, tokens) in tokens.iter().enumerate() {
        alone.truncate(0);
        let first = prefill_sampled(&mut alone, slot, tokens, &banned);
        assert_eq!(first, last[slot], "{file}: slot {slot}");
        for (at, got) in rows[slot].iter().enumerate() {
            let token = [fed[slot][at]];
            if asks_logits(slot, at + 1) {
                let want = alone.prefill(&token, None, true, None, &[]).unwrap();
                let same = want
                    .iter()
                    .zip(&got.logits)
                    .all(|(want, got)| want.to_bits() == got.to_bits());
                assert!(same, "{file}: slot {slot}, step {at}: other logits");
                assert_eq!(want.len(), got.logits.len());
            } else {
                let uniforms = draws(slot, at + 1);
                let want = alone.verify(&token, false, &uniforms).unwrap();
                assert_eq!(want.chosen, got.chosen, "{file}: slot {slot}, step {at}");
                assert!(got.logits.is_empty());
            }
        }
    }
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_logits_rows_match_solo() {
    logits_rows_match("qwen4exp", "qwen4-t8.gguf");
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn hyper_connection_model_logits_rows_match_solo() {
    logits_rows_match("hy_v4", "hy4-l3.gguf");
}

/// Slots that sample, pick greedily and ban tokens in one round give the tokens of their solo runs,
/// for every slot count of `counts` (eight at least: a slot of every [`sampling_of`]; the slots past
/// eight have temperatures of their own). `bans`: how many tokens are banned.
fn sampled_slots_match(id: &str, file: &str, counts: &[usize], bans: usize) {
    let path = checkpoint(file);
    let mut alone = open(id, &path, 1);
    let prompts = prompts(counts.iter().copied().max().unwrap());
    let greedy = solo(&mut alone, &prompts[4], false);
    let mut banned = greedy.clone();
    banned.sort_unstable();
    banned.dedup();
    banned.truncate(bans);
    let lanes: Vec<(usize, Vec<u32>, Option<DeviceSampling>)> = prompts
        .iter()
        .enumerate()
        .map(|(slot, tokens)| {
            let mut sampling = sampling_of(slot % 8, &banned);
            if let Some(chain) = sampling.as_mut().filter(|chain| !chain.greedy()) {
                chain.temperature += (slot / 8) as f32 * 0.1;
            }
            (slot, tokens.clone(), sampling)
        })
        .collect();
    let seeds: Vec<usize> = (0..lanes.len()).collect();
    let mut want = Vec::new();
    for (lane, seed) in lanes.iter().zip(&seeds) {
        let only = [(0, lane.1.clone(), lane.2)];
        want.append(&mut sampled(&mut alone, &only, &[*seed], DECODE_STEPS * 2));
    }
    drop(alone);
    for slot in [4, 6] {
        let taken = want[slot].iter().find(|token| banned.contains(token));
        assert_eq!(taken, None, "slot {slot} alone takes a banned token");
    }
    for &count in counts {
        assert!(count >= 8, "{count} slots hold no slot of every sampling");
        let mut pooled = open(id, &path, count);
        for ahead in [false, true] {
            pooled.set_encode_ahead(ahead);
            let got = sampled(
                &mut pooled,
                &lanes[..count],
                &seeds[..count],
                DECODE_STEPS * 2,
            );
            for (slot, (got, want)) in got.iter().zip(&want).enumerate() {
                let sampling = lanes[slot].2;
                assert_eq!(
                    got, want,
                    "{file}: slot {slot} of {count} {sampling:?}, ahead {ahead}"
                );
            }
        }
    }
}

#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_sampled_slots_match_solo() {
    sampled_slots_match("qwen4exp", "qwen4-t8.gguf", &[8], BAN_MAX);
}

/// The family whose head does not ban tokens.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn hyper_connection_model_sampled_slots_match_solo() {
    sampled_slots_match("hy_v4", "hy4-l3.gguf", &[8], 0);
}

/// Slots with up to thirteen sampling chains share calls of more than eight rows.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_wide_sampled_slots_match_solo() {
    sampled_slots_match("qwen4exp", "qwen4-t8.gguf", &[12, 16, 32], BAN_MAX);
}

/// The greedy runs of `prompts` with `count` drafts of the head per row, verified together; the
/// drafts of every round.
fn drafted(
    model: &mut PlanModel,
    prompts: &[Vec<u32>],
    count: usize,
    length: usize,
) -> (Vec<Vec<u32>>, Vec<Vec<Vec<u32>>>) {
    let mut runs = Vec::new();
    for (slot, tokens) in prompts.iter().enumerate() {
        model.select(slot).unwrap();
        model.truncate(0);
        runs.push(vec![prefill(model, tokens)]);
    }
    let mut proposals = vec![Vec::new(); prompts.len()];
    let mut first = true;
    while runs.iter().any(|run| run.len() < length) {
        let mut rows = Vec::new();
        for (slot, run) in runs.iter().enumerate() {
            let last = *run.last().unwrap();
            let mut tokens = vec![last];
            if !first {
                model.select(slot).unwrap();
                let more = model.draft(DraftSrc::Mtp, last, count).unwrap().0;
                proposals[slot].push(more.clone());
                tokens.extend(more);
            }
            rows.push((slot, tokens));
        }
        first = false;
        let uniforms = vec![Vec::new(); rows.len()];
        let got = model.verify_many(&verify_calls(&rows, &uniforms)).unwrap();
        for ((slot, tokens), step) in rows.iter().zip(got) {
            let kept = tokens[1..]
                .iter()
                .zip(&step.chosen)
                .take_while(|(draft, chosen)| draft == chosen)
                .count();
            model.select(*slot).unwrap();
            let end = model.pos() - (tokens.len() - 1 - kept);
            model.truncate(end);
            assert_eq!(model.pos(), end, "rollback into the last call");
            runs[*slot].extend(&step.chosen[..=kept]);
        }
    }
    (runs, proposals)
}

/// Slots that draft with the head and verify in shared calls give the plain greedy tokens, and the
/// drafts of their solo runs.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_drafting_slots_match_solo() {
    const LENGTH: usize = 24;
    let path = checkpoint("qwen4-t8.gguf");
    let prompts = prompts(4);
    let mut alone = open("qwen4exp", &path, 1);
    let plain: Vec<Vec<u32>> = prompts
        .iter()
        .map(|tokens| {
            alone.truncate(0);
            together(&mut alone, std::slice::from_ref(tokens), LENGTH)
                .0
                .remove(0)
        })
        .collect();
    drop(alone);
    for (slots, count) in [(2, 3), (4, 1)] {
        let mut want = Vec::new();
        for (tokens, plain) in prompts[..slots].iter().zip(&plain) {
            let mut fresh = open("qwen4exp", &path, 1);
            let (runs, drafts) = drafted(&mut fresh, std::slice::from_ref(tokens), count, LENGTH);
            assert_eq!(runs[0][..LENGTH], plain[..LENGTH], "alone, {count} drafts");
            want.push(drafts[0].clone());
        }
        let mut pooled = open("qwen4exp", &path, slots);
        let (runs, drafts) = drafted(&mut pooled, &prompts[..slots], count, LENGTH);
        for slot in 0..slots {
            assert_eq!(
                runs[slot][..LENGTH],
                plain[slot][..LENGTH],
                "{slots} slots, {count} drafts, slot {slot}"
            );
            let rounds = drafts[slot].len().min(want[slot].len());
            assert_eq!(
                drafts[slot][..rounds],
                want[slot][..rounds],
                "{slots} slots: the drafts of slot {slot}"
            );
        }
    }
}

/// Requests that say they draft before their prompt: a slot's drafts after the prompt, and after
/// a step shared with the others, are those of its solo run.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_filled_prompts_match_solo() {
    let path = checkpoint("qwen4-t8.gguf");
    let propose = |prompts: &[Vec<u32>]| {
        let mut model = open("qwen4exp", &path, prompts.len());
        let mut rows = Vec::new();
        let mut proposals = Vec::new();
        for (slot, tokens) in prompts.iter().enumerate() {
            model.select(slot).unwrap();
            model.will_draft(true);
            let last = prefill(&mut model, tokens);
            proposals.push(vec![model.draft(DraftSrc::Mtp, last, 7).unwrap().0]);
            rows.push((slot, vec![last]));
        }
        let uniforms = vec![Vec::new(); rows.len()];
        let got = model.verify_many(&verify_calls(&rows, &uniforms)).unwrap();
        for (slot, step) in got.iter().enumerate() {
            model.select(slot).unwrap();
            let last = step.chosen[0];
            proposals[slot].push(model.draft(DraftSrc::Mtp, last, 7).unwrap().0);
        }
        proposals
    };
    let prompts = prompts(4);
    let solo: Vec<_> = prompts
        .iter()
        .flat_map(|tokens| propose(std::slice::from_ref(tokens)))
        .collect();
    assert_eq!(propose(&prompts), solo);
}

/// The drafts of a slot do not change when its neighbour, at the end of its region, drafts.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_drafts_leave_other_slots_alone() {
    let path = checkpoint("qwen4-t8.gguf");
    let ends = |length: usize, others: bool| {
        let mut model = open("qwen4exp", &path, 2);
        let first = prefill(&mut model, &prompt(1, length));
        model.select(1).unwrap();
        let mut run = vec![prefill(&mut model, &prompt(2, 1))];
        let mut proposals = Vec::new();
        for _ in 0..4 {
            if others {
                model.select(0).unwrap();
                model.truncate(0);
                let again = prefill(&mut model, &prompt(1, length));
                assert_eq!(again, first, "the same prompt");
                model.draft(DraftSrc::Mtp, again, 7).unwrap();
                model.select(1).unwrap();
            }
            let last = *run.last().unwrap();
            run.extend(model.verify(&[last], false, &[]).unwrap().chosen);
            let last = *run.last().unwrap();
            proposals.push(model.draft(DraftSrc::Mtp, last, 7).unwrap().0);
        }
        (run, proposals)
    };
    for length in [200, 256] {
        assert_eq!(
            ends(length, true),
            ends(length, false),
            "{length} positions"
        );
    }
}

/// The drafts of a request do not depend on the request its slot ran before.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_drafts_forget_the_last_request() {
    const LENGTH: usize = 12;
    let path = checkpoint("qwen4-t8.gguf");
    let mut model = open("qwen4exp", &path, 1);
    let run = |model: &mut PlanModel, seed: u32| {
        drafted(model, &[prompt(seed, PROMPT_LENGTHS[1])], 3, LENGTH)
    };
    let fresh = run(&mut model, 2);
    run(&mut model, 1);
    assert_eq!(run(&mut model, 2), fresh);
}

/// A prefill call narrower than a decode call leaves room for the rows of every slot.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_narrow_prefill_matches_solo() {
    let path = checkpoint("qwen4-t8.gguf");
    let prompts: Vec<Vec<u32>> = (1..9).map(|seed| prompt(seed, 17)).collect();
    let mut alone = open_with("qwen4exp", &path, 1, 4);
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|tokens| {
            alone.truncate(0);
            solo(&mut alone, tokens, false)
        })
        .collect();
    drop(alone);
    let mut pooled = open_with("qwen4exp", &path, 8, 4);
    let (got, _) = together(&mut pooled, &prompts, DECODE_STEPS);
    assert_eq!(got, want);
}

/// Slots that join while the next step is held, their order the same every round: the step is held
/// again after every join, and the tokens are the solo ones.
#[test]
#[ignore = "needs truncated checkpoints in KONYOK_M3_TRUNC"]
fn delta_net_model_held_steps_survive_joins() {
    const EVERY: usize = 5;
    let path = checkpoint("qwen4-t8.gguf");
    let prompts = prompts(8);
    let steps = EVERY * prompts.len();
    let mut alone = open("qwen4exp", &path, 1);
    let want: Vec<Vec<u32>> = prompts
        .iter()
        .map(|tokens| {
            together(&mut alone, std::slice::from_ref(tokens), steps)
                .0
                .remove(0)
        })
        .collect();
    drop(alone);
    let mut pooled = open("qwen4exp", &path, prompts.len());
    pooled.set_encode_ahead(true);
    let mut runs: Vec<Vec<u32>> = Vec::new();
    let mut held = 0;
    for step in 0..steps {
        if step % EVERY == 0 {
            pooled.select(runs.len()).unwrap();
            let first = prefill(&mut pooled, &prompts[runs.len()]);
            runs.push(vec![first]);
        }
        let rows: Vec<(usize, Vec<u32>)> = runs
            .iter()
            .enumerate()
            .map(|(slot, run)| (slot, vec![*run.last().unwrap()]))
            .collect();
        let uniforms = vec![Vec::new(); rows.len()];
        held += usize::from(pooled.holds_step());
        let got = pooled.verify_many(&verify_calls(&rows, &uniforms)).unwrap();
        for (run, step) in runs.iter_mut().zip(got) {
            run.extend(step.chosen);
        }
    }
    eprintln!("{held} of {steps} steps were held");
    assert!(
        held >= (EVERY - 2) * (prompts.len() - 1),
        "{held} of {steps} steps held"
    );
    for (slot, (got, want)) in runs.iter().zip(&want).enumerate() {
        assert_eq!(got[..], want[..got.len()], "slot {slot}");
    }
}
