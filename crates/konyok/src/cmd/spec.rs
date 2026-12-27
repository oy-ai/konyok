// SPDX-License-Identifier: Apache-2.0

//! `konyok spec`: speculative decoding (n-gram / suffix drafter) against plain decode, per
//! prompt of a prompts file (`{"id", "text"}` JSONL, the dump's format). Owner: metal-spec-ngram.
//!
//! Per prompt, from a fresh cache each: the prompt prefilled in ubatches, then `--n-gen` tokens
//! by plain one-token decode and by speculative decode (draft → `CausalLm::forward_verify` of
//! the last token + drafts in one pass → accept → `rewind_verify`). Decode time only (the
//! prefill is not timed), logits read back to the host every forward in both modes, as `bench`.
//!
//! Greedy (`--temp 0`): the acceptance keeps the drafts up to the first one that differs from
//! the target's argmax, so the output must equal plain greedy decode token for token; the run
//! also hashes every kept verify row's logits bits and compares them with the plain step's
//! (`logits_identical`), the stronger check. Sampled (`--temp T`): plain samples `softmax(l/T)`
//! with a seeded RNG, speculative uses `rejection_accept` (lossless in distribution; the token
//! streams differ).
//!
//! A device model (`CausalLm::device`, the plan executor's) runs both modes on its `DeviceDecode`
//! sequence (M3 W5-13): plain = the prompt prefilled, then one `stretch` (device picks);
//! speculative = n-gram drafts (cut below `n_vocab()` and to `verify_cap`), `verify` of the last
//! token + drafts, greedy acceptance on the chosen tokens, `truncate` to the kept rows. The check
//! is the token streams' identity (`greedy_identical_all`, `ds41-spec run --check`); a device
//! returns no logits rows, so `logits_identical` is null there. Greedy only (`--temp 0`).
//! `KONYOK_HOST_DEVICE=1` drives a scheduler-driven model that way (`dump::HostDevice`).

use konyok_cache::contiguous::ContiguousSequenceCache;
use konyok_core::{DType, Error, Result};
use konyok_decode::rng::Mt19937;
use konyok_decode::speculative::{
    Drafter, NgramConfig, NgramDrafter, greedy_accept, rejection_accept, softmax_t,
};
use konyok_graph::{
    CausalLm, DeviceDecode, ForwardCtx, LayerSchedule, LoadOptions, Model, PreparedModel,
    ScheduleRegistry, SequenceCache, VerifyOutput, rewind_verify,
};
use konyok_ops::NumericsProfile;
use std::path::PathBuf;
use std::time::Instant;

use super::dump::{HostDevice, argmax, forward_one, host_device};

/// Arguments of `konyok spec` (see `main.rs` for the flags).
#[derive(Debug, Clone)]
pub struct SpecArgs {
    pub model: PathBuf,
    pub device: String,
    pub prompts: Vec<PathBuf>,
    pub only: Vec<String>,
    pub n_gen: usize,
    pub max_draft: usize,
    pub min_match: usize,
    pub long_match: usize,
    pub short_draft: usize,
    pub adaptive: bool,
    pub temp: f32,
    pub seed: u32,
    pub ubatch: usize,
    /// `plain`, `spec` or `both`.
    pub modes: String,
    pub out: Option<PathBuf>,
    /// > 0: only time verifies of 1..=8 tokens, this many reps each.
    pub verify_bench: usize,
    /// With `verify_bench`: one stamped verify per width.
    pub stamps: bool,
}

impl SpecArgs {
    fn runs_plain(&self) -> bool {
        self.modes != "spec"
    }

    fn runs_spec(&self) -> bool {
        self.modes != "plain"
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
struct Case {
    id: String,
    text: String,
}

/// A 64-bit hash of the bits of a logits row (multiply-xorshift per word: ~0.1 ms per row, so
/// it stays out of the measured decode time's way).
fn row_hash(row: &[f32]) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ row.len() as u64;
    for v in row {
        h = (h ^ u64::from(v.to_bits())).wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 29;
    }
    h
}
#[derive(Default)]
struct Run {
    tokens: Vec<u32>,
    /// Per generated token g ≥ 1: hash of the logits row it was chosen from (greedy only).
    hashes: Vec<u64>,
    decode_s: f64,
    forwards: usize,
    verifies: usize,
    drafted: usize,
    accepted: usize,
    /// Verify size histogram (index = tokens in the verify).
    sizes: [usize; 9],
    /// Per suffix-match length bucket (1, 2, 3, 4-5, 6-8, 9-15, 16+): [verifies, drafted,
    /// accepted, first draft accepted].
    by_match: [[usize; 4]; 7],
}

fn match_bucket(l: usize) -> usize {
    match l {
        0..=1 => 0,
        2 => 1,
        3 => 2,
        4..=5 => 3,
        6..=8 => 4,
        9..=15 => 5,
        _ => 6,
    }
}

/// The host path of a model: forwards over contiguous caches of `capacity` positions.
struct Host<'a> {
    lm: &'a dyn CausalLm,
    schedule: &'static dyn LayerSchedule,
    layout: &'a konyok_graph::CacheLayout,
    capacity: usize,
}

impl Host<'_> {
    fn cache(&self) -> ContiguousSequenceCache {
        ContiguousSequenceCache::new(self.layout, self.capacity)
    }

    /// One forward over `tokens`: the last row's logits.
    fn forward(&self, cache: &mut ContiguousSequenceCache, tokens: &[u32]) -> Result<Vec<f32>> {
        forward_one(self.lm, self.schedule, cache, tokens, false, None)
    }

    fn prefill(
        &self,
        cache: &mut ContiguousSequenceCache,
        tokens: &[u32],
        batch: usize,
    ) -> Result<Vec<f32>> {
        let mut last = Vec::new();
        for chunk in tokens.chunks(batch) {
            last = self.forward(cache, chunk)?;
        }
        Ok(last)
    }

    fn verify(&self, cache: &mut ContiguousSequenceCache, input: &[u32]) -> Result<VerifyOutput> {
        let mut ctx = ForwardCtx {
            schedule: self.schedule,
            tap: None,
        };
        self.lm.forward_verify(input, cache, &mut ctx)
    }

    /// One verify of `input` with its logits read back, rewound to the first row.
    fn verify_once(&self, cache: &mut ContiguousSequenceCache, input: &[u32]) -> Result<()> {
        let base = cache.n_past();
        let output = self.verify(cache, input)?;
        let _ = konyok_ops::tensor::to_host(output.logits.clone())?;
        rewind_verify(cache, base, &output, 1)
    }
}

fn pick(row: &[f32], temp: f32, rng: &mut Mt19937) -> u32 {
    if temp <= 0.0 {
        return argmax(row);
    }
    let p = softmax_t(row, temp);
    let mut u = || rng.next_canonical();
    rejection_accept(&[&p], &[], None, &mut u).1
}

/// A sequence [`speculate`] extends: on the host path or on a device.
trait Target {
    /// Drop the drafts this target cannot verify.
    fn clip(&mut self, _drafts: &mut Vec<u32>) {}

    /// Run `token` and choose the next one.
    fn step(&mut self, token: u32) -> Result<u32>;

    /// Run `input` (the last token, then the drafts) in one pass and keep the rows of the last
    /// token and the accepted drafts: the number accepted and the token after them.
    fn verify(&mut self, input: &[u32]) -> Result<(usize, u32)>;
}

/// A prefilled host sequence: every row's token is picked at `temp`, greedy rows are hashed.
struct HostSequence<'a> {
    host: &'a Host<'a>,
    cache: ContiguousSequenceCache,
    rng: Mt19937,
    temp: f32,
    hashes: Vec<u64>,
}

impl<'a> HostSequence<'a> {
    /// A fresh cache with `tokens` prefilled, and the first token picked.
    fn start(
        host: &'a Host<'a>,
        tokens: &[u32],
        args: &SpecArgs,
        seed: u32,
    ) -> Result<(HostSequence<'a>, u32)> {
        let mut cache = host.cache();
        let mut rng = Mt19937::new(seed);
        let row = host.prefill(&mut cache, tokens, args.ubatch)?;
        let first = pick(&row, args.temp, &mut rng);
        let sequence = HostSequence {
            host,
            cache,
            rng,
            temp: args.temp,
            hashes: vec![row_hash(&row)],
        };
        Ok((sequence, first))
    }
}

impl Target for HostSequence<'_> {
    fn step(&mut self, token: u32) -> Result<u32> {
        let row = self.host.forward(&mut self.cache, &[token])?;
        let next = pick(&row, self.temp, &mut self.rng);
        if self.temp <= 0.0 {
            self.hashes.push(row_hash(&row));
        }
        Ok(next)
    }

    fn verify(&mut self, input: &[u32]) -> Result<(usize, u32)> {
        let base = self.cache.n_past();
        let output =
            konyok_core::guard::catch("spec verify", || self.host.verify(&mut self.cache, input))?;
        let logits = konyok_ops::tensor::to_host(output.logits.clone())?;
        let rows: Vec<&[f32]> = logits.chunks(logits.len() / input.len()).collect();
        let drafts = &input[1..];
        let (accepted, next) = if self.temp <= 0.0 {
            let target: Vec<u32> = rows.iter().map(|row| argmax(row)).collect();
            greedy_accept(&target, drafts)
        } else {
            let probs: Vec<Vec<f32>> = rows.iter().map(|row| softmax_t(row, self.temp)).collect();
            let probs: Vec<&[f32]> = probs.iter().map(Vec::as_slice).collect();
            rejection_accept(&probs, drafts, None, &mut || self.rng.next_canonical())
        };
        if self.temp <= 0.0 {
            self.hashes
                .extend(rows[..=accepted].iter().map(|row| row_hash(row)));
        }
        rewind_verify(&mut self.cache, base, &output, accepted + 1)?;
        Ok((accepted, next))
    }
}

/// A prefilled device sequence, greedy: drafts below the vocabulary and within `verify_cap`, the
/// device's chosen token after every row, `truncate` to the last token + the accepted drafts
/// (the next token is not run).
struct DeviceSequence<'a>(&'a mut dyn DeviceDecode);

impl Target for DeviceSequence<'_> {
    fn clip(&mut self, drafts: &mut Vec<u32>) {
        let vocab = self.0.n_vocab();
        if let Some(end) = drafts.iter().position(|&token| token as usize >= vocab) {
            drafts.truncate(end);
        }
        drafts.truncate(self.0.verify_cap(drafts.len() + 1).saturating_sub(1));
    }

    fn step(&mut self, token: u32) -> Result<u32> {
        Ok(self.0.stretch(token, 1, &[])?.first().copied().unwrap_or(0))
    }

    fn verify(&mut self, input: &[u32]) -> Result<(usize, u32)> {
        let base = self.0.pos();
        let verified = self.0.verify(input, false, &[])?;
        if verified.chosen.len() != input.len() {
            return Err(Error::Internal(format!(
                "device verify of {} rows chose {} tokens",
                input.len(),
                verified.chosen.len()
            )));
        }
        let (accepted, next) = greedy_accept(&verified.chosen, &input[1..]);
        self.0.truncate(base + accepted + 1);
        Ok((accepted, next))
    }
}

fn plain(host: &Host<'_>, tokens: &[u32], args: &SpecArgs) -> Result<Run> {
    let (mut sequence, first) = HostSequence::start(host, tokens, args, args.seed)?;
    let mut out = vec![first];
    let mut token = first;
    let start = Instant::now();
    while out.len() < args.n_gen {
        token = sequence.step(token)?;
        out.push(token);
    }
    Ok(Run {
        decode_s: start.elapsed().as_secs_f64(),
        forwards: out.len() - 1,
        tokens: out,
        hashes: sequence.hashes,
        ..Run::default()
    })
}

/// [`plain`] on a device sequence: the device's pipelined greedy decode (no host logits).
fn plain_device(d: &mut dyn DeviceDecode, toks: &[u32], args: &SpecArgs) -> Result<Run> {
    device_prefill(d, toks, args.ubatch)?;
    let first = d.chosen();
    let t0 = Instant::now();
    let mut out = vec![first];
    out.extend(d.stretch(first, args.n_gen - 1, &[])?);
    Ok(Run {
        tokens: out,
        decode_s: t0.elapsed().as_secs_f64(),
        forwards: args.n_gen - 1,
        ..Run::default()
    })
}

fn speculative(host: &Host<'_>, tokens: &[u32], args: &SpecArgs) -> Result<Run> {
    let (mut sequence, first) = HostSequence::start(host, tokens, args, args.seed ^ 0x5eed)?;
    let mut run = speculate(&mut sequence, first, tokens, args)?;
    run.hashes = sequence.hashes;
    run.hashes.truncate(args.n_gen);
    Ok(run)
}

/// [`speculative`] on a device sequence.
fn speculative_device(
    device: &mut dyn DeviceDecode,
    tokens: &[u32],
    args: &SpecArgs,
) -> Result<Run> {
    device_prefill(device, tokens, args.ubatch)?;
    let first = device.chosen();
    speculate(&mut DeviceSequence(device), first, tokens, args)
}

/// Decode `n_gen` tokens after `prompt`, the first one given: n-gram drafts from the history, one
/// verify of the last token + drafts, a plain step when nothing is drafted.
fn speculate(target: &mut impl Target, first: u32, prompt: &[u32], args: &SpecArgs) -> Result<Run> {
    let mut drafter = NgramDrafter::new(NgramConfig {
        min_match: args.min_match,
        long_match: args.long_match,
        short_draft: args.short_draft.min(7),
        max_draft: args.max_draft.min(7),
        adaptive: args.adaptive,
    });
    let mut run = Run {
        tokens: vec![first],
        ..Run::default()
    };
    let mut last = first;
    let mut history: Vec<u32> = prompt.to_vec();
    history.push(first);
    let start = Instant::now();
    while run.tokens.len() < args.n_gen {
        let room = args.n_gen - run.tokens.len();
        let mut drafts = drafter.propose(&history, room.saturating_sub(1).min(7))?;
        target.clip(&mut drafts);
        run.forwards += 1;
        if drafts.is_empty() {
            last = target.step(last)?;
            run.sizes[1] += 1;
            run.tokens.push(last);
            history.push(last);
            continue;
        }
        let bucket = match_bucket(drafter.match_len());
        let mut input = Vec::with_capacity(drafts.len() + 1);
        input.push(last);
        input.extend_from_slice(&drafts);
        run.verifies += 1;
        run.sizes[input.len()] += 1;
        let (accepted, next) = target.verify(&input)?;
        drafter.accepted(accepted);
        let counts = &mut run.by_match[bucket];
        counts[0] += 1;
        counts[1] += drafts.len();
        counts[2] += accepted;
        counts[3] += usize::from(accepted > 0);
        for &token in drafts[..accepted].iter().chain([&next]) {
            run.tokens.push(token);
            history.push(token);
        }
        last = next;
    }
    run.decode_s = start.elapsed().as_secs_f64();
    run.tokens.truncate(args.n_gen);
    let stats = drafter.stats();
    run.drafted = stats.drafted;
    run.accepted = stats.accepted;
    Ok(run)
}

/// A fresh device sequence with `tokens` prefilled in chunks of `batch` (at most `chunk()`); the
/// last row's token is chosen on the device.
fn device_prefill(device: &mut dyn DeviceDecode, tokens: &[u32], batch: usize) -> Result<()> {
    device.truncate(0);
    let step = batch.min(device.chunk()).max(1);
    let last = tokens.len().div_ceil(step);
    for (index, chunk) in tokens.chunks(step).enumerate() {
        device.prefill(chunk, None, index + 1 == last, None, &[])?;
    }
    Ok(())
}

/// One device verify of `input`, undone by `truncate`.
fn device_verify_once(device: &mut dyn DeviceDecode, input: &[u32]) -> Result<()> {
    let base = device.pos();
    device.verify(input, false, &[])?;
    device.truncate(base);
    Ok(())
}

/// Compile every verify width once (the GEMVs are specialised on the token count).
fn warm_up(host: &Host<'_>, tokens: &[u32]) -> Result<()> {
    let mut cache = host.cache();
    let prefix = &tokens[..tokens.len().min(64)];
    host.prefill(&mut cache, prefix, 512)?;
    for width in 1..=8 {
        let input: Vec<u32> = prefix.iter().copied().cycle().take(width).collect();
        host.verify_once(&mut cache, &input)?;
        let _ = host.forward(&mut cache, &[input[0]])?;
    }
    Ok(())
}

/// [`warm_up`] on a device sequence.
fn warm_up_device(device: &mut dyn DeviceDecode, tokens: &[u32], batch: usize) -> Result<()> {
    let prefix = &tokens[..tokens.len().min(64)];
    device_prefill(device, prefix, batch)?;
    for width in 1..=8 {
        let input: Vec<u32> = prefix.iter().copied().cycle().take(width).collect();
        device_verify_once(device, &input)?;
    }
    Ok(())
}

/// Time `verify` (one verify of its input, undone) on 1..=8 tokens from the end of `tokens`,
/// `reps` each after an untimed one; with `stamps`, one stamped verify of each width is profiled.
/// Returns ms per width.
fn time_verifies(
    tokens: &[u32],
    reps: usize,
    stamps: Option<&burn::tensor::Device>,
    mut verify: impl FnMut(&[u32]) -> Result<()>,
) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for width in 1..=8usize {
        let input: Vec<u32> = tokens.iter().rev().copied().cycle().take(width).collect();
        verify(&input)?;
        let start = Instant::now();
        for _ in 0..reps {
            verify(&input)?;
        }
        let ms = start.elapsed().as_secs_f64() * 1e3 / reps as f64;
        eprintln!(
            "verify M={width}: {ms:.2} ms ({:.2} ms/token)",
            ms / width as f64
        );
        out.push(ms);
        if let Some(device) = stamps
            && konyok_backend::stamps::begin()
        {
            let start = Instant::now();
            verify(&input)?;
            let wall = start.elapsed().as_secs_f64() * 1e3;
            let trace = konyok_backend::stamps::end(device);
            let report = konyok_backend::stamps::summarize(&trace);
            eprintln!(
                "--- stamps: verify M={width} ---\n{}",
                report.format(Some(wall))
            );
        }
    }
    Ok(out)
}

/// The cases of the prompt files that `--only` keeps.
fn load_cases(args: &SpecArgs) -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    for p in &args.prompts {
        let text = std::fs::read_to_string(p).map_err(|e| Error::io(p.display().to_string(), e))?;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let c: Case = serde_json::from_str(line)
                .map_err(|e| Error::InvalidInput(format!("{}: {e}", p.display())))?;
            if args.only.is_empty() || args.only.contains(&c.id) {
                cases.push(c);
            }
        }
    }
    if cases.is_empty() {
        return Err(Error::InvalidInput("no prompts".into()));
    }
    Ok(cases)
}

/// The report row of one case: each run's speed and counts, and with both runs the speedup.
fn case_row(
    case: &Case,
    prompt: &[u32],
    args: &SpecArgs,
    plain: Option<&Run>,
    spec: Option<&Run>,
) -> serde_json::Value {
    let generated = (args.n_gen - 1) as f64;
    let mut row = serde_json::json!({ "id": case.id, "prompt_tokens": prompt.len() });
    if let Some(run) = plain {
        row["plain_tps"] = (generated / run.decode_s).into();
    }
    if let Some(run) = spec {
        row["spec_tps"] = (generated / run.decode_s).into();
        row["forwards"] = run.forwards.into();
        row["verifies"] = run.verifies.into();
        row["drafted"] = run.drafted.into();
        row["accepted"] = run.accepted.into();
        row["accept_rate"] = (run.accepted as f64 / run.drafted.max(1) as f64).into();
        row["tokens_per_forward"] = (generated / run.forwards.max(1) as f64).into();
        row["verify_sizes"] = run.sizes.to_vec().into();
        row["by_match"] = serde_json::json!(run.by_match);
    }
    if let (Some(plain), Some(spec)) = (plain, spec) {
        row["speedup"] = (plain.decode_s / spec.decode_s).into();
    }
    row
}

/// Compare two greedy runs into `row`: whether every token, and every logits row where the runs
/// have them (a device run has none), is identical.
fn compare_greedy(row: &mut serde_json::Value, plain: &Run, spec: &Run) -> bool {
    let tokens_identical = plain.tokens == spec.tokens;
    let has_logits = !plain.hashes.is_empty();
    let logits_identical = has_logits.then(|| plain.hashes == spec.hashes);
    row["tokens_identical"] = tokens_identical.into();
    row["logits_identical"] = logits_identical.into();
    row["first_token_diff"] = first_difference(&plain.tokens, &spec.tokens).into();
    row["first_logits_diff"] = has_logits
        .then(|| first_difference(&plain.hashes, &spec.hashes))
        .flatten()
        .into();
    tokens_identical && logits_identical.unwrap_or(true)
}

fn first_difference<Item: PartialEq>(left: &[Item], right: &[Item]) -> Option<usize> {
    left.iter()
        .zip(right)
        .position(|(left, right)| left != right)
}

/// The device decodes greedily and holds `positions` positions, else an error.
fn check_device(device: &dyn DeviceDecode, args: &SpecArgs, positions: usize) -> Result<()> {
    if args.temp > 0.0 {
        return Err(Error::Unsupported(
            "spec: a device model's speculative run is greedy here (--temp 0)".into(),
        ));
    }
    if device.n_ctx() < positions {
        return Err(Error::InvalidInput(format!(
            "the device holds {} positions < longest prompt + n_gen {positions}",
            device.n_ctx()
        )));
    }
    Ok(())
}

/// The rows of every case and the sums the summary reports.
struct Totals {
    rows: Vec<serde_json::Value>,
    identical: bool,
    plain_seconds: f64,
    spec_seconds: f64,
    generated: usize,
}

/// Run every case in the wanted modes, on `device` when there is one, else on the host path.
fn run_cases(
    host: &Host<'_>,
    mut device: Option<&mut dyn DeviceDecode>,
    cases: &[Case],
    prompts: &[Vec<u32>],
    args: &SpecArgs,
) -> Result<Totals> {
    let mut totals = Totals {
        rows: Vec::new(),
        identical: true,
        plain_seconds: 0.0,
        spec_seconds: 0.0,
        generated: 0,
    };
    for (case, prompt) in cases.iter().zip(prompts) {
        let plain = match (args.runs_plain(), device.as_deref_mut()) {
            (false, _) => None,
            (true, Some(device)) => Some(plain_device(device, prompt, args)?),
            (true, None) => Some(plain(host, prompt, args)?),
        };
        let spec = match (args.runs_spec(), device.as_deref_mut()) {
            (false, _) => None,
            (true, Some(device)) => Some(speculative_device(device, prompt, args)?),
            (true, None) => Some(speculative(host, prompt, args)?),
        };
        let mut row = case_row(case, prompt, args, plain.as_ref(), spec.as_ref());
        if let (Some(plain), Some(spec)) = (&plain, &spec)
            && args.temp <= 0.0
        {
            totals.identical &= compare_greedy(&mut row, plain, spec);
        }
        totals.plain_seconds += plain.map_or(0.0, |run| run.decode_s);
        totals.spec_seconds += spec.map_or(0.0, |run| run.decode_s);
        totals.generated += args.n_gen - 1;
        eprintln!("{}", serde_json::to_string(&row).unwrap_or_default());
        totals.rows.push(row);
    }
    Ok(totals)
}

/// The JSON summary: the arguments, the decode `path` taken, the total speeds and the case rows.
fn summary(args: &SpecArgs, path: &str, totals: Totals) -> serde_json::Value {
    let compared = args.temp <= 0.0 && args.runs_plain() && args.runs_spec();
    let speed = |seconds: f64| (seconds > 0.0).then(|| totals.generated as f64 / seconds);
    serde_json::json!({
        "model": args.model.display().to_string(),
        "device": args.device,
        "n_gen": args.n_gen,
        "max_draft": args.max_draft,
        "min_match": args.min_match,
        "long_match": args.long_match,
        "short_draft": args.short_draft,
        "adaptive": args.adaptive,
        "temp": args.temp,
        "path": path,
        "greedy_identical_all": compared.then_some(totals.identical),
        "plain_tps_total": speed(totals.plain_seconds),
        "spec_tps_total": speed(totals.spec_seconds),
        "cases": totals.rows,
    })
}

/// Run the comparison; returns a JSON summary (also printed by the CLI).
///
/// A device model decodes on its own sequence, whose state the load estimate covers; the host path
/// admits two caches, one for the plain and one for the speculative run.
pub fn spec(args: &SpecArgs) -> Result<serde_json::Value> {
    if args.n_gen < 2 {
        return Err(Error::InvalidInput("--n-gen must be >= 2".into()));
    }
    let cases = load_cases(args)?;
    let spec: konyok_backend::DeviceSpec = args.device.parse()?;
    let prepared = PreparedModel::open(&args.model)?;
    let tokenizer = konyok_tokenizer::tokenizer_for(prepared.source().as_ref())?;
    let mut toks = Vec::new();
    for c in &cases {
        toks.push(tokenizer.encode(&c.text, true)?);
    }
    drop(tokenizer);
    let n_max = toks.iter().map(Vec::len).max().unwrap_or(1) + args.n_gen + 16;
    let n_ctx = n_max.div_ceil(256) * 256;
    let (device, caps) = konyok_backend::open_with_caps(&spec)?;
    let dev = device.clone();
    let stamps = args.stamps.then_some(&dev);
    let opts = LoadOptions {
        n_ctx,
        kv_dtype: DType::F16,
        numerics: NumericsProfile::F32,
        kernel_force: Default::default(),
        extra: serde_json::json!({"drafter": "ngram", "draft_max": 7}),
    };
    let mut weights = super::guard::admit(
        "spec/weights",
        &args.device,
        prepared.estimate_bytes(&opts)?,
    )?;
    let model: Box<dyn Model> = prepared.load(device, caps, &opts)?;
    weights.materialize();
    let lm = model
        .as_causal_lm()
        .ok_or_else(|| Error::Unsupported("not a causal LM".into()))?;
    let schedule = ScheduleRegistry::require("sequential")?;
    let layout = lm.cache_layout(schedule)?;
    let mut guard = match lm.device() {
        Some(m) => Some(
            m.lock()
                .map_err(|_| Error::Internal("device lock poisoned".into()))?,
        ),
        None => None,
    };
    let n_vocab = model.info().vocab_size.unwrap_or(0);
    let mut host_dev = if guard.is_none() && host_device() {
        Some(HostDevice::new(lm, schedule, n_ctx, args.ubatch, n_vocab)?)
    } else {
        None
    };
    let mut seq: Option<&mut dyn DeviceDecode> = match (&mut guard, &mut host_dev) {
        (Some(g), _) => Some(&mut ***g),
        (None, Some(h)) => Some(h),
        (None, None) => None,
    };
    if let Some(d) = seq.as_deref_mut() {
        check_device(d, args, n_max)?;
        if args.verify_bench > 0 {
            device_prefill(d, &toks[0], 512)?;
            let ms = time_verifies(&toks[0], args.verify_bench, stamps, |input| {
                device_verify_once(d, input)
            })?;
            return Ok(serde_json::json!({ "verify_ms": ms }));
        }
        warm_up_device(d, &toks[0], args.ubatch)?;
    }
    let _kv = match seq {
        Some(_) => None,
        None => Some(super::guard::admit(
            "spec/kv",
            &args.device,
            konyok_core::Bytes(super::guard::cache_bytes(&layout, n_ctx).0 * 2),
        )?),
    };
    let host = Host {
        lm,
        schedule,
        layout: &layout,
        capacity: n_ctx,
    };
    if seq.is_none() {
        warm_up(&host, &toks[0])?;
    }
    if args.verify_bench > 0 {
        let mut cache = host.cache();
        host.prefill(&mut cache, &toks[0], 512)?;
        let ms = time_verifies(&toks[0], args.verify_bench, stamps, |input| {
            host.verify_once(&mut cache, input)
        })?;
        return Ok(serde_json::json!({ "verify_ms": ms }));
    }
    let path = if seq.is_some() { "device" } else { "forward" };
    let totals = run_cases(&host, seq, &cases, &toks, args)?;
    let summary = summary(args, path, totals);
    if let Some(o) = &args.out {
        let bytes =
            serde_json::to_vec_pretty(&summary).map_err(|e| Error::Internal(e.to_string()))?;
        std::fs::write(o, bytes).map_err(|e| Error::io(o.display().to_string(), e))?;
    }
    Ok(summary)
}
