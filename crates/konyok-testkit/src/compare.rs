// SPDX-License-Identifier: Apache-2.0

//! Tolerance comparisons: element-wise diffs, top-1 with pre-registered near-tie exemptions,
//! greedy-sequence identity, and the definition-of-done rules L2/L3 over whole dumps
//! ([`Rule`], [`compare_dumps`]). Every check returns a report that says where and by how much — a
//! golden test never prints just "false".

use crate::golden::{Dump, GreedyRecord};
use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Result of comparing two equally long float vectors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiffReport {
    pub max_abs: f32,
    pub argmax_abs: usize,
    pub mean_abs: f32,
    pub len: usize,
}

/// Element-wise comparison; `None` if lengths differ or a value is NaN on one side only.
pub fn diff(got: &[f32], want: &[f32]) -> Option<DiffReport> {
    if got.len() != want.len() {
        return None;
    }
    let mut max_abs = 0.0f32;
    let mut argmax_abs = 0;
    let mut sum = 0.0f64;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g.is_nan() != w.is_nan() {
            return None;
        }
        let d = if g.is_nan() || g == w {
            0.0
        } else {
            (g - w).abs()
        };
        let d = if d.is_nan() { f32::INFINITY } else { d };
        sum += f64::from(d);
        if d > max_abs {
            max_abs = d;
            argmax_abs = i;
        }
    }
    Some(DiffReport {
        max_abs,
        argmax_abs,
        mean_abs: if got.is_empty() {
            0.0
        } else {
            (sum / got.len() as f64) as f32
        },
        len: got.len(),
    })
}

/// Top-1 agreement at one position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Top1 {
    Same,
    /// Different top-1, but the reference's top-1/top-2 gap is below the near-tie threshold.
    NearTie,
    Different,
}

/// Index and value of the maximum; the lowest index on ties (= greedy decoding). NaN never wins.
pub fn argmax(v: &[f32]) -> (usize, f32) {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv { (i, x) } else { (bi, bv) }
        })
}

/// The reference's top-1 minus its best other value (`+inf` for a single-element vector).
pub fn top_gap(want: &[f32]) -> f32 {
    let (wi, wv) = argmax(want);
    let second = want
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != wi)
        .fold(f32::NEG_INFINITY, |m, (_, &x)| m.max(x));
    wv - second
}

/// Compare top-1 of `got` against `want`; a flip is excused when the reference's top-1/top-2 gap is
/// below `near_tie` (pre-registered: 1e-3 for L2/L3 logits, 2e-3 for Laya probabilities).
pub fn top1(got: &[f32], want: &[f32], near_tie: f32) -> Top1 {
    let (gi, _) = argmax(got);
    let (wi, _) = argmax(want);
    if gi == wi {
        return Top1::Same;
    }
    if top_gap(want) < near_tie {
        Top1::NearTie
    } else {
        Top1::Different
    }
}

/// Length of the common prefix of two token sequences.
pub fn common_prefix<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// A pre-registered comparison rule (the definition of done, never loosened in code: a new rule is a
/// new constant with its own name).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Rule {
    pub name: &'static str,
    /// Prompt positions whose logits are compared (from position 0).
    pub positions: usize,
    /// max |Δlogit| over those positions and the whole vocabulary.
    pub max_abs_logit: f32,
    /// A top-1 flip is excused when the reference's top-1/top-2 gap is below this.
    pub near_tie: f32,
    /// Greedy tokens compared per prompt.
    pub greedy_len: usize,
    /// At least this many prompts must have identical greedy continuations ...
    pub greedy_min_identical: usize,
    /// ... out of exactly this many prompts.
    pub prompts: usize,
}

/// DoD L2: bonsai CPU vs llama.cpp-hh CPU — 32 positions, max |Δlogit| ≤ 2e-2, top-1 identical
/// except near-ties < 1e-3, greedy-32 identical on ≥ 9/10 prompts.
pub const L2: Rule = Rule {
    name: "L2",
    positions: 32,
    max_abs_logit: 2e-2,
    near_tie: 1e-3,
    greedy_len: 32,
    greedy_min_identical: 9,
    prompts: 10,
};

/// DoD L3: bonsai CUDA vs llama.cpp-hh CUDA — 64 positions, same tolerances, greedy-128 on ≥ 9/10.
pub const L3: Rule = Rule {
    name: "L3",
    positions: 64,
    max_abs_logit: 2e-2,
    near_tie: 1e-3,
    greedy_len: 128,
    greedy_min_identical: 9,
    prompts: 10,
};

/// The oracle self-agreement spike (golden-bonsai): L3's logit window with L2's greedy length.
pub const SPIKE: Rule = Rule {
    name: "spike",
    positions: 64,
    max_abs_logit: 2e-2,
    near_tie: 1e-3,
    greedy_len: 32,
    greedy_min_identical: 9,
    prompts: 10,
};

/// Look a rule up by name (`l2`, `l3`, `spike`; case-insensitive).
pub fn rule(name: &str) -> Option<Rule> {
    match name.to_ascii_lowercase().as_str() {
        "l2" => Some(L2),
        "l3" => Some(L3),
        "spike" => Some(SPIKE),
        _ => None,
    }
}

/// One prompt position of a logits comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionReport {
    pub position: usize,
    pub max_abs: f32,
    /// Vocabulary id of the largest difference.
    pub at_token: usize,
    pub top1: Top1,
    pub got_top1: usize,
    pub want_top1: usize,
    /// The reference's top-1/top-2 gap at this position.
    pub want_gap: f32,
}

/// Logits of one prompt, compared position by position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogitsReport {
    pub case: String,
    pub positions: usize,
    pub max_abs: f32,
    pub worst_position: usize,
    pub mean_abs: f32,
    /// Positions whose top-1 differs and is not a near-tie.
    pub flips: Vec<usize>,
    /// Positions whose top-1 differs within the near-tie band (documented, excused).
    pub near_ties: Vec<usize>,
    /// Smallest reference top-1/top-2 gap seen (how close the prompt came to a tie).
    pub min_want_gap: f32,
    pub pass_tolerance: bool,
    pub pass_top1: bool,
    /// Per-position detail.
    pub detail: Vec<PositionReport>,
}

/// Compare `[rows, n_vocab]` logits on the first `rule.positions` positions. Errors when the
/// reference has fewer positions than the rule needs, the engine has fewer than the reference, or a
/// NaN appears on one side only.
pub fn check_logits(
    case: &str,
    got: &[f32],
    want: &[f32],
    n_vocab: usize,
    rule: &Rule,
) -> Result<LogitsReport> {
    if n_vocab == 0 || !got.len().is_multiple_of(n_vocab) || !want.len().is_multiple_of(n_vocab) {
        return Err(Error::InvalidInput(format!(
            "{case}: payloads ({}, {}) are not rows of {n_vocab}",
            got.len(),
            want.len()
        )));
    }
    let (got_rows, want_rows) = (got.len() / n_vocab, want.len() / n_vocab);
    if want_rows < rule.positions {
        return Err(Error::InvalidInput(format!(
            "{case}: the reference has {want_rows} positions, rule {} needs {}",
            rule.name, rule.positions
        )));
    }
    if got_rows < rule.positions {
        return Err(Error::InvalidInput(format!(
            "{case}: got {got_rows} positions, rule {} needs {}",
            rule.name, rule.positions
        )));
    }
    let mut detail = Vec::with_capacity(rule.positions);
    let (mut max_abs, mut worst, mut sum) = (0f32, 0usize, 0f64);
    let mut min_gap = f32::INFINITY;
    for p in 0..rule.positions {
        let g = &got[p * n_vocab..(p + 1) * n_vocab];
        let w = &want[p * n_vocab..(p + 1) * n_vocab];
        let d = diff(g, w).ok_or_else(|| {
            Error::InvalidInput(format!("{case}: NaN on one side only at position {p}"))
        })?;
        if p == 0 || d.max_abs > max_abs {
            max_abs = d.max_abs;
            worst = p;
        }
        sum += f64::from(d.mean_abs);
        let gap = top_gap(w);
        min_gap = min_gap.min(gap);
        detail.push(PositionReport {
            position: p,
            max_abs: d.max_abs,
            at_token: d.argmax_abs,
            top1: top1(g, w, rule.near_tie),
            got_top1: argmax(g).0,
            want_top1: argmax(w).0,
            want_gap: gap,
        });
    }
    let flips: Vec<usize> = detail
        .iter()
        .filter(|d| d.top1 == Top1::Different)
        .map(|d| d.position)
        .collect();
    let near_ties: Vec<usize> = detail
        .iter()
        .filter(|d| d.top1 == Top1::NearTie)
        .map(|d| d.position)
        .collect();
    Ok(LogitsReport {
        case: case.to_string(),
        positions: rule.positions,
        max_abs,
        worst_position: worst,
        mean_abs: if rule.positions == 0 {
            0.0
        } else {
            (sum / rule.positions as f64) as f32
        },
        pass_tolerance: max_abs <= rule.max_abs_logit,
        pass_top1: flips.is_empty(),
        flips,
        near_ties,
        min_want_gap: min_gap,
        detail,
    })
}

/// Greedy continuation of one prompt compared with the reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GreedyReport {
    pub case: String,
    pub len: usize,
    pub common_prefix: usize,
    pub identical: bool,
    /// At the first divergence: the reference's top-1/top-2 gap (when its top-k was recorded), so a
    /// divergence on a near-tie is visible in the report (it still counts as not identical).
    pub want_gap_at_divergence: Option<f32>,
    /// The prompt token ids differ (tokenizer mismatch): never identical.
    pub prompt_mismatch: bool,
    /// Over the common prefix: max |Δlogit| of the ids both sides list in their recorded top-k
    /// (decode-step drift; reported, not gated — L2/L3 gate prompt positions and token identity).
    pub top_max_abs: Option<f32>,
}

/// max |Δlogit| of the ids present in both top-k lists, over the first `steps` steps.
pub fn greedy_top_drift(got: &GreedyRecord, want: &GreedyRecord, steps: usize) -> Option<f32> {
    let mut m: Option<f32> = None;
    for (g, w) in got.top.iter().zip(&want.top).take(steps) {
        for (id, wl) in w {
            if let Some((_, gl)) = g.iter().find(|(gi, _)| gi == id) {
                let d = (gl - wl).abs();
                m = Some(m.map_or(d, |x| x.max(d)));
            }
        }
    }
    m
}

/// Compare the first `len` greedy tokens. Errors when the reference has fewer than `len` tokens.
pub fn check_greedy(
    case: &str,
    got: &GreedyRecord,
    want: &GreedyRecord,
    len: usize,
) -> Result<GreedyReport> {
    if want.tokens.len() < len {
        return Err(Error::InvalidInput(format!(
            "{case}: the reference has {} greedy tokens, need {len}",
            want.tokens.len()
        )));
    }
    let prompt_mismatch = got.prompt_tokens != want.prompt_tokens;
    let g = &got.tokens[..got.tokens.len().min(len)];
    let w = &want.tokens[..len];
    let cp = common_prefix(g, w);
    let identical = !prompt_mismatch && cp == len;
    let want_gap_at_divergence = (!identical && cp < len)
        .then(|| want.top.get(cp))
        .flatten()
        .and_then(|t| match (t.first(), t.get(1)) {
            (Some(a), Some(b)) => Some(a.1 - b.1),
            _ => None,
        });
    Ok(GreedyReport {
        case: case.to_string(),
        len,
        common_prefix: cp,
        identical,
        want_gap_at_divergence,
        prompt_mismatch,
        top_max_abs: greedy_top_drift(got, want, cp),
    })
}

/// Decode speed of the engine against the reference (L3: ≥ 0.20x).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeedReport {
    pub got_tps: f64,
    pub want_tps: f64,
    pub ratio: f64,
    pub min_ratio: f64,
    pub pass: bool,
}

/// `got / want` decode tokens/s against a minimum ratio.
pub fn check_speed(got_tps: f64, want_tps: f64, min_ratio: f64) -> SpeedReport {
    let ratio = if want_tps > 0.0 {
        got_tps / want_tps
    } else {
        0.0
    };
    SpeedReport {
        got_tps,
        want_tps,
        ratio,
        min_ratio,
        pass: ratio.is_finite() && ratio >= min_ratio,
    }
}

/// The long-prompt check (L3: "prefill works for ≥ 8k-token prompts"), pre-registered in
/// `tools/llamacpp-ref/README.md`: both sides decoded the same ≥ `min_prompt`-token prompt, and on the
/// last prompt positions (`logits_tail`) the top-1 agrees except near-ties. max |Δlogit| and the
/// greedy prefix are reported, not gated (8k positions of drift are not what the 2e-2 bar measures).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LongPromptReport {
    pub case: String,
    pub n_prompt: usize,
    pub min_prompt: usize,
    pub tail_positions: usize,
    pub max_abs: f32,
    pub flips: usize,
    pub near_ties: usize,
    pub greedy: Option<GreedyReport>,
    pub problems: Vec<String>,
    pub pass: bool,
}

/// Apply the long-prompt check to case `id` of two dumps.
pub fn check_long(
    got: &Dump,
    want: &Dump,
    id: &str,
    min_prompt: usize,
    near_tie: f32,
    greedy_len: usize,
) -> LongPromptReport {
    let mut problems = Vec::new();
    let n_prompt = want.case(id).map_or(0, |c| c.n_prompt);
    if n_prompt < min_prompt {
        problems.push(format!(
            "reference prompt {id} has {n_prompt} tokens < {min_prompt}"
        ));
    }
    if got.case(id).map(|c| c.n_prompt) != Some(n_prompt) {
        problems.push(format!("got has no case {id} of {n_prompt} tokens"));
    }
    let (mut max_abs, mut flips, mut near_ties, mut tail_positions) = (0f32, 0, 0, 0);
    match (got.logits_tail(id), want.logits_tail(id)) {
        (Ok((gh, g)), Ok((wh, w))) => {
            if gh.first_position != wh.first_position || g.len() != w.len() {
                problems.push(format!(
                    "tail windows differ: got {:?}/{} values, want {:?}/{}",
                    gh.first_position,
                    g.len(),
                    wh.first_position,
                    w.len()
                ));
            } else {
                let v = want.index.n_vocab.max(1);
                tail_positions = w.len() / v;
                for p in 0..tail_positions {
                    let (gr, wr) = (&g[p * v..(p + 1) * v], &w[p * v..(p + 1) * v]);
                    match diff(gr, wr) {
                        Some(d) => max_abs = max_abs.max(d.max_abs),
                        None => problems.push(format!("NaN on one side at tail row {p}")),
                    }
                    match top1(gr, wr, near_tie) {
                        Top1::Same => {}
                        Top1::NearTie => near_ties += 1,
                        Top1::Different => flips += 1,
                    }
                }
                if tail_positions == 0 {
                    problems.push("empty logits_tail".to_string());
                }
            }
        }
        (Err(e), _) | (_, Err(e)) => problems.push(format!("{id} logits_tail: {e}")),
    }
    let greedy = match (got.greedy(id), want.greedy(id)) {
        (Ok(g), Ok(w)) => check_greedy(id, &g, &w, greedy_len.min(w.tokens.len())).ok(),
        _ => None,
    };
    LongPromptReport {
        case: id.to_string(),
        n_prompt,
        min_prompt,
        tail_positions,
        max_abs,
        flips,
        near_ties,
        greedy,
        pass: problems.is_empty() && flips == 0,
        problems,
    }
}

/// The prompt-cache probe check (L3): a hit happened, and it changed nothing (warm logits within
/// the logit bar of the cold run, same greedy continuation).
pub fn check_prompt_cache(p: &crate::golden::PromptCacheProbe, max_abs_logit: f32) -> bool {
    p.reused_tokens > 0
        && p.reused_tokens <= p.prompt_tokens
        && p.max_abs_logit_warm_vs_cold <= max_abs_logit
        && p.greedy_identical
}

/// The verdict of a rule over a whole prompt set.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SuiteReport {
    pub rule: Rule,
    pub got: String,
    pub want: String,
    pub cases: usize,
    pub max_abs: f32,
    pub worst_case: String,
    pub flips: usize,
    pub near_ties: usize,
    pub greedy_identical: usize,
    /// Max decode-step top-k drift over all prompts (reported, not gated).
    pub greedy_top_max_abs: Option<f32>,
    pub pass_tolerance: bool,
    pub pass_top1: bool,
    pub pass_greedy: bool,
    /// Missing or unreadable cases, prompt-set size mismatch, model sha mismatch: any of these fails.
    pub problems: Vec<String>,
    pub pass: bool,
    pub logits: Vec<LogitsReport>,
    pub greedy: Vec<GreedyReport>,
}

impl SuiteReport {
    /// One line for logs: `L2 pass: max|d| 3.1e-3 (en-chat), flips 0, near-ties 1, greedy 10/10`.
    pub fn summary(&self) -> String {
        format!(
            "{} {}: max|dlogit| {:.3e} ({}), top-1 flips {}, near-ties {}, greedy-{} identical {}/{}, decode top-k drift {}{}",
            self.rule.name,
            if self.pass { "PASS" } else { "FAIL" },
            self.max_abs,
            self.worst_case,
            self.flips,
            self.near_ties,
            self.rule.greedy_len,
            self.greedy_identical,
            self.cases,
            self.greedy_top_max_abs
                .map_or("n/a".to_string(), |d| format!("{d:.3e}")),
            if self.problems.is_empty() {
                String::new()
            } else {
                format!(", problems: {}", self.problems.join("; "))
            }
        )
    }

    /// The report without per-position detail (verdict files, summaries).
    pub fn without_detail(&self) -> Self {
        let mut s = self.clone();
        for l in &mut s.logits {
            l.detail.clear();
        }
        s
    }
}

/// Apply `rule` to two dumps (`got` = engine or the second oracle configuration, `want` = the
/// reference). Every case of `want` is compared; the rule's prompt count must match.
pub fn compare_dumps(got: &Dump, want: &Dump, rule: &Rule) -> SuiteReport {
    let mut problems = Vec::new();
    if got.index.model_sha256 != want.index.model_sha256 {
        problems.push(format!(
            "model sha256 differs: got {}, want {}",
            got.index.model_sha256, want.index.model_sha256
        ));
    }
    if got.index.n_vocab != want.index.n_vocab {
        problems.push(format!(
            "n_vocab differs: got {}, want {}",
            got.index.n_vocab, want.index.n_vocab
        ));
    }
    if want.index.cases.len() != rule.prompts {
        problems.push(format!(
            "the reference has {} prompts, rule {} needs exactly {}",
            want.index.cases.len(),
            rule.name,
            rule.prompts
        ));
    }
    let mut logits = Vec::new();
    let mut greedy = Vec::new();
    for c in &want.index.cases {
        let id = c.id.as_str();
        match (got.logits(id), want.logits(id)) {
            (Ok((_, g)), Ok((_, w))) => match check_logits(id, &g, &w, want.index.n_vocab, rule) {
                Ok(r) => logits.push(r),
                Err(e) => problems.push(e.to_string()),
            },
            (Err(e), _) | (_, Err(e)) => problems.push(format!("{id} logits: {e}")),
        }
        match (got.greedy(id), want.greedy(id)) {
            (Ok(g), Ok(w)) => match check_greedy(id, &g, &w, rule.greedy_len) {
                Ok(r) => greedy.push(r),
                Err(e) => problems.push(e.to_string()),
            },
            (Err(e), _) | (_, Err(e)) => problems.push(format!("{id} greedy: {e}")),
        }
    }
    let (max_abs, worst_case) = logits
        .iter()
        .fold(None::<&LogitsReport>, |best, r| match best {
            Some(b) if b.max_abs >= r.max_abs => Some(b),
            _ => Some(r),
        })
        .map_or((0.0, String::new()), |r| (r.max_abs, r.case.clone()));
    let flips = logits.iter().map(|r| r.flips.len()).sum();
    let near_ties = logits.iter().map(|r| r.near_ties.len()).sum();
    let greedy_identical = greedy.iter().filter(|g| g.identical).count();
    let greedy_top_max_abs = greedy
        .iter()
        .filter_map(|g| g.top_max_abs)
        .fold(None, |m: Option<f32>, d| Some(m.map_or(d, |x| x.max(d))));
    let pass_tolerance = logits.iter().all(|r| r.pass_tolerance);
    let pass_top1 = logits.iter().all(|r| r.pass_top1);
    let pass_greedy = greedy_identical >= rule.greedy_min_identical;
    let complete = logits.len() == want.index.cases.len() && greedy.len() == want.index.cases.len();
    SuiteReport {
        rule: *rule,
        got: got.dir.display().to_string(),
        want: want.dir.display().to_string(),
        cases: want.index.cases.len(),
        max_abs,
        worst_case,
        flips,
        near_ties,
        greedy_identical,
        greedy_top_max_abs,
        pass_tolerance,
        pass_top1,
        pass_greedy,
        pass: problems.is_empty() && complete && pass_tolerance && pass_top1 && pass_greedy,
        problems,
        logits,
        greedy,
    }
}

/// The L3 correctness gate as amended on 2026-11-06 (VERIFICATION.md, "L3 reference
/// amendment"). The reference is llama.cpp-hh **CPU** (the L2 reference, which the engine's CPU path
/// matches bit for bit); the tolerance is the band llama.cpp-hh's own CUDA build shows against that
/// CPU build, measured in the same job on the same prompts and positions (rule [`L3`]'s window:
/// 64 positions × 10 prompts, greedy-128). The engine on CUDA passes when, against the CPU dump:
///
/// - (a) per prompt, its max |Δlogit| ≤ llama CUDA's max |Δlogit| on that prompt × (1 + slack), with
///   slack = min([`L3_BAND_SLACK_MAX`], the A/A spread of two llama CUDA runs; see [`l3_band_slack`]);
/// - (b) its top-1 flips (all prompts, near-ties < 1e-3 of the CPU reference excused on both sides)
///   ≤ llama CUDA's flips (+0);
/// - (c) its greedy-128 continuations identical to the CPU's on ≥ llama CUDA's count −
///   [`L3_BAND_GREEDY_MARGIN`] prompts.
///
/// The long-prompt and prompt-cache gates are separate ([`check_long`], [`check_prompt_cache`]). The
/// pre-amendment bar ([`L3`] against the llama CUDA dump) stays a reported number.
pub const L3_BAND_SLACK_MAX: f64 = 0.10;
/// (c): the engine may have this many fewer greedy-128 identities with the CPU than llama CUDA has.
pub const L3_BAND_GREEDY_MARGIN: usize = 1;

/// One prompt's numbers for the band gate (each side compared with the llama.cpp-hh CPU dump).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandCase {
    pub case: String,
    /// Engine CUDA vs llama CPU: max |Δlogit| over the window.
    pub ours_max_abs: f32,
    /// llama CUDA vs llama CPU: max |Δlogit| over the window (the band).
    pub llama_max_abs: f32,
    /// llama CUDA run A vs run B (the A/A), when a second run exists.
    pub aa_max_abs: Option<f32>,
    pub ours_flips: usize,
    pub llama_flips: usize,
    pub ours_greedy_identical: bool,
    pub llama_greedy_identical: bool,
}

/// Per-prompt result of (a).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandCaseVerdict {
    pub case: String,
    pub ours_max_abs: f32,
    pub llama_max_abs: f32,
    /// `llama_max_abs × (1 + slack)`.
    pub limit: f64,
    /// `ours_max_abs / llama_max_abs` (how far into or out of the band; `inf` for a zero band).
    pub ratio: f64,
    pub pass: bool,
}

/// The slack of (a) and where it came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandSlack {
    pub slack: f64,
    /// `aa` (tightened to the measured A/A spread) or `cap` (the A/A spread is ≥ the cap, or no A/A).
    pub source: String,
    /// max over prompts of A/A max |Δlogit| / band — the run-to-run spread relative to the band.
    pub aa_rel_max: Option<f64>,
}

/// Slack for (a): `min(L3_BAND_SLACK_MAX, max_p aa(p) / band(p))`. The A/A max |Δlogit| between two
/// llama CUDA runs bounds how far the band itself can move from run to run (triangle inequality:
/// |band_A − band_B| ≤ aa), so a deterministic CUDA build (aa = 0) gets no slack at all. Without an
/// A/A the cap applies.
pub fn l3_band_slack(cases: &[BandCase]) -> BandSlack {
    let rel: Vec<f64> = cases
        .iter()
        .filter_map(|c| {
            c.aa_max_abs.map(|aa| {
                let (aa, band) = (f64::from(aa), f64::from(c.llama_max_abs));
                if aa == 0.0 {
                    0.0
                } else if band > 0.0 {
                    aa / band
                } else {
                    f64::INFINITY
                }
            })
        })
        .collect();
    if rel.is_empty() {
        return BandSlack {
            slack: L3_BAND_SLACK_MAX,
            source: "cap".into(),
            aa_rel_max: None,
        };
    }
    let m = rel.iter().copied().fold(0.0, f64::max);
    BandSlack {
        slack: m.min(L3_BAND_SLACK_MAX),
        source: if m < L3_BAND_SLACK_MAX { "aa" } else { "cap" }.into(),
        aa_rel_max: Some(m),
    }
}

/// The verdict of the band gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BandReport {
    pub slack: BandSlack,
    pub cases: Vec<BandCaseVerdict>,
    pub ours_flips: usize,
    pub llama_flips: usize,
    pub ours_greedy_identical: usize,
    pub llama_greedy_identical: usize,
    /// (c)'s bar: `llama_greedy_identical − L3_BAND_GREEDY_MARGIN` (saturating).
    pub greedy_min: usize,
    pub prompts: usize,
    pub pass_band: bool,
    pub pass_flips: bool,
    pub pass_greedy: bool,
    /// Missing prompts, incomplete A/A, the comparisons' own problems: any of these fails.
    pub problems: Vec<String>,
    pub pass: bool,
}

impl BandReport {
    /// One line for logs.
    pub fn summary(&self) -> String {
        let worst = self
            .cases
            .iter()
            .max_by(|a, b| a.ratio.total_cmp(&b.ratio))
            .map_or("n/a".to_string(), |c| {
                format!("{} {:.3}/{:.3}", c.case, c.ours_max_abs, c.llama_max_abs)
            });
        format!(
            "L3-band {}: (a) {}/{} prompts within llama CUDA's band x{:.3} (worst ours/band: {worst}); (b) flips {} vs llama {}; (c) greedy-128 = CPU {}/{} vs llama {} (bar {}){}",
            if self.pass { "PASS" } else { "FAIL" },
            self.cases.iter().filter(|c| c.pass).count(),
            self.cases.len(),
            1.0 + self.slack.slack,
            self.ours_flips,
            self.llama_flips,
            self.ours_greedy_identical,
            self.prompts,
            self.llama_greedy_identical,
            self.greedy_min,
            if self.problems.is_empty() {
                String::new()
            } else {
                format!(", problems: {}", self.problems.join("; "))
            }
        )
    }
}

/// Apply (a)-(c) to per-prompt numbers. `prompts` is the required prompt count; `problems` are carried
/// over from the comparisons that produced the numbers (any problem fails).
pub fn judge_l3_band(cases: &[BandCase], prompts: usize, mut problems: Vec<String>) -> BandReport {
    if cases.len() != prompts {
        problems.push(format!(
            "band gate has {} prompts, needs exactly {prompts}",
            cases.len()
        ));
    }
    let with_aa = cases.iter().filter(|c| c.aa_max_abs.is_some()).count();
    if with_aa != 0 && with_aa != cases.len() {
        problems.push(format!("A/A covers {with_aa} of {} prompts", cases.len()));
    }
    let slack = l3_band_slack(cases);
    let verdicts: Vec<BandCaseVerdict> = cases
        .iter()
        .map(|c| {
            let (ours, band) = (f64::from(c.ours_max_abs), f64::from(c.llama_max_abs));
            let limit = band * (1.0 + slack.slack);
            BandCaseVerdict {
                case: c.case.clone(),
                ours_max_abs: c.ours_max_abs,
                llama_max_abs: c.llama_max_abs,
                limit,
                ratio: if band > 0.0 {
                    ours / band
                } else if ours == 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                },
                pass: ours.is_finite() && ours <= limit,
            }
        })
        .collect();
    let ours_flips = cases.iter().map(|c| c.ours_flips).sum();
    let llama_flips = cases.iter().map(|c| c.llama_flips).sum();
    let ours_greedy_identical = cases.iter().filter(|c| c.ours_greedy_identical).count();
    let llama_greedy_identical = cases.iter().filter(|c| c.llama_greedy_identical).count();
    let greedy_min = llama_greedy_identical.saturating_sub(L3_BAND_GREEDY_MARGIN);
    let pass_band = !verdicts.is_empty() && verdicts.iter().all(|v| v.pass);
    let pass_flips = ours_flips <= llama_flips;
    let pass_greedy = ours_greedy_identical >= greedy_min;
    BandReport {
        slack,
        cases: verdicts,
        ours_flips,
        llama_flips,
        ours_greedy_identical,
        llama_greedy_identical,
        greedy_min,
        prompts,
        pass_band,
        pass_flips,
        pass_greedy,
        pass: problems.is_empty() && pass_band && pass_flips && pass_greedy,
        problems,
    }
}

/// The band gate's inputs and verdict from dumps: the three suites it was computed from (without
/// per-position detail) and the verdict.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BandEvidence {
    pub band: BandReport,
    pub ours_vs_cpu: SuiteReport,
    pub llama_cuda_vs_cpu: SuiteReport,
    pub llama_cuda_aa: Option<SuiteReport>,
}

/// Compute the band gate from dumps of the same job: `engine` (CUDA), `llama_cuda` (run A),
/// `llama_cuda_aa` (run B, optional), `cpu` (llama.cpp-hh CPU, the reference). `rule` supplies the
/// window (positions, greedy length, near-tie, prompt count; [`L3`] in production); its logit bar is
/// not used. The CPU dump must say backend `cpu` and the llama CUDA dumps backend `cuda`.
pub fn compare_l3_band(
    engine: &Dump,
    llama_cuda: &Dump,
    llama_cuda_aa: Option<&Dump>,
    cpu: &Dump,
    rule: &Rule,
) -> BandEvidence {
    let mut problems = Vec::new();
    if cpu.index.build.backend != "cpu" {
        problems.push(format!(
            "the reference {} is backend {:?}, not cpu",
            cpu.dir.display(),
            cpu.index.build.backend
        ));
    }
    for d in std::iter::once(llama_cuda).chain(llama_cuda_aa) {
        if d.index.build.backend != "cuda" {
            problems.push(format!(
                "llama CUDA dump {} is backend {:?}, not cuda",
                d.dir.display(),
                d.index.build.backend
            ));
        }
    }
    let ours = compare_dumps(engine, cpu, rule).without_detail();
    let llama = compare_dumps(llama_cuda, cpu, rule).without_detail();
    let aa = llama_cuda_aa.map(|b| compare_dumps(b, llama_cuda, rule).without_detail());
    for (tag, s) in [
        ("engine vs cpu", Some(&ours)),
        ("llama cuda vs cpu", Some(&llama)),
        ("llama cuda A/A", aa.as_ref()),
    ] {
        if let Some(s) = s {
            problems.extend(s.problems.iter().map(|p| format!("{tag}: {p}")));
        }
    }
    let mut cases = Vec::new();
    for c in &cpu.index.cases {
        let id = c.id.as_str();
        let lg = |s: &SuiteReport| s.logits.iter().find(|r| r.case == id).cloned();
        let gr = |s: &SuiteReport| s.greedy.iter().find(|r| r.case == id).map(|g| g.identical);
        match (lg(&ours), lg(&llama), gr(&ours), gr(&llama)) {
            (Some(o), Some(l), Some(og), Some(lgr)) => {
                let aa_max = aa.as_ref().and_then(lg).map(|r| r.max_abs);
                if aa.is_some() && aa_max.is_none() {
                    problems.push(format!("{id}: no A/A logits"));
                }
                cases.push(BandCase {
                    case: id.to_string(),
                    ours_max_abs: o.max_abs,
                    llama_max_abs: l.max_abs,
                    aa_max_abs: aa_max,
                    ours_flips: o.flips.len(),
                    llama_flips: l.flips.len(),
                    ours_greedy_identical: og,
                    llama_greedy_identical: lgr,
                });
            }
            _ => problems.push(format!("{id}: a logits or greedy comparison is missing")),
        }
    }
    BandEvidence {
        band: judge_l3_band(&cases, rule.prompts, problems),
        ours_vs_cpu: ours,
        llama_cuda_vs_cpu: llama,
        llama_cuda_aa: aa,
    }
}

/// konyok M4-C7 `quality.sh`: the numerics bar of a Fast path against a reference dump (the
/// llama.cpp refs, or the M0 dump): mean KL(want ‖ got) over every logits position of every case
/// ≤ `max_kl` and top-1 agreement ≥ `min_top1`; greedy agreement (identical greedy continuations,
/// when both dumps carry them) is reported, not gated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityReport {
    pub positions: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    /// Share of positions whose argmax agrees.
    pub top1: f64,
    /// Cases with greedy records on both sides, and how many of them are identical.
    pub greedy_cases: usize,
    pub greedy_identical: usize,
    pub pass: bool,
    pub problems: Vec<String>,
}

impl QualityReport {
    pub fn summary(&self) -> String {
        format!(
            "quality: {} positions, mean KL {:.5} (max {:.5}), top-1 {:.2} %, greedy {}/{} identical: {}",
            self.positions,
            self.mean_kl,
            self.max_kl,
            100.0 * self.top1,
            self.greedy_identical,
            self.greedy_cases,
            if self.pass { "PASS" } else { "FAIL" }
        )
    }
}

/// log-softmax of one row (in f64).
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let m = row
        .iter()
        .fold(f64::NEG_INFINITY, |a, &x| a.max(f64::from(x)));
    let z: f64 = row.iter().map(|&x| (f64::from(x) - m).exp()).sum();
    let lz = m + z.ln();
    row.iter().map(|&x| f64::from(x) - lz).collect()
}

/// KL(want ‖ got) and top-1 agreement per position of `[rows, n_vocab]` logits.
pub fn kl_rows(got: &[f32], want: &[f32], n_vocab: usize) -> Result<Vec<(f64, bool)>> {
    if n_vocab == 0 || got.len() != want.len() || !want.len().is_multiple_of(n_vocab) {
        return Err(Error::InvalidInput(format!(
            "kl: shapes differ ({} vs {} values, n_vocab {n_vocab})",
            got.len(),
            want.len()
        )));
    }
    Ok(got
        .chunks(n_vocab)
        .zip(want.chunks(n_vocab))
        .map(|(g, w)| {
            let (lg, lw) = (log_softmax(g), log_softmax(w));
            let kl: f64 = lw.iter().zip(&lg).map(|(a, b)| a.exp() * (a - b)).sum();
            (kl.max(0.0), argmax(g).0 == argmax(w).0)
        })
        .collect())
}

/// [`QualityReport`] of dump `got` against reference `want` over the reference's cases.
pub fn quality_dumps(got: &Dump, want: &Dump, max_kl: f64, min_top1: f64) -> QualityReport {
    let mut problems = Vec::new();
    if got.index.n_vocab != want.index.n_vocab {
        problems.push(format!(
            "n_vocab differs: got {}, want {}",
            got.index.n_vocab, want.index.n_vocab
        ));
    }
    let (mut kls, mut agree) = (Vec::new(), 0usize);
    let (mut gc, mut gi) = (0usize, 0usize);
    for c in &want.index.cases {
        let id = c.id.as_str();
        match (got.logits(id), want.logits(id)) {
            (Ok((_, g)), Ok((_, w))) => match kl_rows(&g, &w, want.index.n_vocab) {
                Ok(v) => {
                    for (k, a) in v {
                        kls.push(k);
                        agree += usize::from(a);
                    }
                }
                Err(e) => problems.push(format!("{id}: {e}")),
            },
            (Err(e), _) | (_, Err(e)) => problems.push(format!("{id}: {e}")),
        }
        if let (Ok(g), Ok(w)) = (got.greedy(id), want.greedy(id)) {
            gc += 1;
            gi += usize::from(g.tokens == w.tokens);
        }
    }
    let n = kls.len();
    let mean_kl = if n == 0 {
        f64::INFINITY
    } else {
        kls.iter().sum::<f64>() / n as f64
    };
    let max = kls.iter().fold(0f64, |a, &b| a.max(b));
    let top1 = if n == 0 { 0.0 } else { agree as f64 / n as f64 };
    if n == 0 {
        problems.push("no logits positions compared".into());
    }
    let pass = problems.is_empty() && mean_kl <= max_kl && top1 >= min_top1;
    QualityReport {
        positions: n,
        mean_kl,
        max_kl: max,
        top1,
        greedy_cases: gc,
        greedy_identical: gi,
        pass,
        problems,
    }
}

/// `build` fields of a dump's `index.json` that record the host environment the dump was made
/// in, not anything the dump depends on: `rayon_threads` is `RAYON_NUM_THREADS` copied verbatim
/// (konyok `dump` provenance). [`same_dumps`] leaves them out of the comparison and reports a
/// difference in them as information only.
pub const HOST_ONLY_BUILD_FIELDS: &[&str] = &["rayon_threads"];

/// Result of [`same_dumps`]: are two dump directories bit-identical, ignoring `timing.json` and
/// [`HOST_ONLY_BUILD_FIELDS`]?
#[derive(Debug, Clone, PartialEq)]
pub struct SameReport {
    pub same: bool,
    /// Files compared in `a`.
    pub files: usize,
    /// Per-file digests that differ: `(name_a, sha_a, name_b, sha_b)` (paired in name order).
    pub differing: Vec<(String, String, String, String)>,
    /// Host-only fields that differ, e.g. `build.rayon_threads: "4" vs "6" (host env, not compared)`.
    pub info: Vec<String>,
}

fn host_only_values(v: &serde_json::Value) -> Vec<(&'static str, serde_json::Value)> {
    HOST_ONLY_BUILD_FIELDS
        .iter()
        .map(|&k| (k, v["build"].get(k).cloned().unwrap_or_default()))
        .collect()
}

/// Digest of `index.json` with the [`HOST_ONLY_BUILD_FIELDS`] removed; `None` when it is not a
/// JSON object (then the raw-bytes digest stands).
fn normalized_index(bytes: &[u8]) -> Option<(String, serde_json::Value)> {
    use sha2::{Digest, Sha256};
    let mut v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let orig = v.clone();
    if let Some(b) = v.get_mut("build").and_then(|b| b.as_object_mut()) {
        for k in HOST_ONLY_BUILD_FIELDS {
            b.shift_remove(*k);
        }
    }
    let norm = serde_json::to_vec(&v).ok()?;
    Some((format!("{:x}", Sha256::digest(&norm)), orig))
}

/// `konyok-golden same`: two dump directories are the same when every file but `timing.json` is
/// bit-identical, except that `index.json` is compared without [`HOST_ONLY_BUILD_FIELDS`].
pub fn same_dumps(a: &std::path::Path, b: &std::path::Path) -> Result<SameReport> {
    let mut da = crate::golden::digest_dir(a)?;
    let mut db = crate::golden::digest_dir(b)?;
    let read = |dir: &std::path::Path| -> Result<Option<Vec<u8>>> {
        let p = dir.join("index.json");
        if !p.is_file() {
            return Ok(None);
        }
        std::fs::read(&p)
            .map(Some)
            .map_err(|e| Error::io(p.display().to_string(), e))
    };
    let mut info = Vec::new();
    if let (Some(ia), Some(ib)) = (read(a)?, read(b)?)
        && let (Some((ha, va)), Some((hb, vb))) = (normalized_index(&ia), normalized_index(&ib))
    {
        for (d, h) in [(&mut da, ha), (&mut db, hb)] {
            if let Some(e) = d.iter_mut().find(|(n, _)| n == "index.json") {
                e.1 = h;
            }
        }
        for ((k, x), (_, y)) in host_only_values(&va).into_iter().zip(host_only_values(&vb)) {
            if x != y {
                info.push(format!("build.{k}: {x} vs {y} (host env, not compared)"));
            }
        }
    }
    let same = !da.is_empty() && da == db;
    let mut differing: Vec<_> = da
        .iter()
        .zip(&db)
        .filter(|(x, y)| x != y)
        .map(|(x, y)| (x.0.clone(), x.1.clone(), y.0.clone(), y.1.clone()))
        .collect();
    if !same && differing.is_empty() && da.len() != db.len() {
        differing.push((
            format!("{} files", da.len()),
            String::new(),
            format!("{} files", db.len()),
            String::new(),
        ));
    }
    Ok(SameReport {
        same,
        files: da.len(),
        differing,
        info,
    })
}

#[cfg(test)]
mod quality_tests {
    use super::kl_rows;

    #[test]
    fn kl_is_zero_on_equal_rows_and_positive_otherwise() {
        let w = [1.0f32, 2.0, 3.0, 0.5, 0.5, 0.1];
        let v = kl_rows(&w, &w, 3).unwrap();
        assert!(v.iter().all(|&(k, a)| k.abs() < 1e-12 && a));
        let g = [1.0f32, 3.0, 2.0, 0.5, 0.5, 0.1];
        let v = kl_rows(&g, &w, 3).unwrap();
        assert!(v[0].0 > 0.01 && !v[0].1);
        assert!(v[1].0 < 1e-12 && v[1].1);
        assert!(kl_rows(&g, &w[..3], 3).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::tests::{tmpdir, write_dump};

    #[test]
    fn diffs_and_ties() {
        let r = diff(&[1.0, 2.0, 3.5], &[1.0, 2.5, 3.0]).unwrap();
        assert_eq!(r.max_abs, 0.5);
        assert_eq!(r.argmax_abs, 1);
        assert!(diff(&[1.0], &[1.0, 2.0]).is_none());
        assert!(diff(&[f32::NAN], &[1.0]).is_none());
        assert_eq!(diff(&[f32::NAN], &[f32::NAN]).unwrap().max_abs, 0.0);
        assert_eq!(
            diff(&[f32::INFINITY], &[f32::INFINITY]).unwrap().max_abs,
            0.0
        );
        assert_eq!(
            diff(&[f32::INFINITY], &[1.0]).unwrap().max_abs,
            f32::INFINITY
        );
        assert_eq!(
            diff(&[f32::INFINITY], &[f32::NEG_INFINITY])
                .unwrap()
                .max_abs,
            f32::INFINITY
        );
        assert_eq!(top1(&[0.0, 1.0], &[0.0, 1.0], 1e-3), Top1::Same);
        assert_eq!(top1(&[1.0, 0.0], &[0.9999, 1.0], 1e-3), Top1::NearTie);
        assert_eq!(top1(&[1.0, 0.0], &[0.0, 1.0], 1e-3), Top1::Different);
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(argmax(&[1.0, 3.0, 3.0]).0, 1);
        assert_eq!(top_gap(&[1.0, 3.0, 3.0]), 0.0);
    }

    #[test]
    fn rules_are_the_definition_of_done() {
        assert_eq!((L2.positions, L2.greedy_len), (32, 32));
        assert_eq!((L3.positions, L3.greedy_len), (64, 128));
        for r in [L2, L3, SPIKE] {
            assert_eq!(r.max_abs_logit, 2e-2);
            assert_eq!(r.near_tie, 1e-3);
            assert_eq!((r.greedy_min_identical, r.prompts), (9, 10));
        }
        assert_eq!(rule("L3"), Some(L3));
        assert_eq!(rule("x"), None);
    }

    fn rows(n: usize, v: usize, f: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        (0..n * v).map(|i| f(i / v, i % v)).collect()
    }

    #[test]
    fn logits_rule() {
        let r = Rule { positions: 3, ..L2 };
        let want = rows(4, 5, |p, t| (p * 7 + t * 3) as f32 % 5.0);
        let rep = check_logits("c", &want, &want, 5, &r).unwrap();
        assert!(rep.pass_tolerance && rep.pass_top1 && rep.max_abs == 0.0);
        let mut got = want.clone();
        got[2] += 0.019;
        got[3 * 5] += 5.0;
        let rep = check_logits("c", &got, &want, 5, &r).unwrap();
        assert!(rep.pass_tolerance, "{rep:?}");
        assert!((rep.max_abs - 0.019).abs() < 1e-6);
        assert_eq!(rep.worst_position, 0);
        got[5 + 1] += 0.03;
        let rep = check_logits("c", &got, &want, 5, &r).unwrap();
        assert!(!rep.pass_tolerance);
        assert_eq!(rep.worst_position, 1);
        let mut got = want.clone();
        let (wi, _) = argmax(&want[..5]);
        got[wi] -= 10.0;
        let rep = check_logits("c", &got, &want, 5, &r).unwrap();
        assert_eq!(rep.flips, vec![0]);
        assert!(!rep.pass_top1);
        assert!(check_logits("c", &want[..10], &want[..10], 5, &r).is_err());
        assert!(check_logits("c", &want[..14], &want, 5, &r).is_err());
        let mut nan = want.clone();
        nan[1] = f32::NAN;
        assert!(check_logits("c", &nan, &want, 5, &r).is_err());
    }

    #[test]
    fn near_tie_flip_is_excused_and_documented() {
        let r = Rule { positions: 1, ..L2 };
        let want = vec![0.0, 2.0, 2.0005, -1.0];
        let got = vec![0.0, 2.0004, 2.0001, -1.0];
        let rep = check_logits("c", &got, &want, 4, &r).unwrap();
        assert_eq!(rep.near_ties, vec![0]);
        assert!(rep.flips.is_empty() && rep.pass_top1 && rep.pass_tolerance);
        assert!(rep.min_want_gap < 1e-3);
    }

    fn rec(prompt: &[u32], toks: &[u32]) -> GreedyRecord {
        GreedyRecord {
            prompt_tokens: prompt.to_vec(),
            tokens: toks.to_vec(),
            top: toks.iter().map(|&t| vec![(t, 2.0), (t + 1, 1.5)]).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn greedy_rule() {
        let w = rec(&[1, 2], &[5, 6, 7, 8]);
        let g = check_greedy("c", &rec(&[1, 2], &[5, 6, 7, 9]), &w, 3).unwrap();
        assert!(g.identical && g.common_prefix == 3);
        let g = check_greedy("c", &rec(&[1, 2], &[5, 9, 7, 8]), &w, 4).unwrap();
        assert!(!g.identical);
        assert_eq!(g.common_prefix, 1);
        assert_eq!(g.want_gap_at_divergence, Some(0.5));
        assert_eq!(g.top_max_abs, Some(0.0));
        let mut drift = rec(&[1, 2], &[5, 6, 7, 8]);
        drift.top[2][1].1 += 0.25;
        assert_eq!(greedy_top_drift(&drift, &w, 4), Some(0.25));
        assert_eq!(greedy_top_drift(&drift, &w, 2), Some(0.0));
        assert!(
            !check_greedy("c", &rec(&[1, 2], &[5, 6]), &w, 4)
                .unwrap()
                .identical
        );
        assert!(check_greedy("c", &w, &rec(&[1, 2], &[5]), 4).is_err());
        let g = check_greedy("c", &rec(&[1, 3], &[5, 6, 7, 8]), &w, 4).unwrap();
        assert!(g.prompt_mismatch && !g.identical);
    }

    #[test]
    fn speed_rule() {
        assert!(check_speed(2.0, 10.0, 0.2).pass);
        assert!(!check_speed(1.9, 10.0, 0.2).pass);
        assert!(!check_speed(1.0, 0.0, 0.2).pass);
    }

    #[test]
    fn dumps_compare_end_to_end() {
        let base = tmpdir("cmp");
        let rule = Rule {
            positions: 2,
            greedy_len: 3,
            prompts: 1,
            greedy_min_identical: 1,
            ..L2
        };
        let want = vec![vec![0.0, 1.0, 2.0], vec![3.0, 2.0, 1.0]];
        write_dump(&base.join("want"), &want, &[5, 6, 7], 10.0);
        write_dump(&base.join("same"), &want, &[5, 6, 7], 3.0);
        let mut off = want.clone();
        off[1][0] = 3.5;
        write_dump(&base.join("off"), &off, &[5, 6, 8], 3.0);
        let w = Dump::open(&base.join("want")).unwrap();
        let ok = compare_dumps(&Dump::open(&base.join("same")).unwrap(), &w, &rule);
        assert!(ok.pass, "{}", ok.summary());
        assert!(ok.summary().contains("PASS"));
        let bad = compare_dumps(&Dump::open(&base.join("off")).unwrap(), &w, &rule);
        assert!(!bad.pass && !bad.pass_tolerance && !bad.pass_greedy);
        assert_eq!(bad.worst_case, "p");
        assert!(bad.without_detail().logits[0].detail.is_empty());
        let r = compare_dumps(&Dump::open(&base.join("same")).unwrap(), &w, &L2);
        assert!(!r.pass && !r.problems.is_empty());
        std::fs::remove_dir_all(&base).unwrap();
    }

    fn bc(case: &str, ours: f32, llama: f32, aa: Option<f32>) -> BandCase {
        BandCase {
            case: case.into(),
            ours_max_abs: ours,
            llama_max_abs: llama,
            aa_max_abs: aa,
            ours_flips: 0,
            llama_flips: 0,
            ours_greedy_identical: true,
            llama_greedy_identical: true,
        }
    }

    fn ten(f: impl Fn(usize) -> BandCase) -> Vec<BandCase> {
        (0..10).map(f).collect()
    }

    #[test]
    fn band_slack_is_capped_and_tightened_by_the_aa() {
        let s = l3_band_slack(&ten(|i| bc(&format!("p{i}"), 0.1, 0.2, None)));
        assert_eq!(
            (s.slack, s.source.as_str(), s.aa_rel_max),
            (0.10, "cap", None)
        );
        let s = l3_band_slack(&ten(|i| bc(&format!("p{i}"), 0.1, 0.2, Some(0.0))));
        assert_eq!((s.slack, s.source.as_str()), (0.0, "aa"));
        let s = l3_band_slack(&ten(|i| {
            bc(
                &format!("p{i}"),
                0.1,
                0.25,
                Some(if i == 3 { 0.01 } else { 0.001 }),
            )
        }));
        assert!((s.slack - 0.04).abs() < 1e-6 && s.source == "aa", "{s:?}");
        let s = l3_band_slack(&ten(|i| bc(&format!("p{i}"), 0.1, 0.2, Some(0.05))));
        assert_eq!((s.slack, s.source.as_str()), (0.10, "cap"));
        let s = l3_band_slack(&[bc("p", 0.0, 0.0, Some(0.1))]);
        assert_eq!(s.slack, 0.10);
    }

    #[test]
    fn band_rule_a_per_prompt_logits() {
        let r = judge_l3_band(&ten(|i| bc(&format!("p{i}"), 0.20, 0.20, None)), 10, vec![]);
        assert!(r.pass && r.pass_band, "{}", r.summary());
        let at = ten(|i| {
            bc(
                &format!("p{i}"),
                if i == 5 { 0.22 } else { 0.1 },
                0.20,
                None,
            )
        });
        assert!(judge_l3_band(&at, 10, vec![]).pass_band);
        let over = ten(|i| {
            bc(
                &format!("p{i}"),
                if i == 5 { 0.2201 } else { 0.1 },
                0.20,
                None,
            )
        });
        let r = judge_l3_band(&over, 10, vec![]);
        assert!(!r.pass && !r.pass_band && r.pass_flips && r.pass_greedy);
        assert_eq!(r.cases.iter().filter(|c| !c.pass).count(), 1);
        assert!(r.summary().contains("FAIL") && r.summary().contains("p5"));
        let mixed = ten(|i| {
            bc(
                &format!("p{i}"),
                0.2,
                if i == 0 { 0.15 } else { 0.45 },
                None,
            )
        });
        assert!(!judge_l3_band(&mixed, 10, vec![]).pass_band);
        let tight = ten(|i| {
            bc(
                &format!("p{i}"),
                if i == 0 { 0.202 } else { 0.1 },
                0.20,
                Some(0.0),
            )
        });
        let r = judge_l3_band(&tight, 10, vec![]);
        assert!(!r.pass_band && r.slack.slack == 0.0);
        let bad = ten(|i| {
            bc(
                &format!("p{i}"),
                if i == 0 { f32::INFINITY } else { 0.1 },
                0.2,
                None,
            )
        });
        assert!(!judge_l3_band(&bad, 10, vec![]).pass);
    }

    #[test]
    fn band_rule_b_flips_and_c_greedy() {
        let mk = |of: usize, lf: usize, og: usize, lg: usize| {
            ten(|i| BandCase {
                ours_flips: usize::from(i < of),
                llama_flips: usize::from(i < lf),
                ours_greedy_identical: i < og,
                llama_greedy_identical: i < lg,
                ..bc(&format!("p{i}"), 0.1, 0.2, None)
            })
        };
        assert!(judge_l3_band(&mk(2, 2, 10, 10), 10, vec![]).pass);
        assert!(judge_l3_band(&mk(0, 3, 10, 10), 10, vec![]).pass_flips);
        let r = judge_l3_band(&mk(3, 2, 10, 10), 10, vec![]);
        assert!(!r.pass && !r.pass_flips);
        assert!(judge_l3_band(&mk(0, 0, 4, 5), 10, vec![]).pass_greedy);
        let r = judge_l3_band(&mk(0, 0, 3, 5), 10, vec![]);
        assert!(!r.pass && !r.pass_greedy && r.greedy_min == 4);
        assert!(judge_l3_band(&mk(0, 0, 0, 0), 10, vec![]).pass_greedy);
        assert!(judge_l3_band(&mk(0, 0, 0, 1), 10, vec![]).pass_greedy);
    }

    #[test]
    fn band_rule_problems_fail() {
        let ok = ten(|i| bc(&format!("p{i}"), 0.1, 0.2, None));
        assert!(
            !judge_l3_band(&ok[..9], 10, vec![]).pass,
            "a missing prompt"
        );
        assert!(
            !judge_l3_band(&ok, 10, vec!["x".into()]).pass,
            "a carried problem"
        );
        let mut part = ok.clone();
        part[0].aa_max_abs = Some(0.0);
        let r = judge_l3_band(&part, 10, vec![]);
        assert!(!r.pass && r.problems.iter().any(|p| p.contains("A/A")));
        assert!(
            !judge_l3_band(&[], 0, vec![]).pass,
            "nothing compared is no pass"
        );
    }

    fn set_backend(dir: &std::path::Path, backend: &str) {
        let p = dir.join("index.json");
        let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        v["build"]["backend"] = backend.into();
        std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
    }

    #[test]
    fn band_from_dumps_end_to_end() {
        let base = tmpdir("band");
        let rule = Rule {
            positions: 2,
            greedy_len: 3,
            prompts: 1,
            greedy_min_identical: 1,
            ..L3
        };
        let cpu = vec![vec![0.0, 1.0, 2.0], vec![3.0, 2.0, 1.0]];
        let shift = |d: f32| {
            let mut r = cpu.clone();
            r[1][2] += d;
            r
        };
        write_dump(&base.join("cpu"), &cpu, &[5, 6, 7], 1.0);
        write_dump(&base.join("llama"), &shift(0.3), &[5, 6, 7], 50.0);
        write_dump(&base.join("llama-aa"), &shift(0.3), &[5, 6, 7], 50.0);
        write_dump(&base.join("inside"), &shift(0.32), &[5, 6, 7], 3.0);
        write_dump(&base.join("outside"), &shift(0.34), &[5, 6, 7], 3.0);
        for d in ["llama", "llama-aa"] {
            set_backend(&base.join(d), "cuda");
        }
        let open = |n: &str| Dump::open(&base.join(n)).unwrap();
        let (c, l, aa) = (open("cpu"), open("llama"), open("llama-aa"));
        let e = compare_l3_band(&open("inside"), &l, None, &c, &rule);
        assert!(e.band.pass, "{}", e.band.summary());
        assert!(
            !compare_l3_band(&open("outside"), &l, None, &c, &rule)
                .band
                .pass
        );
        let e = compare_l3_band(&open("inside"), &l, Some(&aa), &c, &rule);
        assert_eq!(e.band.slack.slack, 0.0);
        assert!(!e.band.pass && !e.band.pass_band);
        assert!(!e.ours_vs_cpu.pass_tolerance);
        let e = compare_l3_band(&open("inside"), &c, None, &l, &rule);
        assert!(
            !e.band.pass && e.band.problems.len() >= 2,
            "{:?}",
            e.band.problems
        );
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn same_ignores_host_only_build_fields() {
        let base = tmpdir("same-host");
        let logits = vec![vec![0.0, 1.0, 2.0], vec![3.0, 2.0, 1.0]];
        for d in ["a", "b", "c"] {
            write_dump(&base.join(d), &logits, &[5, 6, 7], 1.0);
        }
        let set = |d: &str, k: &str, v: serde_json::Value| {
            let p = base.join(d).join("index.json");
            let mut j: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
            j["build"][k] = v;
            std::fs::write(&p, serde_json::to_vec(&j).unwrap()).unwrap();
        };
        set("a", "rayon_threads", "4".into());
        set("b", "rayon_threads", "6".into());
        set("c", "rayon_threads", "4".into());
        set("c", "backend", "cuda".into());
        let r = same_dumps(&base.join("a"), &base.join("b")).unwrap();
        assert!(r.same, "{r:?}");
        assert!(r.differing.is_empty());
        assert_eq!(r.info.len(), 1);
        assert!(r.info[0].contains("rayon_threads"), "{:?}", r.info);
        let r = same_dumps(&base.join("a"), &base.join("c")).unwrap();
        assert!(!r.same, "a real build field differs");
        assert_eq!(r.differing.len(), 1);
        assert_eq!(r.differing[0].0, "index.json");
        assert!(r.info.is_empty());
        std::fs::remove_dir_all(&base).unwrap();
    }
}
