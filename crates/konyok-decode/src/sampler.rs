// SPDX-License-Identifier: Apache-2.0

//! Sampling: llama.cpp's default chain, stage by stage, with llama.cpp's arithmetic.
//!
//! [`Sampler::sample`] runs, on host logits of one position:
//! 1. the constraint mask (if any): disallowed tokens are removed from the candidates (llama.cpp's
//!    `grammar_first` order); a mask that allows exactly one token *forces* it (no stage, no draw);
//! 2. greedy (`temperature <= 0`): the [`SamplerStage`]s that only rescale logits (`penalties`), then
//!    an exact argmax, lowest id on ties — no random draw;
//! 3. otherwise the stages in `params.samplers` order (default `penalties → top_k → top_p → min_p →
//!    temperature`, which is `common_sampler`'s default chain with its disabled-by-default stages —
//!    dry, top_n_sigma, typ_p, xtc — left out) and the seeded draw of llama.cpp's `dist` sampler:
//!    `p = expf(l − max)`, `Σ` in `double`, one `std::uniform_real_distribution<double>` draw from
//!    `std::mt19937(seed)` ([`crate::rng`]), the first candidate whose running sum reaches `Σ·u`.
//!
//! Penalty history is the prompt plus every accepted token (llama-server accepts the prompt into the
//! sampler at slot init). `logprob`/`top_logprobs` are taken from the *raw* logits (before the mask and
//! the stages), as llama-server's default `post_sampling_probs = false` does.
//!
//! Golden-tested against llama.cpp-hh's own sampler objects on generated logits
//! (`golden/decode/sampler-chain.json`, `tools/sampler-golden`): identical candidates, probabilities
//! within 1e-6 and identical draws for the same seed.

use crate::candidates::{Candidates, TokenData};
use crate::constraint::TokenMask;
use crate::rng::{DEFAULT_SEED, Mt19937, random_seed};
use konyok_core::{Error, Plugin, Result, declare_registry, register};
use konyok_tokenizer::TokenId;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Per-request sampling parameters. Defaults are llama.cpp's (`common_params_sampling`); the server
/// layers the model's GGUF `general.sampling.*` defaults, a variant's params and the request on top.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingParams {
    /// `<= 0` = greedy.
    pub temperature: f32,
    /// `<= 0` = off.
    pub top_k: i32,
    /// `>= 1` = off.
    pub top_p: f32,
    /// `<= 0` = off.
    pub min_p: f32,
    /// Keep at least this many candidates in top-p / min-p.
    pub min_keep: usize,
    /// 1.0 = off.
    pub repeat_penalty: f32,
    /// Tokens of history the penalties look at; 0 = off, -1 = the whole history.
    pub repeat_last_n: i32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// `None` = random (llama.cpp's `LLAMA_DEFAULT_SEED`).
    pub seed: Option<u32>,
    /// Stage ids in order (see [`SamplerStageRegistry`]).
    pub samplers: Vec<String>,
    /// Return the chosen token's logprob.
    pub logprobs: bool,
    /// Also return this many most likely tokens per position (OpenAI `top_logprobs`, ≤ 20).
    pub top_logprobs: usize,
    /// Tokens never chosen: their logits are -inf before every stage (llama.cpp's logit bias of
    /// -inf, which its server's `ignore_eos` sets for the end-of-generation tokens).
    pub ban: Vec<TokenId>,
}

/// llama.cpp's default sampler order (the stages that are not no-ops at their defaults).
pub const DEFAULT_SAMPLERS: [&str; 5] = ["penalties", "top_k", "top_p", "min_p", "temperature"];

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            min_keep: 0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            samplers: DEFAULT_SAMPLERS.iter().map(|s| s.to_string()).collect(),
            logprobs: false,
            top_logprobs: 0,
            ban: Vec::new(),
        }
    }
}

impl SamplingParams {
    /// Greedy decoding (golden runs).
    pub fn greedy() -> Self {
        SamplingParams {
            temperature: 0.0,
            ..Default::default()
        }
    }

    /// Range checks (OpenAI's documented ranges where they exist).
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidInput(m));
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return bad(format!("temperature {} must be >= 0", self.temperature));
        }
        if !self.top_p.is_finite() || self.top_p < 0.0 {
            return bad(format!("top_p {} must be >= 0", self.top_p));
        }
        if !self.min_p.is_finite() {
            return bad(format!("min_p {} must be finite", self.min_p));
        }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty <= 0.0 {
            return bad(format!(
                "repeat_penalty {} must be > 0",
                self.repeat_penalty
            ));
        }
        if !self.presence_penalty.is_finite() || !self.frequency_penalty.is_finite() {
            return bad("presence/frequency penalties must be finite".into());
        }
        if self.repeat_last_n < -1 {
            return bad(format!(
                "repeat_last_n {} must be >= -1",
                self.repeat_last_n
            ));
        }
        if self.top_logprobs > 20 {
            return bad(format!("top_logprobs {} must be <= 20", self.top_logprobs));
        }
        for s in &self.samplers {
            if SamplerStageRegistry::require(s).is_err() {
                return bad(format!(
                    "unknown sampler stage {s:?} (stages: {:?})",
                    SamplerStageRegistry::ids()
                ));
            }
        }
        Ok(())
    }

    /// The penalties stage is a no-op.
    pub fn penalties_off(&self) -> bool {
        self.penalties_disabled()
    }

    fn penalties_disabled(&self) -> bool {
        self.repeat_last_n == 0
            || (self.repeat_penalty == 1.0
                && self.frequency_penalty == 0.0
                && self.presence_penalty == 0.0)
    }
}

/// Exact argmax with the lowest id winning ties (llama.cpp greedy picks the first max too).
/// `None` for an empty slice or all-NaN logits.
///
/// Two passes so the first one vectorises (a vocabulary of 248k took ~0.33 ms per decode step
/// on the Linux Vulkan box as one branchy pass): the maximum over 8 independent lanes (`f32::max` skips NaN), then
/// the first index holding it (`==`, so ±0 ties go to the lower id as before).
pub fn argmax(logits: &[f32]) -> Option<TokenId> {
    let mut lanes = [f32::NEG_INFINITY; 8];
    let (chunks, rest) = logits.as_chunks::<8>();
    for c in chunks {
        for (m, &v) in lanes.iter_mut().zip(c) {
            *m = m.max(v);
        }
    }
    let best = rest
        .iter()
        .chain(lanes.iter())
        .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let i = logits.iter().position(|&v| v == best)?;
    TokenId::try_from(i).ok()
}

/// What a stage may read: the parameters and the token history (prompt + accepted tokens).
#[derive(Debug, Clone, Copy)]
pub struct StageCtx<'a> {
    pub params: &'a SamplingParams,
    pub history: &'a [TokenId],
}

/// One stage of a sampler chain, working on the host candidate array.
pub trait SamplerStage: Plugin {
    /// Transform `cands` in place (drop or rescale entries, reorder, set `sorted`).
    fn apply(&self, ctx: &StageCtx<'_>, cands: &mut Candidates) -> Result<()>;

    /// The stage only changes logits and keeps every candidate (it also runs in greedy mode).
    fn rescales_only(&self) -> bool {
        false
    }
}

declare_registry!(
    /// Every compiled-in sampler stage.
    pub SamplerStageRegistry => dyn SamplerStage
);

/// `llama_sampler_penalties`: repetition (multiplicative, sign-aware), frequency and presence.
#[derive(Debug)]
pub struct Penalties;

impl Plugin for Penalties {
    fn id(&self) -> &'static str {
        "penalties"
    }
    fn description(&self) -> &'static str {
        "repeat / frequency / presence penalties over the last repeat_last_n tokens (llama.cpp)"
    }
}

impl SamplerStage for Penalties {
    fn apply(&self, ctx: &StageCtx<'_>, cands: &mut Candidates) -> Result<()> {
        let p = ctx.params;
        if p.penalties_disabled() {
            return Ok(());
        }
        let n = if p.repeat_last_n < 0 {
            ctx.history.len()
        } else {
            (p.repeat_last_n as usize).min(ctx.history.len())
        };
        let mut counts: HashMap<TokenId, u32> = HashMap::new();
        for &t in &ctx.history[ctx.history.len() - n..] {
            *counts.entry(t).or_default() += 1;
        }
        for d in &mut cands.data {
            let Some(&count) = counts.get(&d.id) else {
                continue;
            };
            if d.logit <= 0.0 {
                d.logit *= p.repeat_penalty;
            } else {
                d.logit /= p.repeat_penalty;
            }
            let present = if count > 0 { 1.0f32 } else { 0.0 };
            d.logit -= count as f32 * p.frequency_penalty + present * p.presence_penalty;
        }
        cands.sorted = false;
        Ok(())
    }

    fn rescales_only(&self) -> bool {
        true
    }
}

/// `llama_sampler_top_k`.
#[derive(Debug)]
pub struct TopK;

impl Plugin for TopK {
    fn id(&self) -> &'static str {
        "top_k"
    }
    fn description(&self) -> &'static str {
        "keep the k most likely tokens (k <= 0: off)"
    }
}

impl SamplerStage for TopK {
    fn apply(&self, ctx: &StageCtx<'_>, cands: &mut Candidates) -> Result<()> {
        let k = ctx.params.top_k;
        if k <= 0 {
            return Ok(());
        }
        let k = (k as usize).min(cands.len());
        if !cands.sorted {
            cands.sort_truncate(k);
        }
        cands.data.truncate(k);
        Ok(())
    }
}

/// `llama_sampler_top_p` (nucleus).
#[derive(Debug)]
pub struct TopP;

impl Plugin for TopP {
    fn id(&self) -> &'static str {
        "top_p"
    }
    fn description(&self) -> &'static str {
        "keep the smallest set whose probability reaches top_p (>= 1: off)"
    }
}

impl SamplerStage for TopP {
    fn apply(&self, ctx: &StageCtx<'_>, cands: &mut Candidates) -> Result<()> {
        let p = ctx.params.top_p;
        if p >= 1.0 || cands.is_empty() {
            return Ok(());
        }
        cands.softmax(false);
        let walk = |sorted: &[TokenData]| {
            let mut cum_sum = 0.0f32;
            for (i, d) in sorted.iter().enumerate() {
                cum_sum += d.p;
                if cum_sum >= p && i + 1 >= ctx.params.min_keep {
                    return Some(i + 1);
                }
            }
            None
        };
        let (mut sorted, last_idx) = if cands.sorted {
            let s = std::mem::take(&mut cands.data);
            let n = walk(&s).unwrap_or(s.len());
            (s, n)
        } else {
            let head = cands.sorted_copy(256);
            match walk(&head) {
                Some(n) => (head, n),
                None => {
                    let all = cands.sorted_copy(cands.len());
                    let n = walk(&all).unwrap_or(all.len());
                    (all, n)
                }
            }
        };
        sorted.truncate(last_idx);
        cands.data = sorted;
        cands.sorted = true;
        Ok(())
    }
}

/// `llama_sampler_min_p`.
#[derive(Debug)]
pub struct MinP;

impl Plugin for MinP {
    fn id(&self) -> &'static str {
        "min_p"
    }
    fn description(&self) -> &'static str {
        "drop tokens with p < min_p * p_max (<= 0: off)"
    }
}

impl SamplerStage for MinP {
    fn apply(&self, ctx: &StageCtx<'_>, cands: &mut Candidates) -> Result<()> {
        let p = ctx.params.min_p;
        let min_keep = ctx.params.min_keep;
        if p <= 0.0 || cands.is_empty() {
            return Ok(());
        }
        if !cands.sorted {
            let mut max_logit = -f32::MAX;
            for d in &cands.data {
                max_logit = max_logit.max(d.logit);
            }
            let min_logit = max_logit + p.ln();
            let filtered: Vec<TokenData> = cands
                .data
                .iter()
                .filter(|d| d.logit >= min_logit)
                .copied()
                .collect();
            if !filtered.is_empty() && filtered.len() >= min_keep {
                cands.data = filtered;
                return Ok(());
            }
            let n = cands.len();
            cands.sort_truncate(n);
        }
        let min_logit = cands.data[0].logit + p.ln();
        let mut i = 1;
        while i < cands.len() {
            if cands.data[i].logit < min_logit && i >= min_keep {
                break;
            }
            i += 1;
        }
        cands.data.truncate(i);
        Ok(())
    }
}

/// `llama_sampler_temp_ext` with `delta = 0` (plain temperature).
#[derive(Debug)]
pub struct Temperature;

impl Plugin for Temperature {
    fn id(&self) -> &'static str {
        "temperature"
    }
    fn description(&self) -> &'static str {
        "divide logits by the temperature (<= 0: keep only the first maximum)"
    }
}

impl SamplerStage for Temperature {
    fn apply(&self, ctx: &StageCtx<'_>, cands: &mut Candidates) -> Result<()> {
        let temp = ctx.params.temperature;
        if cands.is_empty() {
            return Ok(());
        }
        if temp <= 0.0 {
            let mut max_i = 0;
            let mut max_l = cands.data[0].logit;
            for i in 1..cands.len() {
                if cands.data[i].logit > max_l {
                    cands.data[max_i].logit = f32::NEG_INFINITY;
                    max_i = i;
                    max_l = cands.data[i].logit;
                } else {
                    cands.data[i].logit = f32::NEG_INFINITY;
                }
            }
            return Ok(());
        }
        for d in &mut cands.data {
            d.logit /= temp;
        }
        Ok(())
    }
}

register!(SamplerStageRegistry, Penalties);
register!(SamplerStageRegistry, TopK);
register!(SamplerStageRegistry, TopP);
register!(SamplerStageRegistry, MinP);
register!(SamplerStageRegistry, Temperature);

/// llama.cpp's `dist` draw (`llama_sampler_dist_apply`): sets `selected` and normalises `p`.
pub fn dist_draw(cands: &mut Candidates, rng: &mut Mt19937) -> Result<usize> {
    if cands.is_empty() {
        return Err(Error::InvalidInput(
            "no token left to sample (every candidate was excluded)".into(),
        ));
    }
    if cands.len() == 1 {
        rng.next_canonical();
        cands.data[0].p = 1.0;
        cands.selected = Some(0);
        return Ok(0);
    }
    let mut max_l = cands.data[0].logit;
    if !cands.sorted {
        for d in &cands.data[1..] {
            max_l = max_l.max(d.logit);
        }
    }
    let mut sum_cum = 0.0f64;
    for d in &mut cands.data {
        let p = (d.logit - max_l).exp();
        d.p = p;
        sum_cum += f64::from(p);
    }
    let rnd = rng.next_canonical();
    let sum_tgt = sum_cum * rnd;
    let mut sum_run = 0.0f64;
    let mut selected = None;
    for (i, d) in cands.data.iter_mut().enumerate() {
        if selected.is_none() {
            sum_run += f64::from(d.p);
            if sum_run >= sum_tgt {
                selected = Some(i);
            }
        }
        d.p = (f64::from(d.p) / sum_cum) as f32;
    }
    let selected = selected.unwrap_or(cands.len() - 1);
    cands.selected = Some(selected);
    Ok(selected)
}

/// One token's log-probability.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub id: TokenId,
    pub logprob: f32,
}

/// The result of one sampling step.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampled {
    pub id: TokenId,
    /// The chosen token's logprob under the raw distribution (when requested).
    pub logprob: Option<f32>,
    /// The `top_logprobs` most likely tokens of the raw distribution, best first.
    pub top: Vec<TokenLogprob>,
    /// The constraint allowed only this token.
    pub forced: bool,
}

/// Log-softmax of `logits` at `id`, plus the `top` most likely tokens (f64 log-sum-exp; ties by
/// lower id).
pub fn logprobs(logits: &[f32], id: TokenId, top: usize) -> (f32, Vec<TokenLogprob>) {
    let max = logits
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f32::NEG_INFINITY, f32::max);
    let lse = f64::from(max)
        + logits
            .iter()
            .filter(|v| !v.is_nan())
            .map(|&v| (f64::from(v) - f64::from(max)).exp())
            .sum::<f64>()
            .ln();
    let lp = |v: f32| (f64::from(v) - lse) as f32;
    let chosen = logits
        .get(id as usize)
        .map_or(f32::NEG_INFINITY, |&v| lp(v));
    let mut best: Vec<TokenLogprob> = Vec::new();
    if top > 0 {
        let mut c = Candidates::from_logits(logits);
        c.sort_truncate(top);
        best = c
            .data
            .iter()
            .map(|d| TokenLogprob {
                id: d.id,
                logprob: lp(d.logit),
            })
            .collect();
    }
    (chosen, best)
}

/// A configured sampler for one request: params, stages, RNG and history.
pub struct Sampler {
    params: SamplingParams,
    stages: Vec<&'static dyn SamplerStage>,
    rng: Mt19937,
    seed: u32,
    history: Vec<TokenId>,
}

impl std::fmt::Debug for Sampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sampler")
            .field("params", &self.params)
            .field(
                "stages",
                &self.stages.iter().map(|s| s.id()).collect::<Vec<_>>(),
            )
            .field("seed", &self.seed)
            .field("history", &self.history.len())
            .finish()
    }
}

impl Sampler {
    /// A sampler for `params` whose history starts with `prompt` (penalties see it).
    pub fn new(params: SamplingParams, prompt: &[TokenId]) -> Result<Sampler> {
        params.validate()?;
        let stages = params
            .samplers
            .iter()
            .map(|s| SamplerStageRegistry::require(s))
            .collect::<Result<Vec<_>>>()?;
        let seed = match params.seed {
            Some(s) if s != DEFAULT_SEED => s,
            _ => random_seed(),
        };
        Ok(Sampler {
            params,
            stages,
            rng: Mt19937::new(seed),
            seed,
            history: prompt.to_vec(),
        })
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// The seed actually used (a random one when the request gave none).
    pub fn seed(&self) -> u32 {
        self.seed
    }

    pub fn history(&self) -> &[TokenId] {
        &self.history
    }

    /// The next draw of the sampler's random stream (`dist` takes one per sampled token).
    pub fn uniform(&mut self) -> f64 {
        self.rng.next_canonical()
    }

    /// Whether the next pick is the plain argmax of the raw logits (greedy, no logprobs, every
    /// rescaling stage a no-op), so a caller holding device logits may pick it on the device
    /// (`konyok_ops::tensor::argmax_rows`: the same first maximum) without reading the row back.
    /// A constraint mask is the caller's to check (it changes the candidates).
    pub fn is_plain_greedy(&self) -> bool {
        self.params.temperature <= 0.0
            && self.params.ban.is_empty()
            && !self.params.logprobs
            && self.params.top_logprobs == 0
            && self.stages.iter().all(|s| {
                !s.rescales_only() || (s.id() == "penalties" && self.params.penalties_disabled())
            })
    }

    /// Record an accepted token (penalty history).
    pub fn accept(&mut self, id: TokenId) {
        self.history.push(id);
    }

    /// The candidates after the mask and the stages, with the draw applied (`selected` set):
    /// what [`Self::sample`] chooses from. Greedy runs only the rescaling stages and selects the
    /// argmax.
    pub fn run_chain(&mut self, logits: &[f32], mask: Option<&TokenMask>) -> Result<Candidates> {
        let mut cands = Candidates::from_logits(logits);
        for &t in &self.params.ban {
            if let Some(d) = cands.data.get_mut(t as usize)
                && d.id == t
            {
                d.logit = f32::NEG_INFINITY;
            }
        }
        if let Some(m) = mask {
            if logits.len() < m.vocab {
                return Err(Error::Internal(format!(
                    "mask for {} tokens, logits for {}",
                    m.vocab,
                    logits.len()
                )));
            }
            cands.data.retain(|d| m.is_allowed(d.id));
        }
        if cands.is_empty() {
            return Err(Error::InvalidInput(
                "the constraint allows no token here".into(),
            ));
        }
        let ctx = StageCtx {
            params: &self.params,
            history: &self.history,
        };
        if self.params.temperature <= 0.0 {
            for s in &self.stages {
                if s.rescales_only() {
                    s.apply(&ctx, &mut cands)?;
                }
            }
            let mut best = 0;
            for (i, d) in cands.data.iter().enumerate() {
                let b = &cands.data[best];
                if d.logit > b.logit || (d.logit == b.logit && d.id < b.id) {
                    best = i;
                }
            }
            cands.selected = Some(best);
            return Ok(cands);
        }
        for s in &self.stages {
            s.apply(&ctx, &mut cands)?;
        }
        dist_draw(&mut cands, &mut self.rng)?;
        Ok(cands)
    }

    /// Choose the next token from host `logits` (`[vocab]`) under an optional mask. Does not
    /// [`accept`](Self::accept) it.
    pub fn sample(&mut self, logits: &[f32], mask: Option<&TokenMask>) -> Result<Sampled> {
        let forced = mask.and_then(TokenMask::single);
        let id = match forced {
            Some(id) => id,
            None => {
                let c = self.run_chain(logits, mask)?;
                let i = c
                    .selected
                    .ok_or_else(|| Error::Internal("sampler selected nothing".into()))?;
                c.data[i].id
            }
        };
        let want = self.params.logprobs || self.params.top_logprobs > 0;
        let (logprob, top) = if want {
            let (lp, top) = logprobs(logits, id, self.params.top_logprobs);
            (Some(lp), top)
        } else {
            (None, Vec::new())
        };
        Ok(Sampled {
            id,
            logprob,
            top,
            forced: forced.is_some(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_ties_and_nan() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, f32::NAN]), Some(1));
        assert_eq!(argmax(&[f32::NAN]), None);
        assert_eq!(argmax(&[]), None);
        assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), Some(0));
        let mut v: Vec<f32> = (0..1003)
            .map(|i| ((i * 7919) % 997) as f32 - 500.0)
            .collect();
        v[17] = f32::NAN;
        v[600] = 1e9;
        v[900] = 1e9;
        assert_eq!(argmax(&v), Some(600));
        assert_eq!(argmax(&[-0.0, 0.0, -1.0]), Some(0));
    }

    #[test]
    fn banned_tokens_are_never_chosen() {
        let p = SamplingParams {
            ban: vec![1],
            ..SamplingParams::greedy()
        };
        let mut s = Sampler::new(p, &[]).unwrap();
        assert!(!s.is_plain_greedy());
        assert_eq!(s.sample(&[0.5, 9.0, 2.0, -1.0], None).unwrap().id, 2);
        let p = SamplingParams {
            ban: vec![0, 2],
            seed: Some(7),
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 1.0,
            ..Default::default()
        };
        let mut s = Sampler::new(p, &[]).unwrap();
        for _ in 0..50 {
            let id = s.sample(&[3.0, 0.0, 3.0, 0.0], None).unwrap().id;
            assert!(id == 1 || id == 3, "{id}");
        }
    }

    #[test]
    fn greedy_is_argmax_lowest_id() {
        let mut s = Sampler::new(SamplingParams::greedy(), &[]).unwrap();
        let out = s.sample(&[0.5, 2.0, 2.0, -1.0], None).unwrap();
        assert_eq!(out.id, 1);
        assert!(!out.forced);
    }

    #[test]
    fn mask_restricts_and_single_allowed_is_forced() {
        let mut s = Sampler::new(SamplingParams::greedy(), &[]).unwrap();
        let mut m = TokenMask::deny_all(4);
        m.allow(3);
        let out = s.sample(&[5.0, 1.0, 1.0, -9.0], Some(&m)).unwrap();
        assert_eq!((out.id, out.forced), (3, true));
        m.allow(2);
        let out = s.sample(&[5.0, 1.0, 1.5, -9.0], Some(&m)).unwrap();
        assert_eq!((out.id, out.forced), (2, false));
        assert!(s.sample(&[1.0], Some(&TokenMask::deny_all(1))).is_err());
    }

    #[test]
    fn seeded_sampling_is_deterministic() {
        let logits: Vec<f32> = (0..500).map(|i| ((i * 37) % 101) as f32 / 10.0).collect();
        let p = SamplingParams {
            seed: Some(1234),
            ..Default::default()
        };
        let run = || {
            let mut s = Sampler::new(p.clone(), &[]).unwrap();
            (0..50)
                .map(|_| {
                    let id = s.sample(&logits, None).unwrap().id;
                    s.accept(id);
                    id
                })
                .collect::<Vec<_>>()
        };
        let a = run();
        assert_eq!(a, run());
        let mut u = a.clone();
        u.sort_unstable();
        u.dedup();
        assert!(u.len() > 3, "{a:?}");
    }

    #[test]
    fn logprobs_are_log_softmax() {
        let (lp, top) = logprobs(&[0.0, 1.0, 2.0], 1, 2);
        let z = (0f64.exp() + 1f64.exp() + 2f64.exp()).ln();
        assert!((f64::from(lp) - (1.0 - z)).abs() < 1e-6);
        assert_eq!(top.iter().map(|t| t.id).collect::<Vec<_>>(), [2, 1]);
    }

    #[test]
    fn bad_params_are_rejected() {
        let bad = |p: SamplingParams| Sampler::new(p, &[]).is_err();
        assert!(bad(SamplingParams {
            temperature: -1.0,
            ..Default::default()
        }));
        assert!(bad(SamplingParams {
            samplers: vec!["nope".into()],
            ..Default::default()
        }));
        assert!(bad(SamplingParams {
            top_logprobs: 21,
            ..Default::default()
        }));
    }
}
