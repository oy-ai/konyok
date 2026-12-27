// SPDX-License-Identifier: Apache-2.0

//! The DoD L3 verdict (bonsai on CUDA) over the dumps of one `engine-l3-bonsai` job-runner job, shared by
//! `konyok-golden verdict-l3` (the job's own verdict) and `konyok-accept l3` (the re-derivation).
//!
//! Gating since the amendment of 2026-11-06 (VERIFICATION.md, "L3 reference amendment"):
//! - correctness = the band gate [`compare::compare_l3_band`]: the engine on CUDA against the
//!   llama.cpp-hh CPU dump of the same job, within the band llama.cpp-hh CUDA itself shows against
//!   that CPU dump;
//! - the ≥ 8k-token prompt ([`compare::check_long`], vs the llama CUDA long dump, as before);
//! - the prompt-cache probe ([`compare::check_prompt_cache`]).
//!
//! Reported, not gated: the pre-amendment bar ([`compare::L3`] against the llama CUDA dump), decode
//! and prefill speed ratios against llama.cpp-hh CUDA (the ≥ 0.20x decode gate moved to M4; it gates
//! again only with `speed_gate = true`).

use crate::compare::{self, BandEvidence, LongPromptReport, SpeedReport, SuiteReport};
use crate::golden::{Dump, PromptCacheProbe};
use serde::Serialize;

/// The dumps of one job.
#[derive(Debug, Clone, Copy)]
pub struct L3Dumps<'a> {
    /// konyok on CUDA.
    pub engine: &'a Dump,
    /// llama.cpp-hh CUDA, run A (the band; also the pre-amendment reference).
    pub llama_cuda: &'a Dump,
    /// llama.cpp-hh CUDA, run B (the A/A that tightens the slack).
    pub llama_cuda_aa: Option<&'a Dump>,
    /// llama.cpp-hh CPU (the reference).
    pub cpu: &'a Dump,
    pub long_engine: Option<&'a Dump>,
    pub long_llama_cuda: Option<&'a Dump>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct L3Options {
    /// Gate on decode speed (off since 11-06: reported only; M4 owns speed).
    pub speed_gate: bool,
    pub min_decode_ratio: f64,
    pub min_long_prompt: usize,
}

impl Default for L3Options {
    fn default() -> Self {
        L3Options {
            speed_gate: false,
            min_decode_ratio: 0.20,
            min_long_prompt: 8192,
        }
    }
}

/// Prefill speed of the engine against llama.cpp-hh CUDA (reported).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PrefillReport {
    pub got_tps: Option<f64>,
    pub want_tps: Option<f64>,
    pub ratio: Option<f64>,
}

fn prefill(got: &Dump, want: &Dump) -> PrefillReport {
    let g = got.timing().ok().and_then(|t| t.prefill_tps(&[]));
    let w = want.timing().ok().and_then(|t| t.prefill_tps(&[]));
    PrefillReport {
        got_tps: g,
        want_tps: w,
        ratio: g.zip(w).and_then(|(g, w)| (w > 0.0).then(|| g / w)),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct L3Verdict {
    pub options: L3Options,
    /// Gate: correctness against the CPU reference, within llama CUDA's band.
    pub band: BandEvidence,
    /// Gate: the ≥ 8k-token prompt.
    pub long_prompt: Option<LongPromptReport>,
    /// Gate: the prompt-cache probe.
    pub prompt_cache: Option<PromptCacheProbe>,
    pub prompt_cache_pass: bool,
    /// Reported (gated only with `speed_gate`): decode t/s ratio vs llama CUDA.
    pub speed: Option<SpeedReport>,
    pub speed_pass_or_ungated: bool,
    /// Reported: prefill t/s ratios vs llama CUDA (short prompts, long prompt).
    pub prefill: PrefillReport,
    pub prefill_long: Option<PrefillReport>,
    /// Reported: the pre-amendment bar (rule L3 vs the llama CUDA dump), without per-position detail.
    pub pre_amendment_bar: SuiteReport,
    pub pass: bool,
    pub summary: String,
}

pub fn judge(d: &L3Dumps<'_>, o: L3Options) -> L3Verdict {
    let band =
        compare::compare_l3_band(d.engine, d.llama_cuda, d.llama_cuda_aa, d.cpu, &compare::L3);
    let pre = compare::compare_dumps(d.engine, d.llama_cuda, &compare::L3).without_detail();
    let speed = match (d.engine.timing(), d.llama_cuda.timing()) {
        (Ok(gt), Ok(wt)) => Some(compare::check_speed(
            gt.decode_tps(&[]).unwrap_or(0.0),
            wt.decode_tps(&[]).unwrap_or(0.0),
            o.min_decode_ratio,
        )),
        _ => None,
    };
    let speed_pass_or_ungated = !o.speed_gate || speed.as_ref().is_some_and(|s| s.pass);
    let long = d.long_engine.zip(d.long_llama_cuda).map(|(lg, lw)| {
        let id = lw
            .index
            .cases
            .first()
            .map(|c| c.id.clone())
            .unwrap_or_default();
        compare::check_long(lg, lw, &id, o.min_long_prompt, compare::L3.near_tie, 32)
    });
    let prefill_long = d
        .long_engine
        .zip(d.long_llama_cuda)
        .map(|(g, w)| prefill(g, w));
    let cache = d.engine.prompt_cache().ok();
    let cache_ok = cache
        .as_ref()
        .is_some_and(|c| compare::check_prompt_cache(c, compare::L3.max_abs_logit));
    let long_ok = long.as_ref().is_some_and(|l| l.pass);
    let pass = band.band.pass && long_ok && cache_ok && speed_pass_or_ungated;
    let pf = prefill(d.engine, d.llama_cuda);
    let r = |x: Option<f64>| x.map_or("n/a".to_string(), |v| format!("{v:.3}x"));
    let summary = format!(
        "L3 {}: {}; long prompt {}; prompt cache {}; decode {} ({}); prefill {} (long {}); pre-amendment bar (reported): {}",
        if pass { "PASS" } else { "FAIL" },
        band.band.summary(),
        if long_ok { "pass" } else { "FAIL" },
        if cache_ok { "pass" } else { "FAIL" },
        r(speed.as_ref().map(|s| s.ratio)),
        if o.speed_gate { "gated" } else { "reported" },
        r(pf.ratio),
        r(prefill_long.as_ref().and_then(|p| p.ratio)),
        pre.summary(),
    );
    L3Verdict {
        options: o,
        band,
        long_prompt: long,
        prompt_cache: cache,
        prompt_cache_pass: cache_ok,
        speed,
        speed_pass_or_ungated,
        prefill: pf,
        prefill_long,
        pre_amendment_bar: pre,
        pass,
        summary,
    }
}
