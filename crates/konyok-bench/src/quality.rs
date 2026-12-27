// SPDX-License-Identifier: Apache-2.0
//! Quality measurement of an exact-vs-fast pair of server runs: per-token top-k logprob dumps
//! compared with the budgets.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Mean KL budget in nats.
pub const MEAN_KL_BUDGET: f64 = 0.01;
/// Worst single-step KL budget in nats.
pub const MAX_KL_BUDGET: f64 = 0.1;
/// Minimum share of steps whose greedy token agrees.
pub const MIN_AGREEMENT: f64 = 0.99;

/// One prompt's per-step logprobs as `/v1/completions` reports them; `full_logits` holds the raw
/// per-step logits when the dump was recorded with full logits instead of top-k.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptDump {
    pub name: String,
    pub tokens: Vec<String>,
    pub top_logprobs: Vec<BTreeMap<String, f64>>,
    #[serde(default)]
    pub full_logits: Option<Vec<Vec<f64>>>,
}

/// Measurement of one corpus pair: KL per step, greedy-token agreement, worst prompt, budget.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub prompts: usize,
    pub steps: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub agreement: f64,
    pub worst_prompt: String,
    pub pass: bool,
    pub problems: Vec<String>,
}

/// KL lower bound over one step: both sides restricted to the tokens they share in their top-k and
/// renormalized inside that support, so divergence mass outside the shared top-k is not counted.
pub fn kl_topk_lower(exact: &BTreeMap<String, f64>, fast: &BTreeMap<String, f64>) -> f64 {
    let shared: Vec<&String> = exact
        .keys()
        .filter(|token| fast.contains_key(*token))
        .collect();
    if shared.is_empty() {
        return 0.0;
    }
    let exact_mass: f64 = shared.iter().map(|token| exact[*token].exp()).sum();
    let fast_mass: f64 = shared.iter().map(|token| fast[*token].exp()).sum();
    shared
        .iter()
        .map(|token| {
            let want = exact[*token].exp() / exact_mass;
            let got = fast[*token].exp() / fast_mass;
            want * (want.ln() - got.ln())
        })
        .sum()
}

/// Exact KL(exact || fast) over two full raw logit vectors: each is turned into a distribution
/// with softmax before the divergence.
pub fn kl_full_logits(exact: &[f64], fast: &[f64]) -> f64 {
    fn log_softmax(logits: &[f64]) -> Vec<f64> {
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total = max
            + logits
                .iter()
                .map(|logit| (logit - max).exp())
                .sum::<f64>()
                .ln();
        logits.iter().map(|logit| logit - total).collect()
    }
    let want = log_softmax(exact);
    let got = log_softmax(fast);
    want.iter()
        .zip(&got)
        .map(|(want_logprob, got_logprob)| want_logprob.exp() * (want_logprob - got_logprob))
        .sum()
}

fn step_kl(exact: &PromptDump, fast: &PromptDump, step: usize) -> f64 {
    match (&exact.full_logits, &fast.full_logits) {
        (Some(want), Some(got)) => match (want.get(step), got.get(step)) {
            (Some(want_logits), Some(got_logits)) => kl_full_logits(want_logits, got_logits),
            _ => 0.0,
        },
        _ => match (exact.top_logprobs.get(step), fast.top_logprobs.get(step)) {
            (Some(want), Some(got)) => kl_topk_lower(want, got),
            _ => 0.0,
        },
    }
}

/// Compare two corpus runs step by step: per-step KL (exact full-logit KL when both dumps carry
/// full logits, otherwise the top-k lower bound), greedy-token agreement over the shared steps,
/// the worst prompt by mean step KL, and the budget check.
pub fn compare(exact: &[PromptDump], fast: &[PromptDump]) -> Report {
    let mut steps = 0;
    let mut sum_kl: f64 = 0.0;
    let mut max_kl: f64 = 0.0;
    let mut agree = 0;
    let mut worst_prompt = String::new();
    let mut worst_mean: f64 = 0.0;
    let mut problems = Vec::new();
    for (want, got) in exact.iter().zip(fast.iter()) {
        let count = want.tokens.len().min(got.tokens.len());
        let mut prompt_sum: f64 = 0.0;
        for step in 0..count {
            let kl = step_kl(want, got, step);
            prompt_sum += kl;
            steps += 1;
            sum_kl += kl;
            max_kl = max_kl.max(kl);
            if want.tokens[step] == got.tokens[step] {
                agree += 1;
            }
        }
        if want.tokens.len() != got.tokens.len() {
            problems.push(format!("{}: continuation length differs", want.name));
        }
        if count > 0 {
            let prompt_mean = prompt_sum / count as f64;
            if prompt_mean > worst_mean {
                worst_mean = prompt_mean;
                worst_prompt = want.name.clone();
            }
        }
    }
    let mean_kl = if steps > 0 {
        sum_kl / steps as f64
    } else {
        0.0
    };
    let agreement = if steps > 0 {
        agree as f64 / steps as f64
    } else {
        1.0
    };
    if mean_kl > MEAN_KL_BUDGET {
        problems.push(format!("mean KL {mean_kl:.4} nats over {MEAN_KL_BUDGET}"));
    }
    if max_kl > MAX_KL_BUDGET {
        problems.push(format!("max step KL {max_kl:.4} nats over {MAX_KL_BUDGET}"));
    }
    if agreement < MIN_AGREEMENT {
        problems.push(format!(
            "greedy agreement {agreement:.4} under {MIN_AGREEMENT}"
        ));
    }
    Report {
        prompts: exact.len().min(fast.len()),
        steps,
        mean_kl,
        max_kl,
        agreement,
        worst_prompt,
        pass: problems.is_empty(),
        problems,
    }
}

/// Read two JSONL dumps (one [`PromptDump`] per line) and compare them.
pub fn compare_files(exact: &Path, fast: &Path) -> std::io::Result<Report> {
    Ok(compare(&read_dumps(exact)?, &read_dumps(fast)?))
}

fn read_dumps(path: &Path) -> std::io::Result<Vec<PromptDump>> {
    let text = fs::read_to_string(path)?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).map_err(std::io::Error::other))
        .collect()
}

#[cfg(test)]
mod quality_budget {
    use super::*;

    fn map(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
        pairs
            .iter()
            .map(|(token, logprob)| (token.to_string(), *logprob))
            .collect()
    }

    fn dump(name: &str, tokens: &[&str], tops: &[BTreeMap<String, f64>]) -> PromptDump {
        PromptDump {
            name: name.to_string(),
            tokens: tokens.iter().map(|token| token.to_string()).collect(),
            top_logprobs: tops.to_vec(),
            full_logits: None,
        }
    }

    fn analytic() -> f64 {
        0.5 * ((0.5f64.ln() - (2.0f64 / 3.0).ln()) + (0.5f64.ln() - (1.0f64 / 3.0).ln()))
    }

    #[test]
    fn quality_budget_identical_inputs_have_zero_kl() {
        let step = map(&[("a", 0.5f64.ln()), ("b", 0.5f64.ln()), ("c", -9.0)]);
        let run = dump("p", &["a", "b"], &[step.clone(), step]);
        let report = compare(std::slice::from_ref(&run), std::slice::from_ref(&run));
        assert_eq!(report.mean_kl, 0.0);
        assert_eq!(report.max_kl, 0.0);
        assert_eq!(report.agreement, 1.0);
        assert!(report.pass);
    }

    #[test]
    fn quality_budget_known_perturbation_matches_analytic_kl() {
        let want = map(&[("a", 0.5f64.ln()), ("b", 0.5f64.ln())]);
        let got = map(&[("a", (2.0f64 / 3.0).ln()), ("b", (1.0f64 / 3.0).ln())]);
        assert!((kl_topk_lower(&want, &got) - analytic()).abs() < 1e-12);
        assert!((kl_full_logits(&[0.0, 0.0], &[2.0f64.ln(), 0.0]) - analytic()).abs() < 1e-12);
    }

    #[test]
    fn quality_budget_counts_greedy_agreement() {
        let tops = [
            map(&[("a", -0.1)]),
            map(&[("b", -0.1)]),
            map(&[("c", -0.1)]),
        ];
        let want = dump("p", &["a", "b", "c"], &tops);
        let got = dump("p", &["a", "b", "z"], &tops);
        let report = compare(&[want], &[got]);
        assert_eq!(report.steps, 3);
        assert!((report.agreement - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn quality_budget_report_flags_a_breach() {
        let step = map(&[("a", 0.5f64.ln()), ("b", 0.5f64.ln())]);
        let loud = map(&[("a", 0.01f64.ln()), ("b", 0.99f64.ln())]);
        let want = dump("p", &["a", "b"], &[step.clone(), step]);
        let got = dump("p", &["b", "b"], &[loud.clone(), loud]);
        let report = compare(&[want], &[got]);
        assert!(!report.pass);
        assert_eq!(report.worst_prompt, "p");
        assert!(
            report
                .problems
                .iter()
                .any(|problem| problem.contains("mean KL"))
        );
        assert!(
            report
                .problems
                .iter()
                .any(|problem| problem.contains("max step KL"))
        );
        assert!(
            report
                .problems
                .iter()
                .any(|problem| problem.contains("agreement"))
        );
    }

    #[test]
    fn quality_budget_full_logits_dump_uses_exact_kl() {
        let step = map(&[("a", -1.0)]);
        let mut want = dump("p", &["a"], &[step]);
        let mut got = want.clone();
        want.full_logits = Some(vec![vec![0.0, 0.0]]);
        got.full_logits = Some(vec![vec![0.0, 0.0]]);
        let identical = compare(std::slice::from_ref(&want), std::slice::from_ref(&got));
        assert_eq!(identical.mean_kl, 0.0);
        got.full_logits = Some(vec![vec![2.0f64.ln(), 0.0]]);
        let report = compare(&[want], &[got]);
        assert!((report.mean_kl - analytic()).abs() < 1e-12);
    }
}
