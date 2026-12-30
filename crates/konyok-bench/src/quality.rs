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

/// One KL term: `probability * (ln probability - ln other)` for probabilities `probability`
/// and `other`, and 0.0 for `probability <= 0`; `other` is floored at 1e-12 so its
/// logarithm stays finite.
fn term(probability: f64, other: f64) -> f64 {
    if probability <= 0.0 {
        return 0.0;
    }
    probability * (probability.ln() - other.max(1e-12).ln())
}

/// The most probability mass `giver` can put on `group`: its exact probabilities for the group
/// tokens it lists, its smallest listed probability for each group token it does not list,
/// capped by the mass it must spend on tokens it lists outside the group, then cut to
/// 0.0..=1.0.
fn group_limit(group: &[String], giver: &BTreeMap<String, f64>) -> f64 {
    let smallest = giver.values().copied().fold(f64::INFINITY, f64::min).exp();
    let listed: f64 = group
        .iter()
        .filter_map(|token| giver.get(token))
        .map(|logprob| logprob.exp())
        .sum();
    let absent = group
        .iter()
        .filter(|token| !giver.contains_key(*token))
        .count();
    let outside: f64 = giver
        .iter()
        .filter(|(token, _)| !group.contains(token))
        .map(|(_, logprob)| logprob.exp())
        .sum();
    (listed + absent as f64 * smallest)
        .min(1.0 - outside)
        .clamp(0.0, 1.0)
}

/// Lower bound of the exact KL(exact || fast) of one step, from the two top-k lists alone.
/// `p` is a probability in `exact` and `q` one in `fast` (the exponential of the stored
/// logprobs); a term is `p * (ln p - ln q)`. Returns the largest of three valid lower bounds
/// and 0.0. Joining tokens into groups never makes the divergence larger, so each of the three
/// coarse-grainings stays below the exact KL: the shared tokens plus one rest bucket per side;
/// all tokens `exact` lists as one group, against the most `fast` can give that group, guarded
/// by the group's own share staying above that cap; and all tokens `fast` lists as one group,
/// the mirror image with exact on the left.
pub fn kl_topk_lower(exact: &BTreeMap<String, f64>, fast: &BTreeMap<String, f64>) -> f64 {
    if exact.is_empty() || fast.is_empty() {
        return 0.0;
    }
    let shared: Vec<&String> = exact
        .keys()
        .filter(|token| fast.contains_key(*token))
        .collect();
    let exact_rest = 1.0 - shared.iter().map(|token| exact[*token].exp()).sum::<f64>();
    let fast_rest = 1.0 - shared.iter().map(|token| fast[*token].exp()).sum::<f64>();
    let mut bound = shared
        .iter()
        .map(|token| term(exact[*token].exp(), fast[*token].exp()))
        .sum::<f64>()
        + term(exact_rest.max(0.0), fast_rest.max(0.0));
    let exact_tokens: Vec<String> = exact.keys().cloned().collect();
    let exact_mass = exact
        .values()
        .map(|logprob| logprob.exp())
        .sum::<f64>()
        .min(1.0);
    let exact_limit = group_limit(&exact_tokens, fast);
    if exact_mass > exact_limit {
        bound =
            bound.max(term(exact_mass, exact_limit) + term(1.0 - exact_mass, 1.0 - exact_limit));
    }
    let fast_tokens: Vec<String> = fast.keys().cloned().collect();
    let fast_mass = fast
        .values()
        .map(|logprob| logprob.exp())
        .sum::<f64>()
        .min(1.0);
    let fast_limit = group_limit(&fast_tokens, exact);
    if fast_mass > fast_limit {
        bound = bound.max(term(fast_limit, fast_mass) + term(1.0 - fast_limit, 1.0 - fast_mass));
    }
    bound.max(0.0)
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

/// KL of one step, or `None` when a side has no entry for the step or an empty probability
/// list for it: the exact full-logit KL when both dumps carry full logits, otherwise the
/// top-k lower bound.
fn step_kl(exact: &PromptDump, fast: &PromptDump, step: usize) -> Option<f64> {
    match (&exact.full_logits, &fast.full_logits) {
        (Some(want), Some(got)) => match (want.get(step), got.get(step)) {
            (Some(want_logits), Some(got_logits))
                if !want_logits.is_empty() && !got_logits.is_empty() =>
            {
                Some(kl_full_logits(want_logits, got_logits))
            }
            _ => None,
        },
        _ => match (exact.top_logprobs.get(step), fast.top_logprobs.get(step)) {
            (Some(want), Some(got)) if !want.is_empty() && !got.is_empty() => {
                Some(kl_topk_lower(want, got))
            }
            _ => None,
        },
    }
}

/// Compare two corpus runs step by step: per-step KL (exact full-logit KL when both dumps carry
/// full logits, otherwise the top-k lower bound), greedy-token agreement over the shared steps,
/// the worst prompt by mean step KL, and the budget check. Steps without probabilities on one
/// side stay out of the KL sums but still count for the agreement, and each prompt with any of
/// them reports one problem; prompts only one run has and mismatched prompt names are problems
/// too. The mean KL is over the steps that have one.
pub fn compare(exact: &[PromptDump], fast: &[PromptDump]) -> Report {
    let mut steps = 0;
    let mut kl_steps = 0;
    let mut sum_kl: f64 = 0.0;
    let mut max_kl: f64 = 0.0;
    let mut agree = 0;
    let mut worst_prompt = String::new();
    let mut worst_mean: f64 = 0.0;
    let mut problems = Vec::new();
    if exact.len() != fast.len() {
        problems.push(format!(
            "prompt count differs: {} and {}",
            exact.len(),
            fast.len()
        ));
    }
    if exact.is_empty() || fast.is_empty() {
        problems.push("a run has no prompt".to_string());
    }
    for (want, got) in exact.iter().zip(fast.iter()) {
        if want.name != got.name {
            problems.push(format!("{}: compared with {}", want.name, got.name));
        }
        let count = want.tokens.len().min(got.tokens.len());
        if count == 0 {
            problems.push(format!("{}: a run has no step", want.name));
        }
        let mut prompt_sum: f64 = 0.0;
        let mut prompt_steps = 0;
        let mut missing = 0;
        for step in 0..count {
            if want.tokens[step] == got.tokens[step] {
                agree += 1;
            }
            steps += 1;
            match step_kl(want, got, step) {
                Some(kl) => {
                    prompt_sum += kl;
                    prompt_steps += 1;
                    sum_kl += kl;
                    max_kl = max_kl.max(kl);
                    kl_steps += 1;
                }
                None => missing += 1,
            }
        }
        if missing > 0 {
            problems.push(format!(
                "{}: {} steps without probabilities",
                want.name, missing
            ));
        }
        if want.tokens.len() != got.tokens.len() {
            problems.push(format!("{}: continuation length differs", want.name));
        }
        if prompt_steps > 0 {
            let prompt_mean = prompt_sum / prompt_steps as f64;
            if prompt_mean > worst_mean {
                worst_mean = prompt_mean;
                worst_prompt = want.name.clone();
            }
        }
    }
    let mean_kl = if kl_steps > 0 {
        sum_kl / kl_steps as f64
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

    #[test]
    fn quality_budget_disjoint_topk_is_positive() {
        let want = map(&[("a", 0.9f64.ln()), ("b", 0.05f64.ln())]);
        let got = map(&[("c", 0.9f64.ln()), ("d", 0.05f64.ln())]);
        assert!(kl_topk_lower(&want, &got) > 1.0);
    }

    #[test]
    fn quality_budget_topk_is_a_lower_bound() {
        fn next_logits(seed: &mut u64) -> Vec<f64> {
            (0..32)
                .map(|_| {
                    *seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 6.0 - 3.0
                })
                .collect()
        }
        fn top_five(logits: &[f64]) -> BTreeMap<String, f64> {
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total = max
                + logits
                    .iter()
                    .map(|logit| (logit - max).exp())
                    .sum::<f64>()
                    .ln();
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|left, right| logits[*right].total_cmp(&logits[*left]));
            order
                .iter()
                .take(5)
                .map(|index| (format!("token{index}"), logits[*index] - total))
                .collect()
        }
        let mut seed = 0x5EED;
        for _ in 0..1000 {
            let want_logits = next_logits(&mut seed);
            let got_logits = next_logits(&mut seed);
            let bound = kl_topk_lower(&top_five(&want_logits), &top_five(&got_logits));
            let full = kl_full_logits(&want_logits, &got_logits);
            assert!(bound <= full + 1e-9);
        }
    }

    #[test]
    fn quality_budget_missing_step_is_a_problem() {
        let step = map(&[("a", 0.5f64.ln())]);
        let run = dump("p", &["a", "b"], &[step]);
        let report = compare(std::slice::from_ref(&run), std::slice::from_ref(&run));
        assert!(!report.pass);
        assert!(
            report
                .problems
                .iter()
                .any(|problem| problem == "p: 1 steps without probabilities")
        );
    }

    #[test]
    fn quality_budget_a_run_that_answers_nothing_fails() {
        assert!(!compare(&[], &[]).pass);
        let silent = [dump("silent", &[], &[])];
        let report = compare(&silent, &silent);
        assert!(!report.pass, "{:?}", report.problems);
    }

    #[test]
    fn quality_budget_prompt_count_is_a_problem() {
        let step = map(&[("a", 0.5f64.ln())]);
        let first = dump("p", &["a"], std::slice::from_ref(&step));
        let second = dump("q", &["a"], std::slice::from_ref(&step));
        let report = compare(&[first.clone(), second], &[first]);
        assert!(!report.pass);
        assert!(
            report
                .problems
                .iter()
                .any(|problem| problem == "prompt count differs: 2 and 1")
        );
    }
}
