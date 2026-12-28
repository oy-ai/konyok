// SPDX-License-Identifier: Apache-2.0

//! Speculative decoding: drafters and the acceptance rules.
//!
//! Lessons from llama.cpp-hh (engine.md): per-request on/off is mandatory (DFlash2 halves Russian
//! prose, doubles code/JSON), the GDN state checkpoint per verify must stay on the device, and
//! multi-slot verifies must batch.
//!
//! * [`Drafter`]: proposes draft tokens for one sequence (n-gram here; MTP / draft models
//!   implement the same trait).
//! * [`NgramDrafter`]: prompt-lookup decoding (PLD; LLMA arXiv 2304.04487) over a suffix
//!   automaton of the whole history (prompt + generated text; SuffixDecoding arXiv 2411.04975 in
//!   spirit): the longest suffix of the history that occurred before, and the tokens that
//!   followed its most recent (or, when that one has too little continuation, its first) earlier
//!   occurrence. Amortised O(1) per token.
//! * [`greedy_accept`]: the greedy rule (bit-identical to plain greedy decode when the verify
//!   logits are).
//! * [`rejection_accept`]: speculative sampling (Leviathan et al. 2022, Chen et al. 2023): the
//!   emitted tokens are distributed exactly as sampling from the target step by step.
//! * [`block_accept`]: block verification (Sun et al. 2024, arXiv 2403.10444): the same rule over
//!   the whole draft at once, with on average at least as many draft tokens kept.
//!
//! The model side is `konyok_graph::CausalLm::forward_verify` + `konyok_graph::rewind_verify`.

use konyok_core::Result;
use konyok_tokenizer::TokenId;
use std::collections::HashMap;

/// Proposes draft tokens for one sequence (defined in L4 so the scheduler can drive it).
pub use konyok_cache::spec::Drafter;

/// Settings of [`NgramDrafter`]. The draft length follows the suffix match length: on bonsai
/// (2026-12-02, 16 prompts, drafts of 7) a match of 1-2 tokens had its first draft accepted 22-42 %
/// of the time, 3-8 tokens ~70 %, 9+ tokens 97 % (mean 5-6 of 7 accepted). A verify of `m` tokens
/// costs ~13 + 5.5·(m − 1) ms against 13 ms for one decode step, so short matches draft
/// `short_draft` tokens and long ones `max_draft`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgramConfig {
    /// Shortest suffix match (tokens) that may draft.
    pub min_match: usize,
    /// Suffix match from which `max_draft` tokens are drafted (below: `short_draft`).
    pub long_match: usize,
    /// Draft length of a match shorter than `long_match`.
    pub short_draft: usize,
    /// Longest draft.
    pub max_draft: usize,
    /// Draft length cap after misses: it halves on a fully rejected draft and grows by one on a
    /// fully accepted one, between 1 and `max_draft` (`false`: no cap).
    pub adaptive: bool,
}

impl Default for NgramConfig {
    fn default() -> Self {
        NgramConfig {
            min_match: 3,
            long_match: 9,
            short_draft: 1,
            max_draft: 3,
            adaptive: false,
        }
    }
}

#[derive(Debug, Clone)]
struct SamState {
    len: u32,
    link: u32,
    /// End position (index of the last token) of the first occurrence (fixed at creation).
    first: u32,
    /// End position of a recent occurrence (the latest one for the states near the tail).
    last: u32,
}

/// Suffix states whose `last` is refreshed per appended token (the longest suffixes; deeper ones
/// keep an older, still valid, occurrence).
const REFRESH_DEPTH: usize = 64;

/// Incremental suffix automaton over token ids (the root's transitions hashed, the others in a
/// short list per state: most states have one or two).
#[derive(Debug, Clone)]
struct Sam {
    st: Vec<SamState>,
    edges: Vec<Vec<(TokenId, u32)>>,
    root: HashMap<TokenId, u32>,
    last_state: u32,
}

impl Sam {
    fn new() -> Sam {
        Sam {
            st: vec![SamState {
                len: 0,
                link: u32::MAX,
                first: 0,
                last: 0,
            }],
            edges: vec![Vec::new()],
            root: HashMap::new(),
            last_state: 0,
        }
    }

    fn go(&self, s: u32, c: TokenId) -> Option<u32> {
        if s == 0 {
            return self.root.get(&c).copied();
        }
        self.edges[s as usize]
            .iter()
            .find(|(t, _)| *t == c)
            .map(|&(_, d)| d)
    }

    fn set(&mut self, s: u32, c: TokenId, d: u32) {
        if s == 0 {
            self.root.insert(c, d);
            return;
        }
        let e = &mut self.edges[s as usize];
        match e.iter_mut().find(|(t, _)| *t == c) {
            Some(x) => x.1 = d,
            None => e.push((c, d)),
        }
    }

    /// Append token `c` at position `pos`.
    fn extend(&mut self, c: TokenId, pos: u32) {
        let cur = self.st.len() as u32;
        self.st.push(SamState {
            len: self.st[self.last_state as usize].len + 1,
            link: 0,
            first: pos,
            last: pos,
        });
        self.edges.push(Vec::new());
        let mut p = self.last_state;
        while p != u32::MAX && self.go(p, c).is_none() {
            self.set(p, c, cur);
            p = self.st[p as usize].link;
        }
        if p != u32::MAX {
            let q = self.go(p, c).unwrap_or(0);
            if self.st[p as usize].len + 1 == self.st[q as usize].len {
                self.st[cur as usize].link = q;
            } else {
                let clone = self.st.len() as u32;
                let mut cs = self.st[q as usize].clone();
                cs.len = self.st[p as usize].len + 1;
                self.st.push(cs);
                let e = self.edges[q as usize].clone();
                self.edges.push(e);
                while p != u32::MAX && self.go(p, c) == Some(q) {
                    self.set(p, c, clone);
                    p = self.st[p as usize].link;
                }
                self.st[q as usize].link = clone;
                self.st[cur as usize].link = clone;
            }
        }
        self.last_state = cur;
        let mut s = self.st[cur as usize].link;
        let mut n = 0;
        while s != 0 && s != u32::MAX && n < REFRESH_DEPTH {
            self.st[s as usize].last = pos;
            s = self.st[s as usize].link;
            n += 1;
        }
    }
}

/// Counters of an [`NgramDrafter`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NgramStats {
    /// Non-empty proposals.
    pub proposals: usize,
    /// Draft tokens proposed.
    pub drafted: usize,
    /// Draft tokens accepted.
    pub accepted: usize,
}

/// Prompt-lookup / suffix-automaton drafter (see the module docs).
#[derive(Debug, Clone)]
pub struct NgramDrafter {
    cfg: NgramConfig,
    sam: Sam,
    /// History tokens absorbed.
    fed: Vec<TokenId>,
    /// The longest suffix of `fed` that occurred earlier: its state and length.
    m_state: u32,
    m_len: usize,
    /// End positions of an earlier occurrence of that suffix: (recent, first).
    m_end: Option<(usize, usize)>,
    cap: usize,
    last_proposed: usize,
    stats: NgramStats,
}

impl NgramDrafter {
    pub fn new(cfg: NgramConfig) -> NgramDrafter {
        NgramDrafter {
            cfg,
            sam: Sam::new(),
            fed: Vec::new(),
            m_state: 0,
            m_len: 0,
            m_end: None,
            cap: cfg.max_draft.max(1),
            last_proposed: 0,
            stats: NgramStats::default(),
        }
    }

    pub fn stats(&self) -> NgramStats {
        self.stats
    }

    fn reset(&mut self) {
        let (cfg, stats) = (self.cfg, self.stats);
        *self = NgramDrafter::new(cfg);
        self.stats = stats;
    }

    fn push(&mut self, c: TokenId) {
        let pos = self.fed.len() as u32;
        let mut m = self.m_state;
        let mut l = self.m_len;
        loop {
            if let Some(n) = self.sam.go(m, c) {
                m = n;
                l += 1;
                break;
            }
            if m == 0 {
                l = 0;
                break;
            }
            m = self.sam.st[m as usize].link;
            l = self.sam.st[m as usize].len as usize;
        }
        self.m_state = m;
        self.m_len = l;
        self.m_end = (l > 0).then(|| {
            let s = &self.sam.st[m as usize];
            (s.last as usize, s.first as usize)
        });
        self.sam.extend(c, pos);
        self.fed.push(c);
    }

    /// Bring the automaton up to `history` (rebuilt when `history` does not extend what it saw).
    fn sync(&mut self, history: &[TokenId]) {
        if history.len() < self.fed.len() || history[..self.fed.len()] != self.fed[..] {
            self.reset();
        }
        for &c in &history[self.fed.len()..] {
            self.push(c);
        }
    }

    /// Length of the current suffix match.
    pub fn match_len(&self) -> usize {
        self.m_len
    }
}

impl Drafter for NgramDrafter {
    fn propose(&mut self, history: &[TokenId], max: usize) -> Result<Vec<TokenId>> {
        self.sync(history);
        let cap = if self.cfg.adaptive {
            self.cap
        } else {
            usize::MAX
        };
        let by_match = if self.m_len >= self.cfg.long_match {
            self.cfg.max_draft
        } else {
            self.cfg.short_draft
        };
        let k = max.min(self.cfg.max_draft).min(by_match).min(cap);
        self.last_proposed = 0;
        if k == 0 || self.m_len < self.cfg.min_match.max(1) {
            return Ok(Vec::new());
        }
        let Some((recent, first)) = self.m_end else {
            return Ok(Vec::new());
        };
        let n = self.fed.len();
        let avail = |e: usize| n.saturating_sub(e + 1);
        let e = if avail(recent) >= k { recent } else { first };
        let take = avail(e).min(k);
        let d: Vec<TokenId> = self.fed[e + 1..e + 1 + take].to_vec();
        self.last_proposed = d.len();
        if !d.is_empty() {
            self.stats.proposals += 1;
            self.stats.drafted += d.len();
        }
        Ok(d)
    }

    fn accepted(&mut self, n_accepted: usize) {
        self.stats.accepted += n_accepted;
        if self.last_proposed == 0 {
            return;
        }
        if n_accepted == self.last_proposed {
            self.cap = (self.cap + 1).min(self.cfg.max_draft.max(1));
        } else if n_accepted == 0 {
            self.cap = (self.cap / 2).max(1);
        }
    }
}

/// Greedy acceptance: `target[j]` is the target's argmax after the verified prefix up to draft
/// `j` (`target.len() == drafts.len() + 1`). Returns `(accepted drafts, next token)`: the drafts
/// up to the first disagreement are kept and the target's own token follows them, exactly the
/// tokens plain greedy decode produces.
pub fn greedy_accept(target: &[TokenId], drafts: &[TokenId]) -> (usize, TokenId) {
    let mut a = 0;
    while a < drafts.len() && a + 1 < target.len() && target[a] == drafts[a] {
        a += 1;
    }
    (a, target[a.min(target.len().saturating_sub(1))])
}

/// Speculative sampling over target distributions `p[j]` (probabilities after the sampler's
/// transforms, `p.len() == drafts.len() + 1`) and the drafter's distributions `q[j]` (`None`: a
/// deterministic drafter, `q_j = one-hot(drafts[j])`). `uniform` draws from `[0, 1)`. Returns
/// `(accepted drafts, next token)`; the emitted tokens are distributed exactly as sampling each
/// step from `p`.
pub fn rejection_accept(
    p: &[&[f32]],
    drafts: &[TokenId],
    q: Option<&[&[f32]]>,
    uniform: &mut dyn FnMut() -> f64,
) -> (usize, TokenId) {
    for (j, &d) in drafts.iter().enumerate() {
        let pj = p[j];
        let pd = f64::from(pj.get(d as usize).copied().unwrap_or(0.0));
        let qd = match q {
            Some(q) => f64::from(q[j].get(d as usize).copied().unwrap_or(0.0)),
            None => 1.0,
        };
        if qd > 0.0 && uniform() < (pd / qd).min(1.0) {
            continue;
        }
        let resid: Vec<f64> = match q {
            Some(q) => pj
                .iter()
                .zip(q[j].iter())
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).max(0.0))
                .collect(),
            None => pj
                .iter()
                .enumerate()
                .map(|(i, &a)| if i == d as usize { 0.0 } else { f64::from(a) })
                .collect(),
        };
        return (j, sample_weights(&resid, uniform));
    }
    let w: Vec<f64> = p[drafts.len()].iter().map(|&a| f64::from(a)).collect();
    (drafts.len(), sample_weights(&w, uniform))
}

/// Block verification acceptance (Sun et al. 2024, arXiv 2403.10444): the same rule as
/// [`rejection_accept`] with the same arguments and result, but the draft is verified as one block
/// instead of token by token. The emitted tokens are distributed exactly as sampling each step
/// from `p`, and on average at least as many draft tokens are kept.
pub fn block_accept(
    p: &[&[f32]],
    drafts: &[TokenId],
    q: Option<&[&[f32]]>,
    uniform: &mut dyn FnMut() -> f64,
) -> (usize, TokenId) {
    let length = drafts.len();
    if length == 0 {
        let first: Vec<f64> = p[0].iter().map(|&a| f64::from(a)).collect();
        return (0, sample_weights(&first, uniform));
    }
    let mut ratio: Vec<f64> = Vec::with_capacity(length + 1);
    ratio.push(1.0);
    for j in 0..length {
        let d = drafts[j] as usize;
        let target_at = f64::from(p[j].get(d).copied().unwrap_or(0.0));
        let drafter_at = match q {
            Some(q) => f64::from(q[j].get(d).copied().unwrap_or(0.0)),
            None => 1.0,
        };
        ratio.push(if drafter_at == 0.0 {
            0.0
        } else {
            (ratio[j] * target_at / drafter_at).min(1.0)
        });
    }
    let mut residual: Vec<Vec<f64>> = Vec::with_capacity(length);
    for j in 0..length {
        let d = drafts[j] as usize;
        residual.push(
            p[j].iter()
                .enumerate()
                .map(|(i, &a)| {
                    let drafter_at = match q {
                        Some(q) => f64::from(q[j].get(i).copied().unwrap_or(0.0)),
                        None => {
                            if i == d {
                                1.0
                            } else {
                                0.0
                            }
                        }
                    };
                    (ratio[j] * f64::from(a) - drafter_at).max(0.0)
                })
                .collect(),
        );
    }
    let rest: Vec<f64> = residual.iter().map(|row| row.iter().sum()).collect();
    let mut kept = 0;
    for j in (1..=length).rev() {
        let keep = if j == length {
            ratio[length]
        } else {
            let divisor = rest[j] + 1.0 - ratio[j];
            if divisor == 0.0 {
                1.0
            } else {
                rest[j] / divisor
            }
        };
        if uniform() < keep {
            kept = j;
            break;
        }
    }
    let next = if kept == length {
        let last: Vec<f64> = p[length].iter().map(|&a| f64::from(a)).collect();
        sample_weights(&last, uniform)
    } else if rest[kept] == 0.0 {
        let back: Vec<f64> = p[kept].iter().map(|&a| f64::from(a)).collect();
        sample_weights(&back, uniform)
    } else {
        sample_weights(&residual[kept], uniform)
    };
    (kept, next)
}

/// Inverse-CDF draw over non-negative weights (the last positive one on rounding).
fn sample_weights(w: &[f64], uniform: &mut dyn FnMut() -> f64) -> TokenId {
    let total: f64 = w.iter().sum();
    let mut r = uniform() * total;
    let mut last_pos = 0usize;
    for (i, &x) in w.iter().enumerate() {
        if x > 0.0 {
            last_pos = i;
            if r < x {
                return i as TokenId;
            }
            r -= x;
        }
    }
    last_pos as TokenId
}

/// Softmax of `logits / temp` (f64 accumulation), the sampled mode of benches and tests.
pub fn softmax_t(logits: &[f32], temp: f32) -> Vec<f32> {
    let t = f64::from(temp.max(1e-6));
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = logits
        .iter()
        .map(|&x| ((f64::from(x) - f64::from(m)) / t).exp())
        .collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|&x| (x / s) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Mt19937;

    /// Longest suffix of `h` that also ends at an earlier position.
    fn naive_longest_earlier(h: &[TokenId]) -> usize {
        let n = h.len();
        let mut best = 0;
        for e in 0..n.saturating_sub(1) {
            let mut l = 0;
            while l <= e && h[e - l] == h[n - 1 - l] {
                l += 1;
            }
            best = best.max(l);
        }
        best
    }

    #[test]
    fn matches_the_naive_longest_earlier_suffix() {
        let mut rng = Mt19937::new(7);
        for alpha in [2u32, 3, 5, 50] {
            let mut d = NgramDrafter::new(NgramConfig::default());
            let mut h = Vec::new();
            for _ in 0..400 {
                h.push(rng.next_u32() % alpha);
                d.sync(&h);
                let l = d.match_len();
                assert_eq!(
                    l,
                    naive_longest_earlier(&h),
                    "alpha {alpha} len {}",
                    h.len()
                );
                if let Some((recent, first)) = d.m_end {
                    for e in [recent, first] {
                        assert!(e + 1 < h.len());
                        assert_eq!(h[e + 1 - l..=e], h[h.len() - l..], "occurrence ends at {e}");
                    }
                }
            }
        }
    }

    #[test]
    fn drafts_the_continuation_of_a_repeat() {
        let text: Vec<TokenId> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3];
        let mut d = NgramDrafter::new(NgramConfig {
            min_match: 2,
            long_match: 0,
            short_draft: 4,
            max_draft: 4,
            adaptive: false,
        });
        assert_eq!(d.propose(&text, 8).unwrap(), vec![4, 5, 6, 7]);
        let mut t2 = text.clone();
        t2.extend([4, 5]);
        assert_eq!(d.propose(&t2, 2).unwrap(), vec![6, 7]);
        assert_eq!(d.propose(&[9, 9, 9], 3).unwrap(), vec![9]);
        assert!(d.propose(&[1, 2, 3], 3).unwrap().is_empty());
    }

    #[test]
    fn prefers_the_recent_occurrence() {
        let h: Vec<TokenId> = vec![10, 11, 1, 2, 3, 10, 11, 7, 8, 9, 10, 11];
        let mut d = NgramDrafter::new(NgramConfig {
            min_match: 2,
            long_match: 0,
            short_draft: 2,
            max_draft: 2,
            adaptive: false,
        });
        assert_eq!(d.propose(&h, 2).unwrap(), vec![7, 8]);
    }

    #[test]
    fn adaptive_cap_follows_acceptance() {
        let h: Vec<TokenId> = (0..20).chain(0..10).collect();
        let mut d = NgramDrafter::new(NgramConfig {
            min_match: 2,
            long_match: 0,
            short_draft: 4,
            max_draft: 4,
            adaptive: true,
        });
        assert_eq!(d.propose(&h, 8).unwrap().len(), 4);
        d.accepted(0);
        assert_eq!(d.propose(&h, 8).unwrap().len(), 2);
        d.accepted(0);
        assert_eq!(d.propose(&h, 8).unwrap().len(), 1);
        d.accepted(1);
        assert_eq!(d.propose(&h, 8).unwrap().len(), 2);
        assert_eq!(d.stats().accepted, 1);
    }

    #[test]
    fn draft_length_follows_the_match() {
        let cfg = NgramConfig {
            min_match: 3,
            long_match: 6,
            short_draft: 1,
            max_draft: 3,
            adaptive: false,
        };
        let mut d = NgramDrafter::new(cfg);
        let h: Vec<TokenId> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2];
        assert!(d.propose(&h, 8).unwrap().is_empty());
        let h: Vec<TokenId> = [&h[..], &[3]].concat();
        assert_eq!(d.propose(&h, 8).unwrap(), vec![4]);
        let h: Vec<TokenId> = [&h[..], &[4, 5, 6]].concat();
        assert_eq!(d.propose(&h, 8).unwrap(), vec![7, 8, 9]);
    }

    #[test]
    fn greedy_keeps_the_agreeing_prefix() {
        assert_eq!(greedy_accept(&[5, 6, 9, 1], &[5, 6, 7]), (2, 9));
        assert_eq!(greedy_accept(&[5, 6, 7, 1], &[5, 6, 7]), (3, 1));
        assert_eq!(greedy_accept(&[4], &[]), (0, 4));
        assert_eq!(greedy_accept(&[4, 2], &[5]), (0, 4));
    }

    /// The emitted tokens are distributed as p[0], then p[1], whatever the draft.
    #[test]
    fn rejection_sampling_is_lossless() {
        let p0: Vec<f32> = vec![0.5, 0.2, 0.2, 0.1];
        let p1: Vec<f32> = vec![0.1, 0.1, 0.1, 0.7];
        let q0: Vec<f32> = vec![0.1, 0.6, 0.2, 0.1];
        let mut rng = Mt19937::new(42);
        let mut u = || rng.next_canonical();
        let n = 200_000;
        let cases: [(u32, Option<&Vec<f32>>); 3] = [(1, None), (0, None), (1, Some(&q0))];
        for (draft, q) in cases {
            let mut first = [0usize; 4];
            let mut second = [0usize; 4];
            let mut n_second = 0;
            for _ in 0..n {
                let qs: Vec<&[f32]> = q.map(|q| vec![q.as_slice()]).unwrap_or_default();
                let qref = q.map(|_| qs.as_slice());
                let draft = match q {
                    Some(q) => {
                        sample_weights(&q.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(), &mut u)
                    }
                    None => draft,
                };
                let (a, next) = rejection_accept(&[&p0, &p1], &[draft], qref, &mut u);
                let t0 = if a >= 1 { draft } else { next };
                first[t0 as usize] += 1;
                if a >= 1 {
                    second[next as usize] += 1;
                    n_second += 1;
                }
            }
            for i in 0..4 {
                let f = first[i] as f64 / n as f64;
                assert!(
                    (f - f64::from(p0[i])).abs() < 0.006,
                    "draft {draft} q {q:?}: token {i} {f} vs {}",
                    p0[i]
                );
                if n_second > 10_000 {
                    let g = second[i] as f64 / n_second as f64;
                    assert!((g - f64::from(p1[i])).abs() < 0.01, "second token {i}: {g}");
                }
            }
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax_t(&[1.0, 2.0, 3.0], 0.7);
        let s: f32 = p.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(p[2] > p[1] && p[1] > p[0]);
    }
}
