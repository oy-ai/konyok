// SPDX-License-Identifier: Apache-2.0

//! In-batch prefix-cache admission: which waiting requests to prefill now.
//!
//! When several requests arrive with the same system prompt, prefilling each one repeats the same
//! work: the first request publishes the prefix to the prompt cache and the rest hit it.
//! [`admission_order`] therefore skips a waiting request whose cached prefix is short while
//! another request with the same [`prefix_key`] is already being prefilled, so the cache is
//! published once and the waiters reuse it. The scheduler adopts this by passing its waiting
//! queue; the module is a pure function of its inputs.

use crate::prompt::block_hashes;
use konyok_tokenizer::TokenId;
use std::collections::HashSet;

/// Tuning of [`admission_order`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmitTuning {
    /// Tokens of the shared prefix a group of same-prompt requests covers.
    pub group_tokens: usize,
    /// Requests with at most this many cached tokens wait for the prefix to be published.
    pub deprioritize_cached: usize,
    /// Waiting entries reordered by `longest_prefix_first`.
    pub window: usize,
    /// Order the window by descending `cached_tokens` instead of FIFO.
    pub longest_prefix_first: bool,
    /// Deferrals after which a request is admitted anyway.
    pub max_defer_steps: usize,
}

impl Default for AdmitTuning {
    fn default() -> Self {
        Self {
            group_tokens: 512,
            deprioritize_cached: 32,
            window: 64,
            longest_prefix_first: false,
            max_defer_steps: 8,
        }
    }
}

/// One waiting request as the admission decision sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Waiting {
    /// [`prefix_key`] of the request's prompt, `None` when it does not fill one page.
    pub key: Option<u64>,
    /// Tokens of the prompt already in the prompt cache.
    pub cached_tokens: usize,
    /// How many admission steps skipped this request.
    pub deferred_steps: usize,
}

/// The key of the shared prefix a request can reuse: the chain hash of the first
/// `min(tokens.len(), group_tokens)` tokens rounded down to whole pages of `page_tokens`.
/// `None` when the prompt does not even fill one page.
///
/// ```
/// # use konyok_cache::admit::prefix_key;
/// let tokens = vec![7_u32; 64];
/// assert!(prefix_key(&tokens, 32, 512).is_some());
/// assert_eq!(prefix_key(&tokens[..31], 32, 512), None);
/// ```
pub fn prefix_key(tokens: &[TokenId], page_tokens: usize, group_tokens: usize) -> Option<u64> {
    if page_tokens == 0 {
        return None;
    }
    let group = tokens.len().min(group_tokens);
    let pages = (group / page_tokens) * page_tokens;
    if pages == 0 {
        return None;
    }
    block_hashes(&tokens[..pages], page_tokens).last().copied()
}

/// The indices into `waiting` to admit to prefill now, at most `free_slots`, in FIFO order.
///
/// A request whose `cached_tokens` is at most `cfg.deprioritize_cached` and whose `key` matches a
/// request admitted earlier in this call or one in `in_prefill` is skipped: the in-flight request
/// publishes the prefix and the skipped one hits the cache once it is there. A request deferred
/// `cfg.max_defer_steps` times is admitted anyway, so no request starves. With
/// `cfg.longest_prefix_first`, the first `cfg.window` entries are ordered by `cached_tokens`
/// descending (stable) before this rule.
pub fn admission_order(
    waiting: &[Waiting],
    in_prefill: &[u64],
    free_slots: usize,
    cfg: &AdmitTuning,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..waiting.len()).collect();
    if cfg.longest_prefix_first {
        let head = order.len().min(cfg.window);
        order[..head].sort_by(|left, right| {
            waiting[*right]
                .cached_tokens
                .cmp(&waiting[*left].cached_tokens)
        });
    }
    let mut admitted: Vec<usize> = Vec::new();
    let mut admitted_keys: HashSet<u64> = HashSet::new();
    for index in order {
        if admitted.len() == free_slots {
            break;
        }
        let request = &waiting[index];
        let shared = request
            .key
            .is_some_and(|key| admitted_keys.contains(&key) || in_prefill.contains(&key));
        if shared
            && request.cached_tokens <= cfg.deprioritize_cached
            && request.deferred_steps < cfg.max_defer_steps
        {
            continue;
        }
        admitted.push(index);
        if let Some(key) = request.key {
            admitted_keys.insert(key);
        }
    }
    admitted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(key: Option<u64>, cached_tokens: usize, deferred_steps: usize) -> Waiting {
        Waiting {
            key,
            cached_tokens,
            deferred_steps,
        }
    }

    #[test]
    fn admit_prefix_fifo_when_distinct() {
        let cfg = AdmitTuning::default();
        let waiting: Vec<Waiting> = (0..6_u32)
            .map(|slot| entry(Some(0x1000 + u64::from(slot)), 0, 0))
            .collect();
        assert_eq!(admission_order(&waiting, &[], 4, &cfg), vec![0, 1, 2, 3]);
        assert_eq!(
            admission_order(&waiting, &[], 10, &cfg),
            vec![0, 1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn admit_prefix_one_per_group() {
        let cfg = AdmitTuning::default();
        let shared = 0xa11ce;
        let waiting = vec![
            entry(Some(shared), 0, 0),
            entry(Some(shared), 0, 0),
            entry(Some(shared), 0, 0),
            entry(Some(0xbeef), 0, 0),
        ];
        assert_eq!(admission_order(&waiting, &[], 4, &cfg), vec![0, 3]);
    }

    #[test]
    fn admit_prefix_waits_on_in_prefill() {
        let cfg = AdmitTuning::default();
        let shared = 0xc0ffee;
        let waiting = vec![entry(Some(shared), 12, 0), entry(Some(0xf00d), 0, 0)];
        assert_eq!(admission_order(&waiting, &[shared], 2, &cfg), vec![1]);
    }

    #[test]
    fn admit_prefix_cached_not_deferred() {
        let cfg = AdmitTuning::default();
        let shared = 0xa5a5;
        let waiting = vec![entry(Some(shared), cfg.deprioritize_cached + 1, 0)];
        assert_eq!(admission_order(&waiting, &[shared], 1, &cfg), vec![0]);
    }

    #[test]
    fn admit_prefix_no_starvation() {
        let cfg = AdmitTuning::default();
        let shared = 0xd00d;
        let waiting = vec![
            entry(Some(shared), 0, cfg.max_defer_steps - 1),
            entry(Some(shared), 0, cfg.max_defer_steps),
        ];
        assert_eq!(admission_order(&waiting, &[shared], 2, &cfg), vec![1]);
    }

    #[test]
    fn admit_prefix_window_reorder() {
        let cfg = AdmitTuning {
            longest_prefix_first: true,
            window: 3,
            ..AdmitTuning::default()
        };
        let waiting: Vec<Waiting> = [1_usize, 9, 5, 7, 2]
            .iter()
            .map(|&cached| entry(None, cached, 0))
            .collect();
        assert_eq!(admission_order(&waiting, &[], 5, &cfg), vec![1, 2, 0, 3, 4]);
        let stable: Vec<Waiting> = [5_usize, 5, 3]
            .iter()
            .map(|&cached| entry(None, cached, 0))
            .collect();
        assert_eq!(admission_order(&stable, &[], 3, &cfg), vec![0, 1, 2]);
    }

    #[test]
    fn admit_prefix_key_needs_full_page() {
        let tokens: Vec<TokenId> = (1..=600_u32).collect();
        assert_eq!(prefix_key(&tokens[..31], 32, 512), None);
        assert!(prefix_key(&tokens[..32], 32, 512).is_some());
        assert_eq!(prefix_key(&tokens, 32, 16), None);
        let full = prefix_key(&tokens, 32, 512);
        assert!(full.is_some());
        assert_eq!(full, prefix_key(&tokens[..512], 32, 512));
        assert_eq!(full, prefix_key(&tokens[..600], 32, 512));
        let mut changed = tokens.clone();
        changed[512] = 4242;
        assert_eq!(full, prefix_key(&changed, 32, 512));
        changed[0] = 4242;
        assert_ne!(full, prefix_key(&changed, 32, 512));
    }
}
