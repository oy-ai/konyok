// SPDX-License-Identifier: Apache-2.0

//! Eviction order for prompt-cache entries that carry agent hints: ephemeral
//! token ranges go first, then whole entries by ended session, priority and
//! recency, while the pinned prefix of a live session is never dropped.

use std::ops::Range;

/// Hints attached to a prompt-cache entry that steer which token ranges are
/// dropped first under memory pressure.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Hints {
    /// Higher values are kept longer; entries with lower priority are evicted
    /// first.
    pub priority: i8,
    /// Session the entry belongs to. `None` marks a finished turn whose
    /// session has ended, so its whole entry may be dropped.
    pub session: Option<String>,
    /// Number of leading tokens that stay cached while the session is live.
    pub pinned_prefix_tokens: usize,
    /// Token ranges that are never reused, such as closed reasoning spans.
    pub ephemeral: Vec<Range<usize>>,
}

/// One prompt-cache entry with the metadata the eviction order needs.
#[derive(Clone, Debug)]
pub struct Entry {
    /// Cache entry identifier.
    pub id: u64,
    /// Hints that steer this entry's eviction.
    pub hints: Hints,
    /// Timestamp of the most recent use, on the same clock as `now`.
    pub last_use: u64,
    /// Total number of tokens the entry holds.
    pub tokens: usize,
}

/// Returns the token ranges to drop from the prompt cache, first to last.
///
/// Ephemeral ranges come first. Whole entries follow, ordered by ended
/// session (`session` is `None`), then lower [`Hints::priority`], then older
/// [`Entry::last_use`]. The pinned prefix of a live session is never
/// returned, and an entry whose pinned prefix covers all of its tokens is
/// not evicted while its session is live. Timestamps after `now` are clamped
/// to `now`.
///
/// # Example
///
/// ```
/// use konyok_cache::retain::{eviction_order, Entry, Hints};
/// let entry = Entry {
///     id: 1,
///     hints: Hints { ephemeral: vec![8..12], ..Hints::default() },
///     last_use: 0,
///     tokens: 12,
/// };
/// assert_eq!(eviction_order(&[entry], 5), vec![(1, 8..12), (1, 0..12)]);
/// ```
pub fn eviction_order(entries: &[Entry], now: u64) -> Vec<(u64, Range<usize>)> {
    let mut sorted: Vec<&Entry> = entries.iter().collect();
    sorted.sort_by_key(|entry| eviction_key(entry, now));
    let mut order = Vec::new();
    for entry in &sorted {
        let pinned_end = protected_end(entry);
        for span in &entry.hints.ephemeral {
            let start = span.start.max(pinned_end);
            if start < span.end {
                order.push((entry.id, start..span.end));
            }
        }
    }
    for entry in sorted {
        let pinned_end = protected_end(entry);
        if pinned_end < entry.tokens {
            order.push((entry.id, pinned_end..entry.tokens));
        }
    }
    order
}

/// Sort key for whole-entry eviction: entries whose session has ended come
/// first, then lower priority, then older `last_use`.
fn eviction_key(entry: &Entry, now: u64) -> (bool, i8, u64) {
    (
        entry.hints.session.is_some(),
        entry.hints.priority,
        entry.last_use.min(now),
    )
}

/// End of the token prefix that must stay cached for this entry; zero when
/// the session has ended.
fn protected_end(entry: &Entry) -> usize {
    if entry.hints.session.is_some() {
        entry.hints.pinned_prefix_tokens.min(entry.tokens)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live_hints() -> Hints {
        Hints {
            session: Some("session".into()),
            ..Hints::default()
        }
    }

    #[test]
    fn retain_hint_ephemeral_first() {
        let stale = Entry {
            id: 2,
            hints: live_hints(),
            last_use: 50,
            tokens: 25,
        };
        let closed_span = 10..20;
        let fresh = Entry {
            id: 1,
            hints: Hints {
                ephemeral: vec![closed_span],
                ..live_hints()
            },
            last_use: 100,
            tokens: 30,
        };
        let order = eviction_order(&[stale, fresh], 200);
        assert_eq!(order, vec![(1, 10..20), (2, 0..25), (1, 0..30)]);
    }

    #[test]
    fn retain_hint_priority_then_recency() {
        let newest = Entry {
            id: 1,
            hints: Hints {
                priority: 5,
                ..live_hints()
            },
            last_use: 100,
            tokens: 10,
        };
        let older = Entry {
            id: 2,
            hints: Hints {
                priority: 5,
                ..live_hints()
            },
            last_use: 50,
            tokens: 10,
        };
        let plain = Entry {
            id: 3,
            hints: Hints {
                priority: 0,
                ..live_hints()
            },
            last_use: 10,
            tokens: 10,
        };
        let urgent = Entry {
            id: 4,
            hints: Hints {
                priority: -3,
                ..live_hints()
            },
            last_use: 200,
            tokens: 10,
        };
        let order = eviction_order(&[newest, older, plain, urgent], 300);
        assert_eq!(order, vec![(4, 0..10), (3, 0..10), (2, 0..10), (1, 0..10)]);
    }

    #[test]
    fn retain_hint_pinned_prefix_kept() {
        let live = Entry {
            id: 1,
            hints: Hints {
                pinned_prefix_tokens: 12,
                ..live_hints()
            },
            last_use: 10,
            tokens: 40,
        };
        let finished = Entry {
            id: 2,
            hints: Hints {
                pinned_prefix_tokens: 12,
                ..Hints::default()
            },
            last_use: 20,
            tokens: 40,
        };
        let sealed = Entry {
            id: 3,
            hints: Hints {
                pinned_prefix_tokens: 50,
                ..live_hints()
            },
            last_use: 30,
            tokens: 40,
        };
        let order = eviction_order(&[live, finished, sealed], 100);
        assert_eq!(order, vec![(2, 0..40), (1, 12..40)]);
    }

    #[test]
    fn retain_hint_default_is_plain_recency() {
        assert_eq!(
            Hints::default(),
            Hints {
                priority: 0,
                session: None,
                pinned_prefix_tokens: 0,
                ephemeral: Vec::new()
            }
        );
        let newest = Entry {
            id: 1,
            hints: Hints::default(),
            last_use: 90,
            tokens: 7,
        };
        let middle = Entry {
            id: 3,
            hints: Hints::default(),
            last_use: 40,
            tokens: 5,
        };
        let oldest = Entry {
            id: 2,
            hints: Hints::default(),
            last_use: 10,
            tokens: 9,
        };
        let order = eviction_order(&[newest, middle, oldest], 100);
        assert_eq!(order, vec![(2, 0..9), (3, 0..5), (1, 0..7)]);
    }
}
