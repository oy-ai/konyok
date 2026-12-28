// SPDX-License-Identifier: Apache-2.0

//! Prefill-driven expert seeding for mixture-of-experts offload: a pure placement function that
//! turns the routing counts of one prefill into the experts to seed into the fast slots, so a
//! long prompt places experts immediately instead of waiting for per-token promotion.

use super::promote;

/// The experts to seed into the fast slots after a prefill, one row per layer, hottest first.
///
/// `hist` holds the routing counts of one prefill per (layer, expert) and `slots` the number of
/// experts to seed per layer. Returns [`None`] when the prefill is shorter than
/// `min_prefill_tokens`; otherwise each layer contributes its `slots[layer]` experts with the
/// highest counts. Ties break by the rank of the saved `profile` (hottest first, experts the
/// profile does not list rank last), then by expert id ascending.
///
/// ```
/// use konyok_cache::experts::seed;
/// let hist = vec![vec![5, 0, 9, 2, 0]];
/// let seeded = seed::seed_slots(&hist, &[2], None, 512, 1024);
/// assert_eq!(seeded, Some(vec![vec![2, 0]]));
/// ```
pub fn seed_slots(
    hist: &[Vec<u32>],
    slots: &[usize],
    profile: Option<&promote::Hotness>,
    min_prefill_tokens: usize,
    prefill_tokens: usize,
) -> Option<Vec<Vec<u32>>> {
    if prefill_tokens < min_prefill_tokens {
        return None;
    }
    let seeded = hist
        .iter()
        .enumerate()
        .map(|(layer, row)| {
            let keep = slots.get(layer).copied().unwrap_or(0);
            let mut ranks = vec![usize::MAX; row.len()];
            if let Some(hotness) = profile {
                for (rank, &expert) in hotness.ranked(layer).iter().enumerate() {
                    if let Some(slot) = ranks.get_mut(expert as usize) {
                        *slot = rank;
                    }
                }
            }
            let mut order: Vec<u32> = (0..row.len() as u32).collect();
            order.sort_by(|first, second| {
                row[*second as usize]
                    .cmp(&row[*first as usize])
                    .then_with(|| ranks[*first as usize].cmp(&ranks[*second as usize]))
                    .then(first.cmp(second))
            });
            order.truncate(keep);
            order
        })
        .collect();
    Some(seeded)
}

#[cfg(test)]
mod tests {
    use super::promote::Hotness;
    use super::seed_slots;

    #[test]
    fn expert_seed_short_prefill_none() {
        let hist = vec![vec![1, 2, 3]];
        assert_eq!(seed_slots(&hist, &[2], None, 512, 511), None);
        assert_eq!(
            seed_slots(&hist, &[2], None, 512, 512),
            Some(vec![vec![2, 1]])
        );
        assert_eq!(seed_slots(&[], &[2], None, 512, 0), None);
    }

    #[test]
    fn expert_seed_top_counts() {
        let hist = vec![vec![1, 7, 3, 0], vec![4, 4, 9, 1]];
        assert_eq!(
            seed_slots(&hist, &[2, 1], None, 512, 1024),
            Some(vec![vec![1, 2], vec![2]])
        );
        assert_eq!(
            seed_slots(&hist, &[3], None, 0, 1024),
            Some(vec![vec![1, 2, 0], vec![]])
        );
    }

    #[test]
    fn expert_seed_ties_use_profile() {
        let hist = vec![vec![3, 3, 0, 0], vec![5, 3, 0, 0]];
        let mut hotness = Hotness::new(2, 4, 0.999);
        hotness.observe(0, &[1, 1]);
        assert_eq!(
            seed_slots(&hist, &[1], Some(&hotness), 512, 1024),
            Some(vec![vec![1], vec![]])
        );
        assert_eq!(
            seed_slots(&hist, &[1], None, 512, 1024),
            Some(vec![vec![0], vec![]])
        );
        assert_eq!(
            seed_slots(&hist, &[1, 1], Some(&hotness), 512, 1024),
            Some(vec![vec![1], vec![0]])
        );
    }

    #[test]
    fn expert_seed_respects_slots_per_layer() {
        let hist = vec![vec![1, 2, 3], vec![9, 8, 7], vec![0, 0, 0]];
        assert_eq!(
            seed_slots(&hist, &[0, 2, 3], None, 512, 1024),
            Some(vec![vec![], vec![0, 1], vec![0, 1, 2]])
        );
        assert_eq!(
            seed_slots(&hist, &[5], None, 512, 1024),
            Some(vec![vec![2, 1, 0], vec![], vec![]])
        );
    }
}
