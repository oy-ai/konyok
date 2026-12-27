// SPDX-License-Identifier: Apache-2.0

//! Wave planning for expert offload: a step that needs more distinct experts than the pool has
//! slots runs them in waves. [`plan_waves`] orders the demand — resident experts first, then the
//! missing ones, each expert exactly once, at most `slots` per wave — and
//! [`combine_order_independent`] sums the per-(token, rank) weighted expert rows in rank order,
//! so the result is bit-identical whatever the wave split.

/// Split the distinct experts of one step into waves of at most `slots` experts each.
///
/// `distinct` may repeat experts and may be unordered; every distinct expert lands in exactly one
/// wave. The resident experts (those `resident` accepts) are listed first in ascending expert id,
/// then the missing ones in ascending expert id, so wave 0 starts with every expert that needs no
/// copy and the missing ones fill the remaining wave positions. `slots == 0` behaves like `1`:
/// one expert per wave. An empty `distinct` yields no waves.
///
/// ```
/// # use konyok_cache::experts::waves::plan_waves;
/// let resident = |expert: u32| expert == 2 || expert == 8;
/// let waves = plan_waves(&[5, 2, 8, 1, 0], &resident, 4);
/// assert_eq!(waves, vec![vec![2, 8, 0, 1], vec![5]]);
/// ```
pub fn plan_waves(distinct: &[u32], resident: &dyn Fn(u32) -> bool, slots: usize) -> Vec<Vec<u32>> {
    let mut experts = distinct.to_vec();
    experts.sort_unstable();
    experts.dedup();
    let (resident_experts, missing_experts): (Vec<u32>, Vec<u32>) =
        experts.into_iter().partition(|expert| resident(*expert));
    resident_experts
        .into_iter()
        .chain(missing_experts)
        .collect::<Vec<u32>>()
        .chunks(slots.max(1))
        .map(|wave| wave.to_vec())
        .collect()
}

/// Sum the weighted expert rows of each token in rank order, independent of the wave split.
///
/// `weighted[token][rank]` is the output row of the expert chosen at that rank, already
/// multiplied by the router weight. The ranks `0..rank_count` of a token are added in rank
/// order, starting from `0.0`. Rows are stored by (token, rank) rather than by wave, so the
/// sum is bit-identical no matter how the experts were split into waves. Every rank of one
/// token has the same row width; a token without ranks yields an empty row.
pub fn combine_order_independent(weighted: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
    weighted
        .iter()
        .map(|rows| {
            let mut total: Vec<f32> = vec![0.0; rows.first().map_or(0, Vec::len)];
            for row in rows {
                for (element, value) in total.iter_mut().zip(row.iter()) {
                    *element += *value;
                }
            }
            total
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resident_set(resident: &[u32]) -> impl Fn(u32) -> bool + '_ {
        move |expert| resident.contains(&expert)
    }

    fn expert_output(expert: u32, token: usize) -> Vec<f32> {
        (0..4u32)
            .map(|element| (expert * 31 + token as u32 * 17 + element) as f32 * 0.25)
            .collect()
    }

    fn router_weight(rank: usize) -> f32 {
        1.0 / (rank as f32 + 1.0)
    }

    fn fill_table(plan: &[Vec<u32>], routing: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
        let rank_count = routing.first().map_or(0, Vec::len);
        let mut table = vec![vec![Vec::new(); rank_count]; routing.len()];
        for wave in plan {
            for &expert in wave {
                for (token, ranks) in routing.iter().enumerate() {
                    for (rank, chosen) in ranks.iter().enumerate() {
                        if *chosen == expert {
                            let weight = router_weight(rank);
                            table[token][rank] = expert_output(expert, token)
                                .iter()
                                .map(|value| value * weight)
                                .collect();
                        }
                    }
                }
            }
        }
        table
    }

    fn to_bits(rows: &[Vec<f32>]) -> Vec<u32> {
        rows.iter().flatten().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn expert_waves_all_resident_one_wave() {
        let resident = resident_set(&[2, 5, 7]);
        let waves = plan_waves(&[7, 2, 5, 2], &resident, 4);
        assert_eq!(waves, vec![vec![2, 5, 7]]);
        assert!(plan_waves(&[], &resident, 4).is_empty());
    }

    #[test]
    fn expert_waves_split_by_slots() {
        let absent = |expert: u32| expert == 1000;
        let distinct = [4, 0, 2, 6, 1];
        let waves = plan_waves(&distinct, &absent, 2);
        assert_eq!(waves, vec![vec![0, 1], vec![2, 4], vec![6]]);
        assert!(waves.iter().all(|wave| wave.len() <= 2));
        assert_eq!(
            plan_waves(&distinct, &absent, 0),
            vec![vec![0], vec![1], vec![2], vec![4], vec![6]]
        );
    }

    #[test]
    fn expert_waves_resident_first() {
        let resident = resident_set(&[8, 2]);
        let waves = plan_waves(&[5, 2, 8, 1, 0], &resident, 4);
        assert_eq!(waves, vec![vec![2, 8, 0, 1], vec![5]]);
        assert_eq!(waves[0][..2], vec![2, 8][..]);
    }

    #[test]
    fn expert_waves_each_once() {
        let resident = resident_set(&[1, 9]);
        let waves = plan_waves(&[9, 3, 1, 3, 9, 0, 5, 1], &resident, 3);
        let flattened: Vec<u32> = waves.concat();
        let mut sorted = flattened.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, vec![0, 1, 3, 5, 9]);
        assert_eq!(flattened.len(), 5);
        assert!(waves.iter().all(|wave| !wave.is_empty() && wave.len() <= 3));
    }

    #[test]
    fn expert_waves_sum_independent_of_split() {
        let routing: Vec<Vec<u32>> =
            vec![vec![3, 6], vec![1, 3], vec![6, 0], vec![0, 7], vec![3, 1]];
        let distinct: Vec<u32> = routing.concat();
        let resident = resident_set(&[0, 6]);
        let narrow = plan_waves(&distinct, &resident, 2);
        let wide = plan_waves(&distinct, &resident, 8);
        assert_eq!(wide.len(), 1);
        assert!(narrow.len() > 1);
        let narrow_table = fill_table(&narrow, &routing);
        let wide_table = fill_table(&wide, &routing);
        assert_eq!(
            to_bits(&narrow_table.concat()),
            to_bits(&wide_table.concat())
        );
        let narrow_sum = combine_order_independent(&narrow_table);
        let wide_sum = combine_order_independent(&wide_table);
        assert_eq!(to_bits(&narrow_sum), to_bits(&wide_sum));
    }
}
