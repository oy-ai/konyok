// SPDX-License-Identifier: Apache-2.0

//! Aggregate statistics over a routing [`trace`](crate::experts::trace): per-layer expert use
//! counts, the Gini concentration of each, the top-N coverage curve, temporal reuse between
//! consecutive tokens and the distinct expert bytes each token touches; [`compute`] makes a
//! serde-serialisable [`ExpertStats`] report.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use super::trace::{Record, TraceHeader};

/// A serialisable summary of one routing trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertStats {
    pub use_counts: Vec<Vec<u64>>,
    pub inequality: Vec<f64>,
    pub coverage: Vec<Vec<f64>>,
    pub reuse_probability: f64,
    pub distinct_bytes: Vec<u64>,
}

/// Gini coefficient and top-N coverage curve of one use distribution (zeros for an empty one).
fn use_summary(counts: &[u64]) -> (f64, Vec<f64>) {
    let total: u64 = counts.iter().sum();
    let size = counts.len();
    if total == 0 {
        return (0.0, vec![0.0; size + 1]);
    }
    let mut sorted = counts.to_vec();
    sorted.sort_unstable();
    let mut curve = Vec::with_capacity(size + 1);
    curve.push(0.0);
    let mut running = 0u64;
    for count in sorted.iter().rev() {
        running += count;
        curve.push(running as f64 / total as f64);
    }
    if size < 2 {
        return (0.0, curve);
    }
    let weighted: u128 = sorted
        .iter()
        .enumerate()
        .map(|(index, count)| (index as u128 + 1) * (*count as u128))
        .sum();
    let size_float = size as f64;
    let inequality =
        2.0 * weighted as f64 / (size_float * total as f64) - (size_float + 1.0) / size_float;
    (inequality, curve)
}

/// Experts chosen at one position of a (sequence, layer) run that the next position chooses again.
fn temporal_reuse(records: &[Record]) -> f64 {
    let mut groups: BTreeMap<(u16, u16), Vec<&Record>> = BTreeMap::new();
    for record in records {
        groups
            .entry((record.sequence, record.layer))
            .or_default()
            .push(record);
    }
    let mut reused = 0u64;
    let mut available = 0u64;
    for group in groups.values() {
        let mut ordered: Vec<&Record> = group.to_vec();
        ordered.sort_by_key(|record| record.position);
        for pair in ordered.windows(2) {
            let first: HashSet<u16> = pair[0].chosen_experts.iter().copied().collect();
            let second: HashSet<u16> = pair[1].chosen_experts.iter().copied().collect();
            available += first.len() as u64;
            reused += first.intersection(&second).count() as u64;
        }
    }
    if available == 0 {
        return 0.0;
    }
    reused as f64 / available as f64
}

/// Distinct `(layer, expert)` byte totals per token, in first-appearance order.
fn distinct_expert_bytes(records: &[Record], header: &TraceHeader) -> Vec<u64> {
    let mut order: Vec<(u16, u32)> = Vec::new();
    let mut touched: BTreeMap<(u16, u32), HashSet<(u16, u16)>> = BTreeMap::new();
    for record in records {
        let token = (record.sequence, record.position);
        if !touched.contains_key(&token) {
            order.push(token);
        }
        let experts = touched.entry(token).or_default();
        for expert in &record.chosen_experts {
            experts.insert((record.layer, *expert));
        }
    }
    order
        .iter()
        .map(|token| {
            touched.get(token).map_or(0, |set| {
                set.iter()
                    .map(|&(layer, _)| {
                        let projection = header.expert_bytes.get(layer as usize);
                        projection.map_or(0, |[gate, up, down]| {
                            u64::from(*gate) + u64::from(*up) + u64::from(*down)
                        })
                    })
                    .sum()
            })
        })
        .collect()
}

/// The five metrics over `records`, sized by `header`; out-of-geometry ids are ignored.
pub fn compute(records: &[Record], header: &TraceHeader) -> ExpertStats {
    let layer_count = header.layer_count as usize;
    let expert_count = header.expert_count as usize;
    let mut use_counts = vec![vec![0u64; expert_count]; layer_count];
    for record in records {
        let layer = record.layer as usize;
        if layer < layer_count {
            for expert in &record.chosen_experts {
                if (*expert as usize) < expert_count {
                    use_counts[layer][*expert as usize] += 1;
                }
            }
        }
    }
    let mut inequality = Vec::with_capacity(layer_count);
    let mut coverage = Vec::with_capacity(layer_count);
    for counts in &use_counts {
        let (coefficient, curve) = use_summary(counts);
        inequality.push(coefficient);
        coverage.push(curve);
    }
    ExpertStats {
        use_counts,
        inequality,
        coverage,
        reuse_probability: temporal_reuse(records),
        distinct_bytes: distinct_expert_bytes(records, header),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::trace::{routed, sample_header};

    #[test]
    fn uniform_inequality() {
        let header = sample_header(1, 4, 1, 32);
        let records: Vec<Record> = (0..8)
            .map(|position| routed(0, position, 0, &[position as u16 % 4]))
            .collect();
        let stats = compute(&records, &header);
        assert_eq!(stats.use_counts[0], vec![2, 2, 2, 2]);
        assert!(stats.inequality[0].abs() < 1e-12);
    }

    #[test]
    fn all_same_coverage() {
        let header = sample_header(1, 4, 1, 32);
        let records: Vec<Record> = (0..6)
            .map(|position| routed(0, position, 0, &[0]))
            .collect();
        let stats = compute(&records, &header);
        assert_eq!(stats.use_counts[0], vec![6, 0, 0, 0]);
        assert_eq!(stats.coverage[0][1], 1.0);
        assert!(stats.inequality[0] > 0.7);
    }

    #[test]
    fn skewed_monotone_coverage() {
        let header = sample_header(1, 4, 1, 32);
        let picks = [0u16, 0, 0, 0, 1, 1, 2, 3];
        let records = picks
            .iter()
            .enumerate()
            .map(|(position, expert)| routed(0, position as u32, 0, &[*expert]))
            .collect::<Vec<Record>>();
        let stats = compute(&records, &header);
        let curve = &stats.coverage[0];
        assert_eq!(curve, &vec![0.0, 0.5, 0.75, 0.875, 1.0]);
        for index in 1..curve.len() {
            assert!(curve[index] >= curve[index - 1]);
        }
    }

    #[test]
    fn temporal_reuse() {
        let header = sample_header(1, 4, 2, 32);
        let records: Vec<Record> = (0..4)
            .map(|position| routed(0, position, 0, &[1, 2]))
            .collect();
        let stats = compute(&records, &header);
        assert_eq!(stats.reuse_probability, 1.0);
        assert_eq!(stats.distinct_bytes, vec![192, 192, 192, 192]);
    }
}
