// SPDX-License-Identifier: Apache-2.0

//! Per-layer expert cache slot allocation over miss curves: [`allocate`] splits a slot budget
//! across layers to minimise the summed expected miss bytes, [`curves_from_trace`] builds each
//! layer's expected miss curve from a routing [`trace`](crate::experts::trace) by LRU stack
//! distance.

use std::collections::HashSet;

use super::trace::{Record, TraceHeader};

/// A marginal gain that grows over the previous one by no more than this slack still counts as
/// convex: curves derived from integer miss counts carry float rounding of this order.
const CONVEX_SLACK: f64 = 1e-9;

/// Slots per layer that minimise the summed expected miss bytes of `miss_bytes`.
///
/// `miss_bytes[layer][slots]` is the expected miss bytes per token of `layer` with `slots`
/// slots, indexed `0..=capacity` and non-increasing in `slots`. Every layer starts at
/// `min_per_layer` (capped by its capacity) and each remaining slot goes to the layer with the
/// largest marginal gain `miss_bytes[layer][slots] - miss_bytes[layer][slots + 1]`, ties to the
/// lower layer: exact while every curve is convex (its marginal gains do not grow), and a
/// dynamic program over (layer, slots used) replaces the greedy when any curve is not.
///
/// When `total_slots` is at most `layers * min_per_layer`, every layer gets `min_per_layer` and
/// the sum exceeds `total_slots`; slots above the summed capacity cannot be placed, so the sum
/// saturates at the capacity. With no layers the result is empty.
pub fn allocate(miss_bytes: &[Vec<f64>], total_slots: usize, min_per_layer: usize) -> Vec<usize> {
    let layers = miss_bytes.len();
    if layers == 0 {
        return Vec::new();
    }
    let capacities: Vec<usize> = miss_bytes
        .iter()
        .map(|curve| curve.len().saturating_sub(1))
        .collect();
    let floors: Vec<usize> = capacities
        .iter()
        .map(|capacity| min_per_layer.min(*capacity))
        .collect();
    let floor_total: usize = floors.iter().sum();
    if total_slots <= floor_total {
        return floors;
    }
    let headroom: Vec<usize> = capacities
        .iter()
        .zip(&floors)
        .map(|(capacity, floor)| capacity - floor)
        .collect();
    let spare: usize = headroom.iter().sum();
    let distribute = (total_slots - floor_total).min(spare);
    if miss_bytes.iter().any(|curve| not_convex(curve)) {
        program_allocation(miss_bytes, floors, &headroom, distribute)
    } else {
        let mut slots = floors;
        greedy_allocation(&mut slots, miss_bytes, distribute);
        slots
    }
}

/// True when some marginal gain `curve[step] - curve[step + 1]` grows over the previous gain by
/// more than [`CONVEX_SLACK`]: greedy on marginal gain is only exact while gains shrink.
fn not_convex(curve: &[f64]) -> bool {
    let mut previous_gain = None;
    for step in 1..curve.len() {
        let gain = curve[step - 1] - curve[step];
        if previous_gain.is_some_and(|before| gain > before + CONVEX_SLACK) {
            return true;
        }
        previous_gain = Some(gain);
    }
    false
}

/// Hand each of `distribute` spare slots to the layer with the largest marginal gain at its
/// current slot count, ties to the lower layer; a layer never passes `curve.len() - 1`.
fn greedy_allocation(slots: &mut [usize], curves: &[Vec<f64>], distribute: usize) {
    for _ in 0..distribute {
        let mut chosen: Option<usize> = None;
        let mut best_gain = f64::NEG_INFINITY;
        for (layer, curve) in curves.iter().enumerate() {
            if slots[layer] + 1 >= curve.len() {
                continue;
            }
            let gain = curve[slots[layer]] - curve[slots[layer] + 1];
            if gain > best_gain {
                best_gain = gain;
                chosen = Some(layer);
            }
        }
        match chosen {
            Some(layer) => slots[layer] += 1,
            None => break,
        }
    }
}

/// Exact allocation by dynamic programming over (layer, spare slots beyond the floors):
/// `best[extra]` is the minimum summed miss bytes of the layers seen so far at exactly `extra`
/// spare slots and `choices[layer][extra]` the spare count that reaches it, backtracked from
/// `distribute`.
fn program_allocation(
    curves: &[Vec<f64>],
    floors: Vec<usize>,
    headroom: &[usize],
    distribute: usize,
) -> Vec<usize> {
    let mut best = vec![f64::INFINITY; distribute + 1];
    best[0] = 0.0;
    let mut choices: Vec<Vec<usize>> = Vec::with_capacity(curves.len());
    for (layer, curve) in curves.iter().enumerate() {
        let floor = floors[layer];
        let spare = headroom[layer];
        let mut next = vec![f64::INFINITY; distribute + 1];
        let mut pick = vec![0usize; distribute + 1];
        for used in 0..=distribute {
            if best[used].is_infinite() {
                continue;
            }
            for extra in 0..=(spare.min(distribute - used)) {
                let cost = best[used] + curve[floor + extra];
                if cost < next[used + extra] {
                    next[used + extra] = cost;
                    pick[used + extra] = extra;
                }
            }
        }
        best = next;
        choices.push(pick);
    }
    let mut slots = floors;
    let mut extra = distribute;
    for (layer, choice) in choices.iter().enumerate().rev() {
        let given = choice[extra];
        slots[layer] += given;
        extra -= given;
    }
    slots
}

/// Expected miss bytes per token of every layer at every slot count `0..=max_slots`, from a
/// routing [`trace`](crate::experts::trace).
///
/// Per layer, keep a recency stack of expert ids: an access's depth is its position in the
/// stack (0 = most recent) and, with `slots` slots, an access misses exactly when its depth is
/// at least `slots`; an expert never seen before misses at every size.
/// `curve[layer][slots] = misses * layer_bytes / tokens`, where `misses` counts the layer's
/// accesses at depth >= `slots`, `layer_bytes` sums the layer's `[gate, up, down]` expert bytes
/// and `tokens` counts the distinct `(sequence, position)` pairs; ids outside the header
/// geometry are ignored and a trace without tokens yields zero curves.
pub fn curves_from_trace(
    records: &[Record],
    header: &TraceHeader,
    max_slots: usize,
) -> Vec<Vec<f64>> {
    let layer_count = header.layer_count as usize;
    let expert_count = header.expert_count as usize;
    let mut tokens: HashSet<(u16, u32)> = HashSet::new();
    let mut depth_counts: Vec<Vec<usize>> = vec![vec![0; max_slots + 1]; layer_count];
    let mut stacks: Vec<Vec<u16>> = vec![Vec::new(); layer_count];
    for record in records {
        tokens.insert((record.sequence, record.position));
        let layer = record.layer as usize;
        if layer >= layer_count {
            continue;
        }
        for expert in &record.chosen_experts {
            if *expert as usize >= expert_count {
                continue;
            }
            let stack = &mut stacks[layer];
            let seen_at = stack.iter().position(|expert_id| *expert_id == *expert);
            let depth = match seen_at {
                Some(index) => {
                    stack.remove(index);
                    index.min(max_slots)
                }
                None => max_slots,
            };
            stack.insert(0, *expert);
            depth_counts[layer][depth] += 1;
        }
    }
    let token_count = tokens.len().max(1);
    let mut curves = vec![vec![0.0; max_slots + 1]; layer_count];
    for (layer, history) in depth_counts.iter().enumerate() {
        let layer_bytes = header
            .expert_bytes
            .get(layer)
            .map_or(0u64, |[gate, up, down]| {
                u64::from(*gate) + u64::from(*up) + u64::from(*down)
            });
        let mut suffix = 0usize;
        for slots in (0..=max_slots).rev() {
            suffix += history[slots];
            curves[layer][slots] = suffix as f64 * layer_bytes as f64 / token_count as f64;
        }
    }
    curves
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experts::trace::{routed, sample_header};

    #[test]
    fn expert_allocation_equal_curves_split_evenly() {
        let curve = vec![100.0, 60.0, 40.0, 30.0];
        assert_eq!(allocate(&[curve.clone(), curve], 4, 0), vec![2, 2]);
        assert!(allocate(&[], 0, 0).is_empty());
    }

    #[test]
    fn expert_allocation_skewed_layer_gets_more() {
        let curves = vec![
            vec![100.0, 50.0, 20.0, 5.0, 0.0],
            vec![100.0, 98.0, 96.0, 94.0, 92.0],
        ];
        assert_eq!(allocate(&curves, 4, 1), vec![3, 1]);
    }

    #[test]
    fn expert_allocation_respects_min() {
        let curve = vec![100.0, 50.0, 0.0];
        assert_eq!(allocate(&[curve.clone(), curve.clone()], 4, 1), vec![2, 2]);
        assert_eq!(allocate(&[curve.clone(), curve], 1, 2), vec![2, 2]);
    }

    #[test]
    fn expert_allocation_nonconvex_uses_dp() {
        let curves = vec![vec![10.0, 10.0, 0.0], vec![10.0, 5.0, 4.0]];
        assert_eq!(allocate(&curves, 2, 0), vec![2, 0]);
    }

    #[test]
    fn expert_allocation_saturates_at_capacity() {
        let curve = vec![100.0, 50.0, 0.0];
        assert_eq!(allocate(&[curve.clone(), curve], 9, 0), vec![2, 2]);
        assert_eq!(allocate(&[vec![5.0, 0.0]], 3, 5), vec![1]);
    }

    #[test]
    fn expert_allocation_stack_distance_curve() {
        let header = sample_header(2, 4, 1, 32);
        let records = vec![
            routed(0, 0, 0, &[1]),
            routed(0, 1, 0, &[1]),
            routed(0, 2, 0, &[2]),
            routed(0, 3, 0, &[1]),
        ];
        let curves = curves_from_trace(&records, &header, 3);
        assert_eq!(
            curves,
            vec![vec![96.0, 72.0, 48.0, 48.0], vec![0.0, 0.0, 0.0, 0.0]]
        );
    }

    #[test]
    fn expert_allocation_curves_ignore_foreign_ids() {
        let header = sample_header(2, 4, 1, 32);
        let records = vec![
            routed(0, 0, 5, &[1]),
            routed(0, 1, 0, &[9]),
            routed(0, 1, 0, &[1]),
            routed(0, 2, 0, &[1]),
        ];
        let curves = curves_from_trace(&records, &header, 1);
        assert_eq!(curves, vec![vec![64.0, 32.0], vec![0.0, 0.0]]);
    }
}
