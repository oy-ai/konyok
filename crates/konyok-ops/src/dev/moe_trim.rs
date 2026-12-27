// SPDX-License-Identifier: Apache-2.0

//! Tail trimming for MoE router gate weights: a layer with an offline-calibrated sensitivity may drop
//! its lowest-weight routed experts once the squared share of the dropped gate mass, times that
//! sensitivity, stays within the layer's threshold. Pure rule code; the graph rewrite and the offline
//! calibration come in a later step.

/// The smallest keep count `>= min_keep` for which the dropped tail satisfies
/// `alpha_tail^2 * sensitivity <= threshold`: `alpha_tail` is the share of the total gate mass carried by
/// the experts dropped past the first `count`, and `weights_sorted_descending` holds the layer's
/// routed-expert gate weights sorted by weight descending. A `threshold` of 0 is exact mode: every expert
/// is kept, bit-identical to no trimming. A `min_keep` above the slice length is clamped to it; weights
/// that do not sum to a positive total carry no droppable mass, so the clamped `min_keep` is returned.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn experts_to_keep(
    weights_sorted_descending: &[f32],
    sensitivity: f32,
    threshold: f32,
    min_keep: usize,
) -> usize {
    let full = weights_sorted_descending.len();
    if threshold == 0.0 {
        return full;
    }
    let total: f32 = weights_sorted_descending.iter().sum();
    if total.is_nan() || total <= 0.0 {
        return min_keep.min(full);
    }
    for kept in min_keep.min(full)..=full {
        let alpha_tail: f32 = weights_sorted_descending[kept..].iter().sum::<f32>() / total;
        if alpha_tail * alpha_tail * sensitivity <= threshold {
            return kept;
        }
    }
    full
}

/// Rescales the first `k` gate weights in place so that they sum to 1.0, the renormalization a router
/// performs after selecting its top-k experts. Call it only for models whose router renormalizes top-k
/// weights (the documented flag); a router that keeps raw gate weights must not be rescaled. Entries past
/// `k` are untouched; a `k` of 0, a `k` beyond the slice length, or a first-`k` total that is not positive
/// leaves the slice unchanged.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn renormalize(weights: &mut [f32], k: usize) {
    let kept = k.min(weights.len());
    if kept == 0 {
        return;
    }
    let total: f32 = weights[..kept].iter().sum();
    if total.is_nan() || total <= 0.0 {
        return;
    }
    for weight in &mut weights[..kept] {
        *weight /= total;
    }
}

#[cfg(test)]
mod tests {
    use super::{experts_to_keep, renormalize};

    const GATE_WEIGHTS: [f32; 8] = [0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.01, 0.01];

    #[test]
    fn moe_trim_exact_keeps_all() {
        assert_eq!(
            experts_to_keep(&GATE_WEIGHTS, 1.0, 0.0, 2),
            GATE_WEIGHTS.len()
        );
        assert_eq!(
            experts_to_keep(&GATE_WEIGHTS, 7.5, 0.0, 0),
            GATE_WEIGHTS.len()
        );
        assert_eq!(experts_to_keep(&[], 1.0, 0.0, 3), 0);
    }

    #[test]
    fn moe_trim_confident_router_trims() {
        assert_eq!(experts_to_keep(&GATE_WEIGHTS, 1.0, 0.02, 2), 4);
        assert_eq!(experts_to_keep(&GATE_WEIGHTS, 1.0, 0.02, 4), 4);
    }

    #[test]
    fn moe_trim_respects_min_keep() {
        let weights = [0.98, 0.01, 0.005, 0.005];
        assert_eq!(experts_to_keep(&weights, 1.0, 0.5, 2), 2);
        assert_eq!(experts_to_keep(&weights, 1.0, 0.5, 9), weights.len());
    }

    #[test]
    fn moe_trim_sensitive_layer_keeps_more() {
        let loose = experts_to_keep(&GATE_WEIGHTS, 0.1, 0.01, 2);
        let strict = experts_to_keep(&GATE_WEIGHTS, 10.0, 0.01, 2);
        assert_eq!(loose, 3);
        assert_eq!(strict, 6);
        assert!(loose < strict);
    }

    #[test]
    fn moe_trim_renormalize_rescales_kept() {
        let mut weights = GATE_WEIGHTS;
        renormalize(&mut weights, 4);
        let kept_sum: f32 = weights[..4].iter().sum();
        assert!((kept_sum - 1.0).abs() < 1e-6);
        assert_eq!(weights[4], 0.05);
        let mut flat = [0.0, 0.0, 0.0];
        renormalize(&mut flat, 2);
        assert_eq!(flat, [0.0, 0.0, 0.0]);
    }
}
