// SPDX-License-Identifier: Apache-2.0

//! Layer schedules: which layer runs next. The static stack is the `sequential` schedule; research
//! schedules (X112) loop ranges of layers, rewire them out of order, or route per step from the
//! hidden state, all without touching model code.
//!
//! Contract for model plugins: the forward loop is
//! ```text
//! let mut run = ctx.schedule.start(n_layers)?;
//! while let Some(step) = run.next(&hidden)? { hidden = layer[step.layer].forward(hidden, cache.slot(step.cache_slot)) }
//! ```
//! and the cache layout is `schedule.slot_layers(n_layers)` virtual layers (one per visit that needs
//! its own KV/state; `slot_layers[s]` = the physical layer of slot `s`).

use burn::tensor::{Bool, Tensor};
use konyok_core::{Error, Plugin, Result, declare_registry, register};

/// One scheduled step.
#[derive(Debug, Clone)]
pub struct Step {
    /// Physical layer to run.
    pub layer: usize,
    /// Virtual cache slot for this visit (== `layer` for the sequential schedule).
    pub cache_slot: usize,
    /// Per-token routing (MoR-style skip / run / repeat): `Some(mask)` = only tokens with `true`
    /// run this layer, the others pass their hidden state through unchanged. `None` = all tokens.
    /// Layers with sequence mixing (attention, GDN) still see every token's K/V / state update
    /// rules as the schedule documents; see ARCHITECTURE.md §7.
    pub active: Option<Tensor<1, Bool>>,
}

/// A running schedule (one per forward).
pub trait ScheduleRun: Send {
    /// Next step given the current hidden state `[tokens, d_model]`, or `None` when done.
    fn next(&mut self, hidden: &Tensor<2>) -> Result<Option<Step>>;

    /// Whether [`ScheduleRun::next`] looks at `hidden`. When it does not, a model may pass any
    /// `[tokens, d_model]` tensor and keep the hidden state unmaterialised between layers (e.g. a
    /// residual add fused into the next layer's norm). Default: it does.
    fn reads_hidden(&self) -> bool {
        true
    }
}

/// A schedule plugin.
pub trait LayerSchedule: Plugin {
    /// The physical layer of each virtual cache slot for a model with `n_layers` layers. A looped
    /// schedule returns one slot per visit that keeps its own state (`[0, 1, 2, 1, 2, 3]` for a
    /// band 1..=2 looped twice); sharing a slot between visits is the schedule's explicit choice.
    fn slot_layers(&self, n_layers: usize) -> Vec<usize>;

    /// Number of virtual cache slots.
    fn cache_slots(&self, n_layers: usize) -> usize {
        self.slot_layers(n_layers).len()
    }

    fn start(&self, n_layers: usize) -> Result<Box<dyn ScheduleRun>>;
}

declare_registry!(
    /// Every compiled-in layer schedule.
    pub ScheduleRegistry => dyn LayerSchedule
);

/// Validate one step against the schedule's slot map and the batch's token count (models call this
/// for every step before touching the cache): the slot exists, belongs to `step.layer`, and the
/// per-token mask, if any, has one entry per token.
pub fn check_step(step: &Step, slot_layers: &[usize], tokens: usize) -> Result<()> {
    match slot_layers.get(step.cache_slot) {
        None => Err(Error::Internal(format!(
            "schedule step uses cache slot {} of {}",
            step.cache_slot,
            slot_layers.len()
        ))),
        Some(&l) if l != step.layer => Err(Error::Internal(format!(
            "schedule step runs layer {} in slot {} which belongs to layer {l}",
            step.layer, step.cache_slot
        ))),
        Some(_) => match &step.active {
            Some(m) if m.dims() != [tokens] => Err(Error::Internal(format!(
                "schedule mask {:?} for {tokens} tokens",
                m.dims()
            ))),
            _ => Ok(()),
        },
    }
}

/// The default static stack 0..n.
#[derive(Debug)]
pub struct Sequential;

struct SequentialRun {
    next: usize,
    n: usize,
}

impl ScheduleRun for SequentialRun {
    fn next(&mut self, _hidden: &Tensor<2>) -> Result<Option<Step>> {
        if self.next >= self.n {
            return Ok(None);
        }
        let s = Step {
            layer: self.next,
            cache_slot: self.next,
            active: None,
        };
        self.next += 1;
        Ok(Some(s))
    }

    fn reads_hidden(&self) -> bool {
        false
    }
}

impl Plugin for Sequential {
    fn id(&self) -> &'static str {
        "sequential"
    }
    fn description(&self) -> &'static str {
        "every layer once, in order"
    }
}

impl LayerSchedule for Sequential {
    fn slot_layers(&self, n_layers: usize) -> Vec<usize> {
        (0..n_layers).collect()
    }

    fn start(&self, n_layers: usize) -> Result<Box<dyn ScheduleRun>> {
        if n_layers == 0 {
            return Err(Error::InvalidInput("schedule over 0 layers".into()));
        }
        Ok(Box::new(SequentialRun {
            next: 0,
            n: n_layers,
        }))
    }
}

register!(ScheduleRegistry, Sequential);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn sequential_visits_every_layer_once() {
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let h = Tensor::<2>::from_data(TensorData::new(vec![0.0f32; 2], [1, 2]), &dev);
        let s = ScheduleRegistry::require("sequential").unwrap();
        let mut run = s.start(3).unwrap();
        let mut seen = vec![];
        while let Some(step) = run.next(&h).unwrap() {
            seen.push(step.layer);
        }
        assert_eq!(seen, vec![0, 1, 2]);
        assert_eq!(s.cache_slots(3), 3);
        assert!(s.start(0).is_err());
    }

    #[test]
    fn check_step_rejects_foreign_slots() {
        let step = |layer, cache_slot| Step {
            layer,
            cache_slot,
            active: None,
        };
        let map = [0, 1, 2, 1];
        assert!(check_step(&step(1, 3), &map, 4).is_ok());
        assert!(check_step(&step(2, 3), &map, 4).is_err());
        assert!(check_step(&step(0, 4), &map, 4).is_err());
        let dev = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let mask = Tensor::<1, Bool>::from_data(TensorData::new(vec![true, false], [2]), &dev);
        let masked = Step {
            layer: 0,
            cache_slot: 0,
            active: Some(mask),
        };
        assert!(check_step(&masked, &map, 2).is_ok());
        assert!(check_step(&masked, &map, 3).is_err());
    }
}
