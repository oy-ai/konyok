// SPDX-License-Identifier: Apache-2.0

//! Expert promotion policy: decayed per-expert use counts and the swap decisions they imply.
//! [`Hotness`] observes which experts a step routes and decays its counts every step; [`promotions`]
//! turns a set of misses and the current resident set into the swaps the bank should perform.

use std::path::Path;

use konyok_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// The on-disk format version of a saved [`Hotness`] profile.
const PROFILE_VERSION: u32 = 1;

/// Tuning knobs of the promotion policy.
#[derive(Debug, Clone)]
pub struct PromotePolicy {
    /// Multiplicative decay applied to every count by [`Hotness::step`].
    pub decay: f32,
    /// A miss must beat its victim's count by this factor to be promoted.
    pub ratio: f32,
    /// Maximum promotions per layer in one call to [`promotions`].
    pub per_layer: usize,
    /// Maximum promotions across all layers in one call to [`promotions`].
    pub budget: usize,
}

impl Default for PromotePolicy {
    fn default() -> Self {
        Self {
            decay: 0.999,
            ratio: 1.5,
            per_layer: 1,
            budget: 6,
        }
    }
}

/// Decayed use counts per (layer, expert).
///
/// ```
/// use konyok_cache::experts::promote::Hotness;
/// let mut hotness = Hotness::new(1, 8, 0.999);
/// hotness.observe(0, &[3, 5]);
/// hotness.observe(0, &[5]);
/// hotness.step();
/// assert_eq!(hotness.ranked(0), vec![5, 3, 0, 1, 2, 4, 6, 7]);
/// ```
#[derive(Debug, Clone)]
pub struct Hotness {
    decay: f32,
    counts: Vec<Vec<f32>>,
}

impl Hotness {
    /// Creates a profile with `layers` rows of `experts` columns, all counts zero.
    pub fn new(layers: usize, experts: usize, decay: f32) -> Self {
        Self {
            decay,
            counts: vec![vec![0.0; experts]; layers],
        }
    }

    /// Adds 1.0 to the count of every expert in `ids`; out-of-range layers and experts are
    /// ignored.
    pub fn observe(&mut self, layer: usize, ids: &[u32]) {
        if let Some(row) = self.counts.get_mut(layer) {
            for &expert in ids {
                if let Some(count) = row.get_mut(expert as usize) {
                    *count += 1.0;
                }
            }
        }
    }

    /// Multiplies every count by [`PromotePolicy::decay`]; call once per decode step.
    pub fn step(&mut self) {
        for row in &mut self.counts {
            for count in row {
                *count *= self.decay;
            }
        }
    }

    /// The decayed count of one expert; zero for an out-of-range layer or expert.
    pub fn count(&self, layer: usize, expert: u32) -> f32 {
        self.counts
            .get(layer)
            .and_then(|row| row.get(expert as usize))
            .copied()
            .unwrap_or(0.0)
    }

    /// The experts of one layer, hottest first; ties break by expert id ascending, so the order
    /// is deterministic. An out-of-range layer yields an empty list.
    pub fn ranked(&self, layer: usize) -> Vec<u32> {
        let Some(row) = self.counts.get(layer) else {
            return Vec::new();
        };
        let mut order: Vec<u32> = (0..row.len() as u32).collect();
        order.sort_by(|first, second| {
            row[*second as usize]
                .total_cmp(&row[*first as usize])
                .then(first.cmp(second))
        });
        order
    }

    /// Writes the profile as versioned JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the file cannot be written and a format error when the profile
    /// cannot be serialised.
    pub fn save(&self, path: &Path) -> Result<()> {
        let profile = HotnessFile {
            version: PROFILE_VERSION,
            layers: self.counts.len(),
            experts: self.counts.first().map_or(0, |row| row.len()),
            counts: self.counts.clone(),
        };
        let writer = std::fs::File::create(path)
            .map_err(|err| Error::io(path.display().to_string(), err))?;
        serde_json::to_writer(&writer, &profile).map_err(|err| Error::Format(err.to_string()))?;
        Ok(())
    }

    /// Reads a profile from `path` into this one. Returns `false`, leaving the counts untouched,
    /// when the version or the layer/expert shape differs; a missing or unreadable file is an
    /// error.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the file cannot be read and a format error when the contents are
    /// not a valid profile.
    pub fn load(&mut self, path: &Path) -> Result<bool> {
        let reader =
            std::fs::File::open(path).map_err(|err| Error::io(path.display().to_string(), err))?;
        let profile: HotnessFile =
            serde_json::from_reader(reader).map_err(|err| Error::Format(err.to_string()))?;
        if profile.version != PROFILE_VERSION || profile.layers != self.counts.len() {
            return Ok(false);
        }
        if let Some(first) = self.counts.first() {
            let experts = first.len();
            if profile.counts.iter().any(|row| row.len() != experts) {
                return Ok(false);
            }
        }
        self.counts = profile.counts;
        Ok(true)
    }
}

/// The serialisable form of a [`Hotness`] profile.
#[derive(Serialize, Deserialize)]
struct HotnessFile {
    version: u32,
    layers: usize,
    experts: usize,
    counts: Vec<Vec<f32>>,
}

/// The swaps one decode step should perform: for each miss, hottest first, the least-hot resident
/// of the same layer that was not routed this step becomes the victim, and the miss is promoted
/// when its count beats the victim's count times [`PromotePolicy::ratio`]. A victim is used at
/// most once, a layer yields at most [`PromotePolicy::per_layer`] promotions and the whole call
/// at most [`PromotePolicy::budget`] of them. Residents already routed this step are never
/// evicted. Prefill steps call nothing: they have no swap to make.
///
/// ```
/// use konyok_cache::experts::promote::{promotions, Hotness, PromotePolicy};
/// let mut hotness = Hotness::new(1, 8, PromotePolicy::default().decay);
/// hotness.observe(0, &[7, 7, 2]);
/// let resident = |_: usize| vec![(1, true), (2, false)];
/// let swaps = promotions(&hotness, &[(0, 7)], &resident, &PromotePolicy::default());
/// assert_eq!(swaps, vec![(0, 7, 2)]);
/// ```
pub fn promotions(
    hotness: &Hotness,
    missed: &[(usize, u32)],
    resident: &dyn Fn(usize) -> Vec<(u32, bool)>,
    policy: &PromotePolicy,
) -> Vec<(usize, u32, u32)> {
    let mut swaps = Vec::new();
    let mut per_layer = vec![0usize; hotness.counts.len()];
    let mut used_victims: Vec<(usize, u32)> = Vec::new();
    let mut ordered = missed.to_vec();
    ordered.sort_by(|first, second| {
        hotness
            .count(second.0, second.1)
            .total_cmp(&hotness.count(first.0, first.1))
            .then(first.0.cmp(&second.0))
            .then(first.1.cmp(&second.1))
    });
    for &(layer, expert) in &ordered {
        if swaps.len() >= policy.budget {
            break;
        }
        if per_layer.get(layer).copied().unwrap_or(0) >= policy.per_layer {
            continue;
        }
        let victim = resident(layer)
            .into_iter()
            .filter(|&(candidate, routed)| {
                !routed && candidate != expert && !used_victims.contains(&(layer, candidate))
            })
            .min_by(|first, second| {
                hotness
                    .count(layer, first.0)
                    .total_cmp(&hotness.count(layer, second.0))
                    .then(first.0.cmp(&second.0))
            });
        let Some((victim_expert, _)) = victim else {
            continue;
        };
        if hotness.count(layer, expert) > policy.ratio * hotness.count(layer, victim_expert) {
            swaps.push((layer, expert, victim_expert));
            used_victims.push((layer, victim_expert));
            if let Some(slot) = per_layer.get_mut(layer) {
                *slot += 1;
            }
        }
    }
    swaps
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("promote_{tag}_{}.json", std::process::id()))
    }

    #[test]
    fn expert_promote_never_evicts_routed() {
        let mut hotness = Hotness::new(1, 8, 0.999);
        hotness.observe(0, &[1, 1, 1]);
        hotness.observe(0, &[2]);
        hotness.observe(0, &[7, 7, 7, 7, 7]);
        let resident = |_: usize| vec![(1, true), (2, false)];
        let swaps = promotions(&hotness, &[(0, 7)], &resident, &PromotePolicy::default());
        assert_eq!(swaps, vec![(0, 7, 2)]);
    }

    #[test]
    fn expert_promote_beats_ratio() {
        let policy = PromotePolicy::default();
        let mut hotness = Hotness::new(1, 8, policy.decay);
        hotness.observe(0, &[2, 2]);
        hotness.observe(0, &[7, 7, 7]);
        let resident = |_: usize| vec![(2, false)];
        let misses = vec![(0, 7u32)];
        assert!(promotions(&hotness, &misses, &resident, &policy).is_empty());
        hotness.observe(0, &[7]);
        assert_eq!(
            promotions(&hotness, &misses, &resident, &policy),
            vec![(0, 7, 2)]
        );
    }

    #[test]
    fn expert_promote_budget_caps() {
        let policy = PromotePolicy {
            budget: 2,
            per_layer: 2,
            ..PromotePolicy::default()
        };
        let mut hotness = Hotness::new(3, 8, policy.decay);
        for layer in 0..3 {
            hotness.observe(layer, &[4, 4, 4]);
            hotness.observe(layer, &[5]);
        }
        let resident = |_: usize| vec![(5, false)];
        let missed = vec![(0, 4u32), (1, 4), (2, 4)];
        assert_eq!(
            promotions(&hotness, &missed, &resident, &policy).len(),
            policy.budget
        );
        let mut hotness = Hotness::new(1, 8, policy.decay);
        hotness.observe(0, &[4, 4, 4]);
        hotness.observe(0, &[5]);
        hotness.observe(0, &[6, 6, 6]);
        let missed = vec![(0, 4u32), (0, 6)];
        let tight = PromotePolicy {
            per_layer: 1,
            ..PromotePolicy::default()
        };
        assert_eq!(
            promotions(&hotness, &missed, &resident, &tight).len(),
            tight.per_layer
        );
    }

    #[test]
    fn expert_promote_decay() {
        let mut hotness = Hotness::new(1, 8, 0.5);
        hotness.observe(0, &[3]);
        assert_eq!(hotness.count(0, 3), 1.0);
        hotness.step();
        assert!((hotness.count(0, 3) - 0.5).abs() < 1e-6);
        hotness.step();
        assert!((hotness.count(0, 3) - 0.25).abs() < 1e-6);
        let mut hotness = Hotness::new(1, 8, 0.5);
        for _ in 0..10 {
            hotness.observe(0, &[3]);
        }
        for _ in 0..3 {
            hotness.step();
        }
        hotness.observe(0, &[5, 5, 5]);
        for _ in 0..3 {
            hotness.step();
        }
        assert_eq!(hotness.ranked(0), vec![5, 3, 0, 1, 2, 4, 6, 7]);
        let policy = PromotePolicy::default();
        let resident = |_: usize| vec![(3, false)];
        assert_eq!(
            promotions(&hotness, &[(0, 5)], &resident, &policy),
            vec![(0, 5, 3)]
        );
    }

    #[test]
    fn expert_promote_profile_round_trip() {
        let path = profile_path("round_trip");
        let mut hotness = Hotness::new(2, 4, 0.999);
        hotness.observe(0, &[1, 3]);
        hotness.observe(1, &[0]);
        hotness.step();
        hotness.save(&path).expect("save profile");
        let mut restored = Hotness::new(2, 4, 0.5);
        assert!(restored.load(&path).expect("load profile"));
        for layer in 0..2 {
            for expert in 0..4u32 {
                let difference = restored.count(layer, expert) - hotness.count(layer, expert);
                assert!(difference.abs() < 1e-6);
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn expert_promote_profile_shape_mismatch_ignored() {
        let path = profile_path("shape");
        let mut saved = Hotness::new(2, 4, 0.999);
        saved.observe(0, &[1, 2]);
        saved.save(&path).expect("save profile");
        let mut smaller = Hotness::new(1, 4, 0.999);
        smaller.observe(0, &[3]);
        assert!(!smaller.load(&path).expect("load profile"));
        assert_eq!(smaller.count(0, 3), 1.0);
        let mut narrower = Hotness::new(2, 2, 0.999);
        assert!(!narrower.load(&path).expect("load profile"));
        let wrong_version =
            std::env::temp_dir().join(format!("promote_version_{}.json", std::process::id()));
        std::fs::write(
            &wrong_version,
            r#"{"version":99,"layers":2,"experts":4,"counts":[[0,0,0,0],[0,0,0,0]]}"#,
        )
        .expect("write profile");
        let mut current = Hotness::new(2, 4, 0.999);
        assert!(!current.load(&wrong_version).expect("load profile"));
        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&wrong_version).ok();
    }
}
