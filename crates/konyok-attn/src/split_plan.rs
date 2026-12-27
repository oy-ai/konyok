// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Key-split planning of the split-K vec flash kernel ([`crate::cube`]).
//!
//! A decode launch walks each query's visible key range in several planes
//! ("split-K flash-decode"). Every rule here has the shape of a [`SplitTarget`]:
//! at most `want` splits and no split shorter than `min_len` keys, so the
//! device kernels (`dev_splits`) recompute the count from the step's key length
//! on every replayed step. [`split_plan`] is the `auto` target: the splits grow
//! with the key length and stop at the planes the device's compute units hold.
//! [`mode`] reads the `KONYOK_FA_SPLITS` knob (`attn.fa.splits`): `legacy` (the
//! default, and the exact preset's rule) keeps the fixed plane target of
//! [`crate::cube`] bit-identically, `auto` takes [`split_plan`], and a count
//! fixes the splits.

/// How a launch picks its key splits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitMode {
    /// [`split_plan`]: the splits scale with the key length and the compute units.
    Auto,
    /// The fixed plane target: `KONYOK_FA_PLANES` planes in flight, no split under
    /// `KONYOK_FA_MINLEN` keys.
    Legacy,
    /// Exactly this many splits, fewer only when there are fewer keys.
    Exact(usize),
}

/// Compute units the `auto` rule assumes where the runtime reports none (wgpu:
/// Metal and Vulkan; the 40 CUs of the Radeon 8060S).
pub const DEFAULT_CUS: usize = 40;

/// Lanes of one plane of the vec kernel (a 32-lane segment on wider planes).
pub const PLANE_LANES: usize = 32;

/// Keys one split of `auto` mode walks at least: the shortest serial key walk of
/// one plane before more splits only add partials to merge.
pub const TARGET_SPLIT_KEYS: usize = 128;

/// Planes of [`PLANE_LANES`] lanes in flight `auto` mode aims at per compute unit.
pub const PLANES_PER_CU: usize = 96;

/// Most splits a launch takes (the device kernels clamp at the same count).
pub const MAX_SPLITS: usize = 256;

/// One launch's split choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitPlan {
    /// Number of key splits per query plane.
    pub splits: usize,
    /// Keys per split: `⌈kv_len / splits⌉`.
    pub split_len: usize,
}

/// A split rule in the form the device kernels evaluate per step:
/// `min(want, ⌈keys / min_len⌉)` splits, clamped to `1..=`[`MAX_SPLITS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitTarget {
    /// Most splits (the partials and the grid hold this many on the device path).
    pub want: usize,
    /// Fewest keys per split.
    pub min_len: usize,
}

impl SplitTarget {
    /// The `auto` target of `heads` base planes on `cus` compute units, planes of
    /// `plane` lanes: the plane budget of the units over the base planes, splits of
    /// at least [`TARGET_SPLIT_KEYS`] keys.
    pub fn auto(heads: usize, cus: usize, plane: usize) -> Self {
        let budget = cus
            .max(1)
            .saturating_mul(PLANES_PER_CU)
            .saturating_mul(PLANE_LANES)
            / plane.max(1);
        Self {
            want: (budget / heads.max(1)).clamp(1, MAX_SPLITS),
            min_len: TARGET_SPLIT_KEYS,
        }
    }

    /// Exactly `count` splits, fewer only when there are fewer keys.
    pub fn exact(count: usize) -> Self {
        Self {
            want: count.clamp(1, MAX_SPLITS),
            min_len: 1,
        }
    }

    /// The splits of `kv_len` keys under this target.
    pub fn plan(&self, kv_len: usize) -> SplitPlan {
        let kv_len = kv_len.max(1);
        let splits = self
            .want
            .min(kv_len.div_ceil(self.min_len.max(1)))
            .clamp(1, MAX_SPLITS);
        SplitPlan {
            splits,
            split_len: kv_len.div_ceil(splits),
        }
    }
}

/// The `auto` split plan: `kv_len` visible keys over `heads` query planes on a
/// device of `cus` compute units, planes of `plane` lanes.
///
/// Splits of at least [`TARGET_SPLIT_KEYS`] keys, at most [`PLANES_PER_CU`]
/// planes of [`PLANE_LANES`] lanes per compute unit over all heads, at most
/// [`MAX_SPLITS`].
pub fn split_plan(kv_len: usize, heads: usize, cus: usize, plane: usize) -> SplitPlan {
    SplitTarget::auto(heads, cus, plane).plan(kv_len)
}

thread_local! {
    static FORCED: std::cell::Cell<Option<SplitMode>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with the split mode forced on this thread (benches, A/B tests).
pub fn with_mode<R>(mode: SplitMode, f: impl FnOnce() -> R) -> R {
    let previous = FORCED.with(|cell| cell.replace(Some(mode)));
    let result = f();
    FORCED.with(|cell| cell.set(previous));
    result
}

/// The split mode: [`with_mode`]'s on this thread, else the `KONYOK_FA_SPLITS`
/// knob of the process (read once).
pub fn mode() -> SplitMode {
    static MODE: std::sync::OnceLock<SplitMode> = std::sync::OnceLock::new();
    FORCED.with(std::cell::Cell::get).unwrap_or_else(|| {
        *MODE.get_or_init(|| parse_mode(crate::knobs::fa::get().splits.as_deref()))
    })
}

/// [`mode`] over a knob text: `auto`, `legacy` or a count of at least one;
/// unset and anything unparsable are `legacy`.
pub fn parse_mode(text: Option<&str>) -> SplitMode {
    match text {
        Some("auto") => SplitMode::Auto,
        Some(value) => match value.parse::<usize>() {
            Ok(count) if count >= 1 => SplitMode::Exact(count),
            _ => SplitMode::Legacy,
        },
        None => SplitMode::Legacy,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_CUS, MAX_SPLITS, PLANE_LANES, SplitMode, SplitTarget, TARGET_SPLIT_KEYS,
        parse_mode, split_plan,
    };

    #[test]
    fn split_plan_scales_with_key_length() {
        let short = split_plan(4096, 32, DEFAULT_CUS, PLANE_LANES);
        let long = split_plan(32_768, 32, DEFAULT_CUS, PLANE_LANES);
        assert_eq!((short.splits, short.split_len), (32, 128));
        assert_eq!((long.splits, long.split_len), (120, 274));
        let mut previous = 0;
        for kv_len in (1..=40_000).step_by(97) {
            let plan = split_plan(kv_len, 32, DEFAULT_CUS, PLANE_LANES);
            assert!(plan.splits >= previous, "kv {kv_len}");
            previous = plan.splits;
        }
    }

    #[test]
    fn split_plan_scales_with_compute_units() {
        let few = split_plan(32_768, 32, 40, PLANE_LANES);
        let many = split_plan(32_768, 32, 80, PLANE_LANES);
        assert!(few.splits < many.splits);
        assert_eq!(many.splits, 240);
    }

    #[test]
    fn split_plan_stays_within_bounds() {
        for kv_len in [1, 15, 16, 127, 128, 129, 1024, 8192, 32_768, 131_072] {
            for heads in [1, 8, 32, 256, 4096, 100_000] {
                for cus in [0, 1, 40, 128] {
                    let plan = split_plan(kv_len, heads, cus, PLANE_LANES);
                    assert!((1..=MAX_SPLITS).contains(&plan.splits));
                    assert!(plan.splits <= kv_len.div_ceil(TARGET_SPLIT_KEYS));
                    assert!(plan.splits * plan.split_len >= kv_len);
                }
            }
        }
    }

    #[test]
    fn split_plan_wide_planes_take_fewer_splits() {
        let narrow = split_plan(32_768, 32, 40, PLANE_LANES);
        let wide = split_plan(32_768, 32, 40, 64);
        assert!(wide.splits <= narrow.splits);
        assert_eq!(wide.splits, 60);
    }

    #[test]
    fn split_plan_few_heads_take_the_most_splits() {
        let plan = split_plan(32_768, 8, 40, PLANE_LANES);
        assert_eq!((plan.splits, plan.split_len), (MAX_SPLITS, 128));
    }

    #[test]
    fn split_plan_exact_count_is_capped_by_the_keys() {
        assert_eq!(SplitTarget::exact(7).plan(1000).splits, 7);
        assert_eq!(SplitTarget::exact(7).plan(3).splits, 3);
        assert_eq!(SplitTarget::exact(1000).plan(100_000).splits, MAX_SPLITS);
    }

    #[test]
    fn split_plan_mode_words() {
        assert_eq!(parse_mode(None), SplitMode::Legacy);
        assert_eq!(parse_mode(Some("auto")), SplitMode::Auto);
        assert_eq!(parse_mode(Some("legacy")), SplitMode::Legacy);
        assert_eq!(parse_mode(Some("7")), SplitMode::Exact(7));
    }

    #[test]
    fn split_plan_mode_garbage_falls_back() {
        assert_eq!(parse_mode(Some("garbage")), SplitMode::Legacy);
        assert_eq!(parse_mode(Some("0")), SplitMode::Legacy);
        assert_eq!(parse_mode(Some("-3")), SplitMode::Legacy);
    }
}
