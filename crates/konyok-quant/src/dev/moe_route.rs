// SPDX-License-Identifier: Apache-2.0

//! Task M4-L39 (H), template T-L: launcher `q.moe_route` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `route_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7a).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: `[logits, ids, weights]`.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::portable_on;
use crate::cube::moe::{MAX_EXPERTS, MAX_USED};

/// `moe::unfused` (`moe.rs` — private there, copied): the `KONYOK_UNFUSED` list holds `part`.
fn unfused(part: &str) -> bool {
    konyok_config::section::<konyok_config::fixed::Fusion>()
        .disable
        .iter()
        .any(|p| p == part)
}

/// `q.moe_route`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_route"
    }
}

impl Launcher for L {
    /// The MSL branch of the wrapper `route` (`4c1df10:q:moe.rs`:238–266; the dispatch itself
    /// moved to [`route_into`](crate::cube::moe::route_into) `:1444–1466`, M4-S7a). Its
    /// applicability checks: a non-empty batch (`tokens`) and routing (`k`), `k` at most
    /// `MAX_USED` and at most `e` distinct experts (`k > MAX_USED.min(e)` refuses), `e` at most
    /// `MAX_EXPERTS`, `KONYOK_UNFUSED` without `moe_route`, and the f32 logits' dtype (not in `a`);
    /// then the launch: one 32-thread `konyok_moe_route` dispatch, grid `[tokens, 1, 1]`, bindings
    /// logits `[tokens, e]` f32, ids `[tokens, k]` i32 and weights `[tokens, k]` f32, the info
    /// words `[e, k, norm_w, scale_bits]`. Off Metal (`msl`) the hand MSL cannot launch, and the
    /// portable kernels take the launch where they run (`KONYOK_MOE_PORTABLE` plus
    /// `moe_cube::runs_on`) — `q.moe_cube_route`'s branch, not this one.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [tokens, e, k, norm_w, scale] = a else {
            return None;
        };
        let (tokens, e, k) = (*tokens as usize, *e as usize, *k as usize);
        if tokens == 0 || k == 0 || k > MAX_USED.min(e) || e > MAX_EXPERTS || unfused("moe_route") {
            return None;
        }
        if !caps.msl || (crate::knobs::moe::get().portable && portable_on(caps)) {
            return None;
        }
        Some(vec![Disp {
            name: "konyok_moe_route".into(),
            grid: [tokens as u32, 1, 1],
            sizes: vec![
                4 * tokens as u64 * e as u64,
                4 * tokens as u64 * k as u64,
                4 * tokens as u64 * k as u64,
            ],
            info: vec![e as u32, k as u32, *norm_w, *scale],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [tokens, e, k, norm_w, scale] = a else {
            return Err(Error::Internal(
                "q.moe_route: a must be [tokens, e, k, norm_w, scale]".into(),
            ));
        };
        let [logits, ids, weights] = bufs else {
            return Err(Error::Internal(
                "q.moe_route: bufs must be [logits, ids, weights]".into(),
            ));
        };
        crate::cube::moe::route_into(
            logits,
            [*tokens as usize, *e as usize, *k as usize],
            *norm_w != 0,
            f32::from_bits(*scale),
            [ids, weights],
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
