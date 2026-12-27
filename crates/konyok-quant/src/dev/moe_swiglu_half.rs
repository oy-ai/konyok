// SPDX-License-Identifier: Apache-2.0

//! Task M4-L45 (H), template T-L: launcher `q.moe_swiglu_half` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `swiglu_half_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): `[n]` (its scope line), element for element (M4-A rule).
//! Bufs: `[gate, up, xa]`.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::portable_on;

/// `moe::unfused` (`moe.rs` — private there, copied): the `KONYOK_UNFUSED` list holds `part`.
fn unfused(part: &str) -> bool {
    konyok_config::section::<konyok_config::fixed::Fusion>()
        .disable
        .iter()
        .any(|p| p == part)
}

/// `q.moe_swiglu_half`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_swiglu_half"
    }
}

impl Launcher for L {
    /// The MSL branch of `gemm_id_swiglu_dev` (`4c1df10:q:moe.rs`:1307–1344, kernel source
    /// `:1248–1263`; the dispatch itself moved to
    /// [`swiglu_half_into`](crate::cube::moe::swiglu_half_into) `:1758–1774`, M4-S7g). Its
    /// applicability checks: `KONYOK_UNFUSED` without `moe_gather`, and the hand MSL on a device that
    /// compiles it (the wrapper's `msl_only`); the `mode_for_kq(rows_hint, f)` / `f % 32` checks
    /// of `:1326` are the rule's (the scope line carries only `n`). Off Metal (`msl`) the hand
    /// MSL cannot launch, and the portable kernels take the launch where they run
    /// (`KONYOK_MOE_PORTABLE` plus `moe_cube::runs_on`) — `q.moe_cube_swiglu`'s branch, not this one.
    /// The launch: one 256-thread `konyok_moe_swiglu_half` dispatch, grid `[(n / 4).div_ceil(256),
    /// 1, 1]`, bindings gate and up as `[z, f]` f32 (`4·n` bytes each) and `xa` as half (`2·n`
    /// bytes), the info word `[n]`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [n] = a else {
            return None;
        };
        let n = *n as usize;
        if n == 0 || unfused("moe_gather") {
            return None;
        }
        if !caps.msl || (crate::knobs::moe::get().portable && portable_on(caps)) {
            return None;
        }
        Some(vec![Disp {
            name: "konyok_moe_swiglu_half".into(),
            grid: [(n / 4).div_ceil(256) as u32, 1, 1],
            sizes: vec![4 * n as u64, 4 * n as u64, 2 * n as u64],
            info: vec![n as u32],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [n] = a else {
            return Err(Error::InvalidInput(
                "q.moe_swiglu_half: a must be [n]".into(),
            ));
        };
        let [gate, up, xa] = bufs else {
            return Err(Error::InvalidInput(
                "q.moe_swiglu_half: bufs must be [gate, up, xa]".into(),
            ));
        };
        crate::cube::moe::swiglu_half_into([gate, up], *n as usize, &xa.handle)
    }
}

konyok_core::register!(LaunchRegistry, L);
