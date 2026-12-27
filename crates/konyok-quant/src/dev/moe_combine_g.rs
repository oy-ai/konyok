// SPDX-License-Identifier: Apache-2.0

//! Task M4-L46 (H), template T-L: launcher `q.moe_combine_g` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `combine_gathered_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): `[e, t, k, has_shared]` (its scope line), element for element (M4-A rule).
//! Bufs: `[ins.., (shared..), out]`.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::portable_on;

/// `q.moe_combine_g`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_combine_g"
    }
}

impl Launcher for L {
    /// The MSL tail of the wrapper [`combine_gathered`](crate::cube::moe::combine_gathered)
    /// (`4c1df10:q:moe.rs`:1376–1410; the dispatch itself moved to
    /// [`combine_gathered_into`](crate::cube::moe::combine_gathered_into) `:1632–1651`, M4-S7d).
    /// Its applicability checks: the public wrapper's shapes (`z = t·k`, the shared `[t, e]` /
    /// `[t, 1]` — not in `a`) and its portable branch (`moe::portable`); off Metal (`msl`) the
    /// hand MSL cannot launch, and the portable kernels take the launch where they run
    /// (`KONYOK_MOE_PORTABLE` plus `moe_cube::runs_on`). The launch: one 256-thread
    /// `konyok_moe_combine_g` dispatch, grid `[ceil(e / 256), t, 1]`, bindings `yg [z, e]` f32, `inv
    /// [z]` I32, `w [t, k]` f32, the shared `sh [t, e]` / `g [t, 1]` (or `yg` / `w` in their slots
    /// without shared), `out [t, e]` f32, the info words `[e, k, has_shared]`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [e, t, k, has_shared] = a else {
            return None;
        };
        let (e, t, k) = (*e, *t, *k);
        if !caps.msl || (crate::knobs::moe::get().portable && portable_on(caps)) {
            return None;
        }
        let z = u64::from(t) * u64::from(k);
        let (sh, g) = if *has_shared != 0 {
            (u64::from(t) * u64::from(e) * 4, u64::from(t) * 4)
        } else {
            (z * u64::from(e) * 4, z * 4)
        };
        Some(vec![Disp {
            name: "konyok_moe_combine_g".into(),
            grid: [e.div_ceil(256), t, 1],
            sizes: vec![
                z * u64::from(e) * 4,
                z * 4,
                z * 4,
                sh,
                g,
                u64::from(t) * u64::from(e) * 4,
            ],
            info: vec![e, k, *has_shared],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [e, t, k, has_shared] = a else {
            return Err(Error::InvalidInput(format!(
                "q.moe_combine_g: {} args, want 4",
                a.len()
            )));
        };
        let (ins, shared, out) = if *has_shared != 0 {
            let [yg, inv, w, sh, g, out] = bufs else {
                return Err(Error::InvalidInput(format!(
                    "q.moe_combine_g: {} bufs, want 6",
                    bufs.len()
                )));
            };
            ([yg, inv, w], Some([sh, g]), out)
        } else {
            let [yg, inv, w, out] = bufs else {
                return Err(Error::InvalidInput(format!(
                    "q.moe_combine_g: {} bufs, want 4",
                    bufs.len()
                )));
            };
            ([yg, inv, w], None, out)
        };
        crate::cube::moe::combine_gathered_into(
            ins,
            shared,
            [*t as usize, *k as usize, *e as usize],
            out,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
