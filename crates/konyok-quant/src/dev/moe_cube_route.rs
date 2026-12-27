// SPDX-License-Identifier: Apache-2.0

//! Task M4-L53 (H), template T-L: launcher `q.moe_cube_route` (konyok-m4 §3.2 / §9).
//!
//! Wraps `route` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2315–2346).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [tokens, e, k, norm, scale].
//! Bufs: [logits, ids, weights].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.moe_cube_route`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_route"
    }
}

impl Launcher for L {
    /// The wrapper's only check (`route`: `k > units` with `units = e.next_power_of_two().clamp(32, 256)`)
    /// and its launch shape: one `moe_route` dispatch, grid `[tokens, 1, 1]`, cube dim `units`,
    /// bindings logits `[tokens, e]` f32 / ids `[tokens, k]` i32 / weights `[tokens, k]` f32.
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [tokens, e, k, _norm, _scale] = a else {
            return None;
        };
        let units = (*e as usize).next_power_of_two().clamp(32, 256);
        (*k as usize <= units).then(|| {
            vec![Disp {
                name: "moe_route".into(),
                grid: [*tokens, 1, 1],
                sizes: vec![
                    4 * u64::from(*tokens) * u64::from(*e),
                    4 * u64::from(*tokens) * u64::from(*k),
                    4 * u64::from(*tokens) * u64::from(*k),
                ],
                info: vec![],
            }]
        })
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [tokens, e, k, norm, scale] = a else {
            return Err(Error::Internal("q.moe_cube_route: expected 5 args".into()));
        };
        let [logits, ids, weights] = bufs else {
            return Err(Error::Internal("q.moe_cube_route: expected 3 bufs".into()));
        };
        crate::cube::moe_cube::route_into(
            logits,
            [ids, weights],
            [*tokens as usize, *e as usize, *k as usize],
            *norm != 0,
            f32::from_bits(*scale),
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
