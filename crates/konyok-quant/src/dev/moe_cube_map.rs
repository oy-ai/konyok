// SPDX-License-Identifier: Apache-2.0

//! Task M4-L54 (H), template T-L: launcher `q.moe_cube_map` (konyok-m4 §3.2 / §9).
//!
//! Wraps `map` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2347–2372).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [nz, n_expert, k].
//! Bufs: [ids, xrows, inv, tab].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.moe_cube_map`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_map"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [nz, n_expert, _k] = a else { return None };
        let _ = caps;
        Some(vec![Disp {
            name: "moe_map".to_string(),
            grid: [*n_expert, 1, 1],
            sizes: vec![
                u64::from(*nz) * 4,
                u64::from(*nz) * 4,
                u64::from(*nz) * 4,
                u64::from(*n_expert) * 3 * 4,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [nz, n_expert, k] = a else {
            return Err(Error::Internal(
                "q.moe_cube_map: a must be [nz, n_expert, k]".into(),
            ));
        };
        let [ids, xrows, inv, tab] = bufs else {
            return Err(Error::Internal(
                "q.moe_cube_map: bufs must be [ids, xrows, inv, tab]".into(),
            ));
        };
        let _ = cx;
        crate::cube::moe_cube::map_into(
            ids,
            [xrows, inv, tab],
            [*nz as usize, *n_expert as usize, *k as usize],
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
