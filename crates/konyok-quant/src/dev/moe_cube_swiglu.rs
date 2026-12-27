// SPDX-License-Identifier: Apache-2.0

//! Task M4-L55 (H), template T-L: launcher `q.moe_cube_swiglu` (konyok-m4 §3.2 / §9).
//!
//! Wraps `swiglu` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs` lines 2373–2393).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S7 (`moe.rs`, `moe_cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [z, f].
//! Bufs: [g, u, out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `q.moe_cube_swiglu`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_cube_swiglu"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [z, f] = <&[u32; 2]>::try_from(a).ok()?;
        let n = u64::from(*z) * u64::from(*f);
        if n > u64::from(u32::MAX) {
            return None;
        }
        let m = n.div_ceil(256) as u32;
        let x = m.clamp(1, 65_535);
        let y = m.div_ceil(x).max(1);
        let _ = caps;
        Some(vec![Disp {
            name: "moe_swiglu".into(),
            grid: [x, y, 1],
            sizes: vec![4 * n; 3],
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let [z, f] = <&[u32; 2]>::try_from(a)
            .map_err(|_| Error::InvalidInput("q.moe_cube_swiglu: a must be [z, f]".into()))?;
        let [g, u, out] = <&[CubeTensor; 3]>::try_from(bufs).map_err(|_| {
            Error::InvalidInput("q.moe_cube_swiglu: bufs must be [g, u, out]".into())
        })?;
        crate::cube::moe_cube::swiglu_into([g, u], out, [*z as usize, *f as usize])
    }
}

konyok_core::register!(LaunchRegistry, L);
