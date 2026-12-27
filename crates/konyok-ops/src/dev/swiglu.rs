// SPDX-License-Identifier: Apache-2.0

//! Task M4-L04 (H), template T-L: launcher `ops.swiglu` (konyok-m4 §3.2 / §9).
//!
//! Wraps `swiglu_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 1943–1959).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [len (elements of g), n].
//! Bufs: [g, u, out].
//!

use konyok_kernel::launch::prelude::*;

/// `ops.swiglu`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.swiglu"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [len, n] = a else {
            return None;
        };
        let plane = u64::from(caps.plane[1]);
        if plane == 0 {
            return None;
        }
        let units = (*n).max(1) as u64;
        let plane_count = 1_u64 << (units / plane).max(1).ilog2().min(3);
        let planes = (u64::from(caps.max_units) / plane).min(plane_count).max(1);
        let grid = [units.div_ceil(plane * planes) as u32, 1, 1];
        Some(vec![Disp {
            name: "swiglu_kernel".into(),
            grid,
            sizes: vec![4 * u64::from(*len), 4 * u64::from(*len), 4 * u64::from(*n)],
            info: vec![],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [len, n] = a else {
            return Err(Error::Internal("ops.swiglu: args must be [len, n]".into()));
        };
        let [g, u, out] = bufs else {
            return Err(Error::Internal(
                "ops.swiglu: bufs must be [g, u, out]".into(),
            ));
        };
        if g.meta.shape().num_elements() != *len as usize {
            return Err(Error::Internal(format!(
                "ops.swiglu: g has {} elements, a[0] says {len}",
                g.meta.shape().num_elements()
            )));
        }
        crate::cube::swiglu_into([g, u], [out], *n as usize);
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
