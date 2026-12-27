// SPDX-License-Identifier: Apache-2.0

//! Task M4-L12 (H), template T-L: launcher `ops.glu_norm` (konyok-m4 §3.2 / §9).
//!
//! Wraps `glu_norm_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 1913–1942).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, n, eps, flags[0], flags[1]].
//! Bufs: [g, gs, u, us, w, out].
//!

use konyok_kernel::launch::prelude::*;

/// `ops.glu_norm`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.glu_norm"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [rows, n, ..] = a else {
            return None;
        };
        let (rows, n) = (*rows as usize, *n as usize);
        let (x, y, z) = konyok_backend::padded_grid(rows);
        Some(vec![Disp {
            name: "glu_norm_kernel".into(),
            grid: [x, y, z],
            sizes: vec![
                (rows * n) as u64 * 4,
                n as u64 * 4,
                (rows * n) as u64 * 4,
                n as u64 * 4,
                n as u64 * 4,
                (rows * n) as u64 * 4,
            ],
            info: vec![],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [rows, n, eps, has_us, sigmoid] = a else {
            return Err(Error::Internal(format!(
                "ops.glu_norm: a must be [rows, n, eps, flags[0], flags[1]], got {} args",
                a.len()
            )));
        };
        let [g, gs, u, us, w, out] = bufs else {
            return Err(Error::Internal(format!(
                "ops.glu_norm: bufs must be [g, gs, u, us, w, out], got {} bufs",
                bufs.len()
            )));
        };
        crate::cube::glu_norm_into(
            [g, gs, u, us, w],
            [out],
            [*rows as usize, *n as usize],
            f32::from_bits(*eps),
            [*has_us != 0, *sigmoid != 0],
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
