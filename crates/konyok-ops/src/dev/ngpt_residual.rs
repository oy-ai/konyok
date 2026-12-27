// SPDX-License-Identifier: Apache-2.0

//! Task M4-L11 (H), template T-L: launcher `ops.ngpt_residual` (konyok-m4 §3.2 / §9).
//!
//! Wraps `ngpt_residual_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 1886–1912).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, n, eps, renorm].
//! Bufs: [x, f, alpha, w, out].
//!

use konyok_kernel::launch::prelude::*;

/// `ops.ngpt_residual`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.ngpt_residual"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [rows, n, _, _] = a else { return None };
        let (rows, n) = (*rows as usize, *n as usize);
        let (gx, gy, gz) = konyok_backend::padded_grid(rows);
        let mat = rows as u64 * n as u64 * 4;
        let vec = n as u64 * 4;
        Some(vec![Disp {
            name: "ngpt_residual_kernel".into(),
            grid: [gx, gy, gz],
            sizes: vec![mat, mat, vec, vec, mat, 4, 4, 4, 4],
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let [rows, n, eps, renorm] = a else {
            return Err(Error::InvalidInput(
                "ops.ngpt_residual: a = [rows, n, eps, renorm]".into(),
            ));
        };
        let [x, f, alpha, w, out] = bufs else {
            return Err(Error::InvalidInput(
                "ops.ngpt_residual: bufs = [x, f, alpha, w, out]".into(),
            ));
        };
        crate::cube::ngpt_residual_into(
            [x, f, alpha, w],
            [out],
            [*rows as usize, *n as usize],
            f32::from_bits(*eps),
            *renorm != 0,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
