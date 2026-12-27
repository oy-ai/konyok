// SPDX-License-Identifier: Apache-2.0

//! Task M4-L03 (H), template T-L: launcher `ops.norm_hadamard` (konyok-m4 §3.2 / §9).
//!
//! Wraps `norm_hadamard_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 2159–2218; helpers `norm_cols_pre`, `norm_steps`, `norm_hadamard_blocks_per_cube`, `transformed_out` 1631–1688).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [flags[0..4], rows, n, block, eps].
//! Bufs: [a, b, w, signs, out0, out1, out2] (the three returned tensors in return order).
//!

use konyok_kernel::launch::prelude::*;

/// `ops.norm_hadamard`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.norm_hadamard"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = caps;
        let Ok([f0, f1, f2, f3, rows, n, block, _eps]) = <[u32; 8]>::try_from(a) else {
            return None;
        };
        let (rows, n, block) = (rows as usize, n as usize, block as usize);
        if rows == 0 || block == 0 || !n.is_multiple_of(block) {
            return None;
        }
        let [has_b, _, half, _] = [f0 != 0, f1 != 0, f2 != 0, f3 != 0];
        let per_row = n / block;
        let bpc = match crate::knobs::kernels::get().norm_had_bpc {
            Some(b) if b >= 1 && per_row.is_multiple_of(b) => b,
            Some(_) => 1,
            None if rows >= 64 => per_row.max(1),
            None => 1,
        };
        let cubes = rows * (per_row / bpc);
        let (gx, gy, gz) = konyok_backend::padded_grid(cubes);
        let rn = rows * n;
        let q8_b = if half { 4 } else { rn * 4 };
        let sizes = vec![
            (rn * 4) as u64,
            (rn * 4) as u64,
            (n * 4) as u64,
            (n * 4) as u64,
            (if has_b { rn } else { 1 } * 4) as u64,
            (rn * 4) as u64,
            (if half { 4 } else { rn * 4 }) as u64,
            (if half { rn * 2 } else { 2 }) as u64,
            q8_b as u64,
            q8_b as u64,
            q8_b as u64,
        ];
        Some(vec![Disp {
            name: "norm_hadamard_kernel".to_string(),
            grid: [gx, gy, gz],
            sizes,
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let Ok([f0, f1, f2, f3, rows, n, block, eps]) = <[u32; 8]>::try_from(a) else {
            return Err(Error::Internal(format!(
                "ops.norm_hadamard: {} args, want 8",
                a.len()
            )));
        };
        if bufs.len() != 7 {
            return Err(Error::Internal(format!(
                "ops.norm_hadamard: {} bufs, want 7",
                bufs.len()
            )));
        }
        let flags = [f0 != 0, f1 != 0, f2 != 0, f3 != 0];
        let ins = [&bufs[0], &bufs[1], &bufs[2], &bufs[3]];
        let outs = [&bufs[4], &bufs[5], &bufs[6]];
        crate::cube::norm_hadamard_into(
            ins,
            outs,
            None,
            [rows as usize, n as usize, block as usize],
            f32::from_bits(eps),
            flags,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
