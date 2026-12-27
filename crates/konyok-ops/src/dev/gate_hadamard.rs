// SPDX-License-Identifier: Apache-2.0

//! Task M4-L07 (H), template T-L: launcher `ops.gate_hadamard` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gate_hadamard_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 2255–2303).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [flags[0], flags[1], rows, n, block, gate[0], gate[1], gate[2]].
//! Bufs: [a, g, signs, out0, out1].
//!

use konyok_kernel::launch::prelude::*;

/// `ops.gate_hadamard`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.gate_hadamard"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let &[has_signs, half, rows, n, block, width, stride, _off] = a else {
            return None;
        };
        if block == 0 || width == 0 {
            return None;
        }
        let (rows, n, block) = (rows as usize, n as usize, block as usize);
        let (width, stride) = (width as usize, stride as usize);
        let (half, has_signs) = (half != 0, has_signs != 0);
        let (gx, gy, gz) = konyok_backend::padded_grid(rows * (n / block));
        let rn4 = (rows * n) as u64 * 4;
        let rn2 = (rows * n) as u64 * 2;
        let gate = (rows * (n / width * stride)) as u64 * 4;
        let signs = if has_signs { (n as u64) * 4 } else { rn4 };
        let out = if half { 4 } else { rn4 };
        let out_h = if half { rn2 } else { 2 };
        Some(vec![Disp {
            name: "gate_hadamard_kernel".into(),
            grid: [gx, gy, gz],
            sizes: vec![
                rn4,
                gate,
                signs,
                rn4,
                out,
                out_h,
                4,
                4,
                4,
                4,
                4,
                4,
                4,
                out,
                out,
                out,
            ],
            info: vec![],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let &[has_signs, half, rows, n, block, width, stride, off] = a else {
            return Err(Error::Internal(format!(
                "ops.gate_hadamard: {} args, expected 8",
                a.len()
            )));
        };
        let [a_t, g_t, signs_t, out0, out1] = bufs else {
            return Err(Error::Internal(format!(
                "ops.gate_hadamard: {} bufs, expected 5",
                bufs.len()
            )));
        };
        crate::cube::gate_hadamard_into(
            [a_t, g_t, signs_t],
            [out0, out1],
            None,
            [rows as usize, n as usize, block as usize],
            [width as usize, stride as usize, off as usize],
            [has_signs != 0, half != 0],
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
