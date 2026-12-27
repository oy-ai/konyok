// SPDX-License-Identifier: Apache-2.0

//! Task M4-L02 (H), template T-L: launcher `ops.hadamard` (konyok-m4 §3.2 / §9).
//!
//! Wraps `hadamard_fused` (`git show 4c1df10:crates/konyok-ops/src/cube.rs` lines 2029–2064).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S1 (`konyok-ops/src/cube.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [has_signs, rows, n, block, perm[0], perm[1], perm[2], inverse].
//! Bufs: [x, signs, out].
//!

use konyok_kernel::launch::prelude::*;

/// `ops.hadamard`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.hadamard"
    }
}

/// Unpacks `a` = `[has_signs, rows, n, block, perm[0], perm[1], perm[2], inverse]` and applies the
/// wrapper's checks: `block` a power of two dividing `n`, at most 8192 (the cube's shared memory
/// holds one block; above that the caller runs burn's dense path, so the kernel does not run), and
/// the grouped permutation `[hd, nk, rep]` covering `n` when `rep > 1`. Returns the flags
/// `[has_signs, inverse]`, the shape `[rows, n, block]` and `perm`; `None` where the kernel does
/// not run such a launch.
fn unpack(a: &[u32]) -> Option<([bool; 2], [usize; 3], [usize; 3])> {
    let &[has_signs, rows, n, block, p0, p1, p2, inverse] = a else {
        return None;
    };
    let shape = [rows as usize, n as usize, block as usize];
    let [_, n, block] = shape;
    if block == 0 || !block.is_power_of_two() || n == 0 || !n.is_multiple_of(block) {
        return None;
    }
    if block > 8192 {
        return None;
    }
    let perm = [p0 as usize, p1 as usize, p2 as usize];
    let [hd, nk, rep] = perm;
    if rep > 1 && hd.checked_mul(nk).and_then(|v| v.checked_mul(rep)) != Some(n) {
        return None;
    }
    Some(([has_signs != 0, inverse != 0], shape, perm))
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let ([_, _], [rows, n, block], _) = unpack(a)?;
        let threads = (block / 2).clamp(1, 256) as u32;
        if threads > caps.max_units || threads > caps.max_cube_dim[0] {
            return None;
        }
        let (gx, gy, gz) = konyok_backend::padded_grid(rows * (n / block));
        Some(vec![Disp {
            name: "hadamard_kernel".into(),
            grid: [gx, gy, gz],
            sizes: vec![(rows * n * 4) as u64, (n * 4) as u64, (rows * n * 4) as u64],
            info: vec![],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let Some((flags, shape, perm)) = unpack(a) else {
            return Err(Error::InvalidInput(format!(
                "ops.hadamard: args {a:?} do not describe a launch"
            )));
        };
        let [x, signs, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "ops.hadamard: {} bufs, want [x, signs, out]",
                bufs.len()
            )));
        };
        crate::cube::hadamard_into([x, signs], [out], shape, perm, flags);
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
