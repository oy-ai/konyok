// SPDX-License-Identifier: Apache-2.0

//! Task M4-L69 (H), template T-L: launcher `q.q8f_gemv` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gemv` (`git show 4c1df10:crates/konyok-quant/src/cube/q8f.rs` lines 583–651; `Q8fShape::for_shape`).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S8 (`plain`, `q8f`, `universal`, `kq_gemv_cube`, `kq_cube`, `mmq`, `skinny`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, rb, group, tokens, k].
//! Bufs: [w, xq, xd, xs, out].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use crate::cube::q8f::{Q8fShape, TILE_VALUES};
use konyok_kernel::launch::prelude::*;

/// `q.q8f_gemv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.q8f_gemv"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [rows, rb, group, tokens, k] = <&[u32; 5]>::try_from(a).ok()?;
        if *rows == 0 || *tokens == 0 || *k == 0 || *group == 0 || !caps.plane32() {
            return None;
        }
        if !group.is_multiple_of(32) || !k.is_multiple_of(*group) || !k.is_multiple_of(32) {
            return None;
        }
        let (rows, rb, tokens, k) = (*rows as usize, *rb as usize, *tokens as usize, *k as usize);
        let s = Q8fShape::for_shape(rows, k, tokens);
        let groups = rows.div_ceil(s.rpw);
        let gpc = s.wpc / s.ksplit;
        let cblocks = groups.div_ceil(gpc);
        let cubes = if s.cubes == 0 {
            cblocks
        } else {
            s.cubes.min(cblocks)
        };
        let cubes = u32::try_from(cubes).ok()?;
        let staged =
            s.staged && *group == 128 && k % TILE_VALUES == 0 && rb * TILE_VALUES == 272 * k;
        let x = cubes.clamp(1, 65_535);
        let n_blocks = tokens.checked_mul(k)?.checked_div(32)?;
        Some(vec![Disp {
            name: if staged { "qgemv_q8s" } else { "qgemv_q8f" }.into(),
            grid: [x, cubes.div_ceil(x).max(1), 1],
            sizes: vec![
                u64::try_from(rows.checked_mul(rb)?).ok()?,
                u64::try_from(n_blocks.checked_mul(32)?).ok()?,
                u64::try_from(n_blocks.checked_mul(4)?).ok()?,
                u64::try_from(n_blocks.checked_mul(4)?).ok()?,
                u64::try_from(tokens.checked_mul(rows)?.checked_mul(4)?).ok()?,
            ],
            info: vec![],
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let Ok([rows, rb, group, tokens, k]) = <&[u32; 5]>::try_from(a) else {
            return Err(Error::InvalidInput(format!(
                "q.q8f_gemv: a = [rows, rb, group, tokens, k], got {}",
                a.len()
            )));
        };
        let Ok([w, xq, xd, xs, out]) = <&[CubeTensor; 5]>::try_from(bufs) else {
            return Err(Error::InvalidInput(format!(
                "q.q8f_gemv: bufs = [w, xq, xd, xs, out], got {}",
                bufs.len()
            )));
        };
        crate::cube::q8f::gemv_into(
            [w, xq, xd, xs],
            [out],
            [*rows as usize, *rb as usize],
            *group,
            [*tokens as usize, *k as usize],
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
