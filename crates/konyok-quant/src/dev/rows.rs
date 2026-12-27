// SPDX-License-Identifier: Apache-2.0

//! Task M4-L71 (H), template T-L: launcher `q.rows` (konyok-m4 §3.2 / §9).
//!
//! Wraps the `GemvKernel::Rows` branch of `launch` (`git show 4c1df10:crates/konyok-quant/src/cube/mod.rs` lines 1729–1909, `rows_kernel`).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S5 (`konyok-quant/src/cube/mod.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, k, tokens, rb, group, mode].
//! Bufs: [w, x (or xq, xd in Q8 mode), out].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// Warps (row groups) per cube of `kernels::qgemv_rows` on planes (`ROWS_WARPS_PER_CUBE`,
/// `cube/mod.rs` — private there, copied).
const ROWS_WARPS_PER_CUBE: u32 = 4;

/// The grid of the wrapper's `grid` (`cube/mod.rs` — private there, copied): x cubes clamped to
/// 65 535, y the rest, z 1.
fn grid_of(n: u32) -> [u32; 3] {
    let x = n.clamp(1, 65_535);
    [x, n.div_ceil(x).max(1), 1]
}

/// `q.rows`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.rows"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let chunk = a.first_chunk::<6>()?;
        let [rows, k, tokens, rb, _group, mode] = *chunk;
        if mode != crate::cube::kernels::MODE_Q8
            || tokens > crate::cube::kernels::GEMV_MAX_TOKENS as u32
        {
            return None;
        }
        let plane = caps.plane32();
        if !plane && caps.units() != 1 {
            return None;
        }
        let rpw = if tokens <= 2 { 4 } else { 2 };
        let groups = rows.div_ceil(rpw);
        let n = if plane {
            groups.div_ceil(ROWS_WARPS_PER_CUBE)
        } else {
            groups
        };
        let grid = grid_of(n);
        let n_blocks = u64::from(tokens) * u64::from(k) / 32;
        Some(vec![Disp {
            name: "qgemv_rows".to_owned(),
            grid,
            sizes: vec![
                (u64::from(rows) * u64::from(rb)).div_ceil(4) * 4 + 8,
                n_blocks * 32,
                n_blocks * 4,
                n_blocks * 4,
                u64::from(tokens) * u64::from(rows) * 4,
                4,
                4,
                4,
                4,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let Some(chunk) = a.first_chunk::<6>() else {
            return Err(Error::InvalidInput("q.rows: expected 6 args".into()));
        };
        let [rows, k, tokens, rb, group, mode] = *chunk;
        if mode != crate::cube::kernels::MODE_Q8 {
            return Err(Error::Unsupported(
                "q.rows: the rows GEMV reads Q8_1 activations".into(),
            ));
        }
        let Some(chunk) = bufs.first_chunk::<5>() else {
            return Err(Error::InvalidInput("q.rows: expected 5 bufs".into()));
        };
        let [w, xq, xd, xs, out] = chunk;
        crate::cube::rows_into(
            [w, xq, xd, xs],
            [out],
            [rows as usize, k as usize, tokens as usize, rb as usize],
            group,
            0,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
