// SPDX-License-Identifier: Apache-2.0

//! Task M4-L49 (H), template T-L: launcher `q.uni_gemv` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gemv` (`git show 4c1df10:crates/konyok-quant/src/cube/universal.rs` lines 902–954) over `gemv_with` (800–859); shapes via `tune` (`with_shapes`, 889–901).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S8 (`plain`, `q8f`, `universal`, `kq_gemv_cube`, `kq_cube`, `mmq`, `skinny`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, k, tokens, rb, group, then the tuned shape].
//! Bufs: [w, x, out].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::universal::{GemvShape, uni_gemv_into};

/// `q.uni_gemv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.uni_gemv"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if !caps.plane_ops {
            return None;
        }
        let &[rows, k, tokens, rb, _group, units, rpc, depth] = a else {
            return None;
        };
        let rows = usize::try_from(rows).ok()?;
        let k = usize::try_from(k).ok()?;
        let tokens = usize::try_from(tokens).ok()?;
        let rb = usize::try_from(rb).ok()?;
        let shape = GemvShape {
            units: usize::try_from(units).ok()?,
            rpc: usize::try_from(rpc).ok()?,
            depth: usize::try_from(depth).ok()?,
        };
        if !(shape.units.is_power_of_two()
            && (32..=1024).contains(&shape.units)
            && (1..=16).contains(&shape.rpc)
            && (1..=4).contains(&shape.depth)
            && shape.rpc * tokens <= 32)
        {
            return None;
        }
        let n = rows.div_ceil(shape.rpc);
        let x = n.clamp(1, 65_535);
        Some(vec![Disp {
            name: "qgemv_uni".to_string(),
            grid: [x as u32, n.div_ceil(x).max(1) as u32, 1],
            sizes: vec![
                (rows as u64) * (rb as u64),
                (tokens as u64) * (k as u64) * 4,
                (tokens as u64) * (rows as u64) * 4,
                4,
                4,
                4,
                4,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let &[rows, k, tokens, rb, group, units, rpc, depth] = a else {
            return Err(Error::Internal(format!(
                "q.uni_gemv: {} args, want 8",
                a.len()
            )));
        };
        let [w, x, out] = bufs else {
            return Err(Error::Internal(format!(
                "q.uni_gemv: {} bufs, want 3",
                bufs.len()
            )));
        };
        let shape = GemvShape {
            units: units as usize,
            rpc: rpc as usize,
            depth: depth as usize,
        };
        uni_gemv_into(
            [w, x],
            [out],
            [rows as usize, k as usize, tokens as usize, rb as usize],
            group,
            shape,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
