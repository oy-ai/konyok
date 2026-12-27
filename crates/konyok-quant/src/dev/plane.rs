// SPDX-License-Identifier: Apache-2.0

//! Task M4-L72 (H), template T-L: launcher `q.plane` (konyok-m4 §3.2 / §9).
//!
//! Wraps the plane branch of `launch` (`git show 4c1df10:crates/konyok-quant/src/cube/mod.rs` lines 1729–1909, `qgemv_plane`).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S5 (`konyok-quant/src/cube/mod.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [rows, k, tokens, rb, group, mode].
//! Bufs: [w, x (or xq, xd), out].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures; check the id there before starting).
//!

use crate::cube::kernels::{GEMV_MAX_TOKENS, MODE_F32, MODE_Q8};
use konyok_kernel::launch::prelude::*;

/// Rows (one warp each) per cube of the plane GEMV: `PLANE_ROWS_PER_CUBE` of `cube/mod.rs`
/// (private there); a cube is `32 · RPC` units, `CubeDim::new_2d(32, RPC)`.
const RPC: u32 = 4;

/// `q.plane`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.plane"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let &[rows, k, tokens, rb, _group, mode] = a else {
            return None;
        };
        if tokens > GEMV_MAX_TOKENS as u32 || !seg32(caps) {
            return None;
        }
        if mode != MODE_F32 && mode != MODE_Q8 {
            return None;
        }
        let n = rows.div_ceil(RPC);
        let gx = n.clamp(1, 65_535);
        let gy = n.div_ceil(gx).max(1);
        let blocks = u64::from(tokens) * u64::from(k) / 32;
        let q8 = mode == MODE_Q8;
        Some(vec![Disp {
            name: "qgemv_plane".to_string(),
            grid: [gx, gy, 1],
            sizes: vec![
                u64::from(rows) * u64::from(rb),
                if q8 { blocks * 32 } else { 16 },
                if q8 { blocks * 4 } else { 4 },
                4 * u64::from(tokens) * u64::from(k),
                4 * u64::from(tokens) * u64::from(rows),
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let &[rows, k, tokens, rb, group, mode] = a else {
            return Err(Error::InvalidInput(format!(
                "q.plane: {} args, expected 6",
                a.len()
            )));
        };
        if bufs.len() != 5 {
            return Err(Error::InvalidInput(format!(
                "q.plane: {} bufs, expected 5",
                bufs.len()
            )));
        }
        let _ = cx;
        crate::cube::plane_into(
            [&bufs[0], &bufs[1], &bufs[2], &bufs[3]],
            [&bufs[4]],
            [rows as usize, k as usize, tokens as usize, rb as usize],
            crate::cube::CubeCodec {
                kind: crate::cube::kernels::KIND_AFFINE2,
                group,
                ternary: false,
            },
            mode,
        )
    }
}

/// `seg32` of `cube/mod.rs` over [`DevCaps`]: the plane GEMV runs on 32-lane planes
/// (`plane32`) or, with `KONYOK_QGEMV_SEG32` unset, on Vulkan (`wgpu<spirv>`) planes whose min and
/// max widths are multiples of 32; a cube holds `32 · RPC` units with `RPC` rows.
fn seg32(caps: &DevCaps) -> bool {
    let cube = caps.max_units >= 32 * RPC && caps.max_cube_dim[1] >= RPC;
    let plane32 = caps.plane_ops && caps.plane == [32, 32] && cube;
    if !crate::knobs::gemv::get().seg32 {
        return plane32;
    }
    plane32
        || (caps.runtime == "wgpu<spirv>"
            && caps.plane_ops
            && caps.plane[0] >= 32
            && caps.plane[0].is_multiple_of(32)
            && caps.plane[1].is_multiple_of(32)
            && cube)
}

konyok_core::register!(LaunchRegistry, L);
