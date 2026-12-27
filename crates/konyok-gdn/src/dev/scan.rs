// SPDX-License-Identifier: Apache-2.0

//! Task M4-L23 (H), template T-L: launcher `gdn.scan` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `imp.rs::scan_into`: one `gdn_step_warp_kernel` launch at a [`WarpTile`] (the default
//! tile is the tiling of the former hand-written Metal scan). `describe` = the plane path's
//! applicability checks and launch shape (grid, the bytes of every binding, the info words on
//! wgpu) over [`DevCaps`] (never `client.properties()`), with no device. `launch` unpacks `a` and
//! `bufs` and calls `scan_into` (nothing is allocated, outputs are the trailing `bufs`, written in
//! place).
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`):
//! `[b, t, hk, hv, d, raw, scale bits, lanes, planes, gates]` (the tile = the `tune` result).
//! Bufs: `[q, k, v, g, beta, dt_bias, a, state, out, new_state]`.
//!

use crate::cube_kernels::{WarpTile, scan_into, step_shape_key, warp_tiles};
use konyok_kernel::launch::prelude::*;

/// `gdn.scan`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "gdn.scan"
    }
}

/// The `[b, t, hk, hv, d]` of `a`, if it has them.
fn dims(a: &[u32]) -> Option<[usize; 5]> {
    a.first_chunk::<5>().map(|x| x.map(|v| v as usize))
}

/// The [`WarpTile`] of a full `a` (its last three args).
fn tile(a: &[u32; 10]) -> WarpTile {
    WarpTile {
        lanes: a[7] as usize,
        planes: a[8] as usize,
        gates: a[9] as usize,
    }
}

impl Launcher for L {
    /// The tile `[lanes, planes, gates]`: the tuner's pick among the [`warp_tiles`] of `d`.
    fn tune(&self, a: &[u32], t: &mut dyn Tuner) -> Result<Vec<u32>> {
        let dims =
            dims(a).ok_or_else(|| Error::InvalidInput(format!("gdn.scan: {a:?} has no d")))?;
        let tiles = warp_tiles(true, 1024, dims[4]);
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        let names: Vec<String> = tiles.iter().map(WarpTile::to_string).collect();
        let w = tiles[t.pick("gdn.scan", &step_shape_key(dims), &names)?];
        Ok([w.lanes, w.planes, w.gates].map(|x| x as u32).to_vec())
    }

    /// The plane path's guard (`warp_rows`: 32-lane planes, 128 units per cube, `d` a multiple of
    /// 32; the tile among this device's [`warp_tiles`]) and `scan_into`'s one launch: grid
    /// `(hv · d / (lanes · planes), b, 1)`, the f32 bindings in launch order, the info words on wgpu.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<konyok_backend::ltrace::Disp>> {
        let a = <&[u32; 10]>::try_from(a).ok()?;
        let dims = dims(a)?;
        let w = tile(a);
        let planes_ok = caps.plane == [32, 32]
            || (crate::knobs::kernels::get().wide && caps.plane[0] >= 32 && caps.plane_ops);
        let fits = dims[1] > 0
            && caps.max_units >= 128
            && a[6] == (1.0f32 / (dims[4] as f32).sqrt()).to_bits()
            && warp_tiles(planes_ok, caps.max_units as usize, dims[4]).contains(&w);
        if !fits {
            return None;
        }
        let cubes = dims[3] * dims[4] / (w.lanes * w.planes);
        Some(vec![super::step_tile::step_dispatch(
            "konyok_gdn::cube_kernels::imp::gdn_step_warp_kernel::GdnStepWarpKernel",
            [cubes as u32, a[0], 1],
            dims,
            a[5],
            caps,
        )])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if self.describe(a, cx.caps).is_none() {
            return Err(Error::Unsupported(format!(
                "gdn.scan: no plane step for args {a:?} on this device"
            )));
        }
        let (Ok(full), Some(dims), Some(ins), Some(outs)) = (
            <&[u32; 10]>::try_from(a),
            dims(a),
            bufs.first_chunk::<8>(),
            bufs.get(8..10),
        ) else {
            return Err(Error::InvalidInput(format!(
                "gdn.scan: expected 10 args and 10 bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        };
        scan_into(
            std::array::from_fn(|i| &ins[i]),
            &ins[7],
            [&outs[0], &outs[1]],
            dims,
            full[5] != 0,
            tile(full),
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
