// SPDX-License-Identifier: Apache-2.0

//! Task M4-L78 (H), template T-L: launcher `gdn.step_tile` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gdn_step_tile_kernel` and `step_tile` (on an earlier branch only: `crates/konyok-gdn/src/cube_kernels/imp.rs`, symbol search; not at 4c1df10).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S4 (`konyok-gdn/src/cube_kernels/imp.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [b, t, heads_k, heads_v, d_k, raw].
//! Bufs: [q, k, v, g, beta, dt_bias, a, state, out, state_out].
//! Expected on CUDA (instantiated from M4-J0's cuda:0 fixtures).
//!

use konyok_kernel::launch::prelude::*;

/// `gdn.step_tile`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "gdn.step_tile"
    }
}

/// The `KONYOK_GDN_TILE` config of `step_tile`: `(planes per cube, rows per plane, tokens per tile)`,
/// or `None` (`0` / `off`). The site keeps its parser: a value that is not three positive ints
/// with at most 1024 units per cube falls back to `(4, 8, 16)`.
fn tile_config() -> Option<(usize, usize, usize)> {
    match crate::knobs::kernels::get().tile.as_deref().map(str::trim) {
        Some("0" | "off") => None,
        Some(v) => {
            let n: Vec<usize> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
            match n[..] {
                [w, r, tl] if w >= 1 && r >= 1 && tl >= 1 && 32 * w <= 1024 => Some((w, r, tl)),
                _ => Some((4, 8, 16)),
            }
        }
        None => Some((4, 8, 16)),
    }
}

/// The info words of one `#[cube]` launch as the wgpu tap records them (`ltrace::wgpu_dispatch`:
/// the `u64` words of `resources.info.data`, each saturated to `u32::MAX`; the layout of
/// `short_conv.rs`'s `cube_info`, cubecl-core 0.11, 32-bit addressing): `u32` values packed two
/// per word, each section padded to a whole word, in this order: the tensors' `TensorMeta { len,
/// rank }`, then the kernel's scalars grouped by type (`f32` before `u32`, as the
/// Linux x86_64 + Vulkan (AMD) fixtures record `gdn_step_tile_kernel`: its scale is
/// word 20 / 2 = 10), then every buffer's length,
/// every tensor's shape offset and stride offset, then all shapes and all strides (contiguous).
fn info_words(tensors: &[&[u64]], f32s: &[u64], u32s: &[u64]) -> Vec<u32> {
    fn words(vals: &[u64], out: &mut Vec<u32>) {
        for pair in vals.chunks(2) {
            let w = pair[0] | (pair.get(1).copied().unwrap_or(0) << 32);
            out.push(u32::try_from(w).unwrap_or(u32::MAX));
        }
    }
    let numel = |s: &[u64]| s.iter().product::<u64>();
    let meta: Vec<u64> = tensors
        .iter()
        .flat_map(|s| [numel(s), s.len() as u64])
        .collect();
    let mut stat: Vec<u64> = tensors.iter().map(|s| numel(s)).collect();
    let mut offs = Vec::new();
    let mut off = 0_u64;
    for s in tensors {
        offs.push(off);
        off += s.len() as u64;
    }
    stat.extend(offs.iter().copied());
    stat.extend(offs.iter().map(|o| off + o));
    let mut dynm: Vec<u64> = tensors.iter().flat_map(|s| s.iter().copied()).collect();
    for s in tensors {
        let mut st = vec![1_u64; s.len()];
        for i in (0..s.len().saturating_sub(1)).rev() {
            st[i] = st[i + 1] * s[i + 1];
        }
        dynm.extend(st);
    }
    let mut out = Vec::new();
    for sec in [&meta[..], f32s, u32s, &stat[..], &dynm[..]] {
        words(sec, &mut out);
    }
    out
}

/// One dispatch of a GDN step kernel (`gdn_step_tile_kernel`, `gdn_step_warp_kernel`: the same
/// bindings and scalars) named `name` on `grid` for `[b, t, hk, hv, d]`: the ten f32 bindings `[q,
/// k [b, t, hk, d], v [b, t, hv, d], g, beta [b, t, hv], dt_bias, a [hv], state [b, hv, d, d], out
/// [b, t, hv, d], state_out [b, hv, d, d]]` and, on wgpu, the info words (scale; `t, hk, hv, raw`).
pub(super) fn step_dispatch(
    name: &str,
    grid: [u32; 3],
    dims: [usize; 5],
    raw: u32,
    caps: &DevCaps,
) -> Disp {
    let [b, t, key_heads, value_heads, d] = dims.map(|x| x as u64);
    let shapes: [&[u64]; 10] = [
        &[b, t, key_heads, d],
        &[b, t, key_heads, d],
        &[b, t, value_heads, d],
        &[b, t, value_heads],
        &[b, t, value_heads],
        &[value_heads],
        &[value_heads],
        &[b, value_heads, d, d],
        &[b, t, value_heads, d],
        &[b, value_heads, d, d],
    ];
    let info = if caps.runtime.starts_with("wgpu") {
        let scale = (1.0f32 / (d as f32).sqrt()).to_bits();
        info_words(
            &shapes,
            &[u64::from(scale)],
            &[t, key_heads, value_heads, u64::from(raw)],
        )
    } else {
        Vec::new()
    };
    Disp {
        name: name.to_string(),
        grid,
        sizes: shapes
            .iter()
            .map(|s| s.iter().product::<u64>() * 4)
            .collect(),
        info,
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [b, t, hk, hv, d, raw] = <[u32; 6]>::try_from(a).ok()?;
        let (b, t, hk, hv, d) = (b as usize, t as usize, hk as usize, hv as usize, d as usize);
        let (warps, rpw, tile) = tile_config()?;
        let planes32 = caps.plane == [32, 32]
            || (crate::knobs::kernels::get().wide && caps.plane[0] >= 32 && caps.plane_ops);
        let rows_ok = planes32 && caps.max_units >= 128 && d % 32 == 0 && d % 4 == 0;
        if !rows_ok || t <= 1 {
            return None;
        }
        let fits = d % (warps * rpw) == 0
            && (tile * d) % (32 * warps) == 0
            && tile <= 32 * warps
            && caps.max_units as usize >= 32 * warps
            && (2 * tile * d + tile * warps * rpw + 2 * tile) * 4 <= 48 * 1024;
        if !fits {
            return None;
        }
        let cubes = hv * (d / (warps * rpw));
        Some(vec![step_dispatch(
            "konyok_gdn::cube_kernels::imp::gdn_step_tile_kernel::GdnStepTileKernel",
            [cubes as u32, b as u32, 1],
            [b, t, hk, hv, d],
            raw,
            caps,
        )])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        if a.len() != 6 || bufs.len() != 10 {
            return Err(Error::InvalidInput(format!(
                "gdn.step_tile: expected 6 args and 10 bufs, got {} and {}",
                a.len(),
                bufs.len()
            )));
        }
        if self.describe(a, cx.caps).is_none() {
            return Err(Error::Unsupported(
                "gdn.step_tile: the caps refuse this launch".into(),
            ));
        }
        let [b, t, hk, hv, d, raw] = <[u32; 6]>::try_from(a).map_err(|_| {
            Error::InvalidInput("gdn.step_tile: args are not [b, t, hk, hv, d, raw]".into())
        })?;
        Err(Error::Unsupported(format!(
            "gdn.step_tile: step_tile_into (the M4-S4 split, konyok-gdn/src/cube_kernels/imp.rs) is \
             not re-exported in this base: would launch the tile kernel for {b}×{t} tokens, \
             {hk} k-heads / {hv} value heads of {d}, raw = {raw}"
        )))
    }
}

konyok_core::register!(LaunchRegistry, L);
