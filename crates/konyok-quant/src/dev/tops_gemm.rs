// SPDX-License-Identifier: Apache-2.0

//! Task M4-L31 (H), template T-L: launcher `q.tops_gemm` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `tops_gemm_into` (`crates/konyok-quant/src/cube/tensor_ops.rs`, M4-S6f; 1–3 weights of one input).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: `[xa, inv, w0.., out0..]` as the `_into` takes them (weights, then outputs).
//!

use crate::cube::tensor_ops::{
    GemmWeight, MAX_GROUPED, TopsMode, TopsTile, prepared_half, tops_gemm_into,
};
use konyok_kernel::launch::prelude::*;

/// One weight of the wrapper's `a`: rows, row bytes.
type Weight = (usize, usize);

/// The wrapper's settled launch arguments (`tops_gemm_into`'s scope `a`).
struct Args {
    tile: TopsTile,
    mode: TopsMode,
    group: u32,
    k: usize,
    tokens: usize,
    ws: Vec<Weight>,
}

/// `TopsMode` from the id the wrapper's `a` carries (`HiLo` 0, `Half` 1, `Int8` 2,
/// `HalfScaled` 3).
fn mode_of(v: u32) -> Option<TopsMode> {
    match v {
        0 => Some(TopsMode::HiLo),
        1 => Some(TopsMode::Half),
        2 => Some(TopsMode::Int8),
        3 => Some(TopsMode::HalfScaled),
        _ => None,
    }
}

/// The wrapper's `a` (`cube/tensor_ops.rs` — `tops_gemm_into`): `[mode, v1, tile.ra, tile.rt,
/// tile.sg, tile.ks, tile.db, group, n weights, k, tokens, then per weight rows, rb]`, 1–3
/// weights (`MAX_GROUPED`); the tile and the `v1` flag arrive settled by the body. The `v1`
/// branch (interleaved hi/lo `xa`/`xb`) is one no fixture exercises and the bufs list carries no
/// `xb`, so `a` with `v1` set is refused.
fn parse(a: &[u32]) -> Option<Args> {
    if a.len() < 13 || !(a.len() - 11).is_multiple_of(2) || a[1] != 0 {
        return None;
    }
    let nw = (a.len() - 11) / 2;
    if nw > MAX_GROUPED {
        return None;
    }
    let mut ws = Vec::with_capacity(nw);
    for i in 0..nw {
        ws.push((a[11 + 2 * i] as usize, a[12 + 2 * i] as usize));
    }
    Some(Args {
        tile: TopsTile::new(
            a[2] as usize,
            a[3] as usize,
            a[4] as usize,
            a[5] as usize,
            a[6] != 0,
        ),
        mode: mode_of(a[0])?,
        group: a[7],
        k: a[9] as usize,
        tokens: a[10] as usize,
        ws,
    })
}

/// A hand-MSL info word as the tap records it (`ltrace::wgpu_dispatch`: saturating to u32::MAX).
fn u32_of(v: u64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// `q.tops_gemm`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.tops_gemm"
    }
}

impl Launcher for L {
    /// The wrapper's one MSL launch (`konyok_qgemm_tops`): grid `[token tiles, row tiles, 1]`, the
    /// bindings w0.., xa, inv, out0.. (a weight is `upload_words`' buffer — row bytes rounded up
    /// to words plus two pad words; `xa`/`inv` as `prepare_x` allocates them; f32 outputs), and
    /// the info words `[k, tokens, rows, rb, row tiles]` per weight. Off Metal (`caps.msl`) the
    /// hand MSL cannot launch; `Half` is refused by the body (`v1` in `parse`).
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if !caps.msl {
            return None;
        }
        let g = parse(a)?;
        if g.mode == TopsMode::Half {
            return None;
        }
        if !g.tile.valid() {
            return None;
        }
        if g.group == 0 || !g.group.is_multiple_of(32) || !g.k.is_multiple_of(g.group as usize) {
            return None;
        }
        if g.ws.len() > 1 && !crate::knobs::gemm::get().tops_group {
            return None;
        }
        if g.k == 0 || g.tokens == 0 || !g.k.is_multiple_of(g.tile.ks) {
            return None;
        }
        let tiles_t = g.tokens.div_ceil(g.tile.rt);
        let tiles: Vec<usize> =
            g.ws.iter()
                .map(|&(rows, _)| rows.div_ceil(g.tile.ra))
                .collect();
        let tiles_r: usize = tiles.iter().sum();
        if tiles_t > 65_535
            || tiles_r > 65_535
            || g.ws.iter().any(|&(rows, _)| i32::try_from(rows).is_err())
        {
            return None;
        }
        let n = g.tokens as u64 * g.k as u64;
        let (xa, inv) = match g.mode {
            TopsMode::HiLo => (4 * n, 4 * g.tokens as u64),
            TopsMode::Half => (2 * n, 4),
            TopsMode::HalfScaled => (2 * n, 4 * g.tokens as u64),
            TopsMode::Int8 => (n.next_multiple_of(4), 4 * g.tokens as u64),
        };
        let mut sizes = Vec::with_capacity(2 * g.ws.len() + 2);
        for &(rows, rb) in &g.ws {
            sizes.push((rows as u64 * rb as u64).div_ceil(4) * 4 + 8);
        }
        sizes.push(xa);
        sizes.push(inv);
        for &(rows, _) in &g.ws {
            sizes.push(g.tokens as u64 * rows as u64 * 4);
        }
        let mut info = vec![g.k as u64, g.tokens as u64];
        for (&(rows, rb), t) in g.ws.iter().zip(&tiles) {
            info.extend([rows as u64, rb as u64, *t as u64]);
        }
        Some(vec![Disp {
            name: "konyok_qgemm_tops".to_owned(),
            grid: [tiles_t as u32, tiles_r as u32, 1],
            sizes,
            info: info.iter().map(|&v| u32_of(v)).collect(),
        }])
    }

    /// Unpack `a` and `bufs`; [`tops_gemm_into`] re-runs the wrapper's own checks (the ltrace
    /// scope is there, M4-S6f) and writes the trailing outputs in place.
    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let g = parse(a).ok_or_else(|| Error::InvalidInput(format!("q.tops_gemm: {a:?}")))?;
        let nw = g.ws.len();
        if bufs.len() != 2 + 2 * nw {
            return Err(Error::InvalidInput(format!(
                "q.tops_gemm: {} buffers, want [xa, inv, w0.., out0..] ({})",
                bufs.len(),
                2 + 2 * nw
            )));
        }
        let mut xp = prepared_half(cx.client, &bufs[0].handle, g.tokens, g.k)?;
        xp.mode = g.mode;
        xp.inv = bufs[1].handle.clone();
        let ws: Vec<GemmWeight<'_>> =
            g.ws.iter()
                .enumerate()
                .map(|(i, &(rows, rb))| GemmWeight {
                    w: &bufs[2 + i].handle,
                    out: &bufs[2 + nw + i].handle,
                    rows,
                    rb,
                })
                .collect();
        tops_gemm_into(cx.client, &xp, g.tile, &ws, g.group)
    }
}

konyok_core::register!(LaunchRegistry, L);
