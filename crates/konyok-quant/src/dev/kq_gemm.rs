// SPDX-License-Identifier: Apache-2.0

//! Task M4-L35 (H), template T-L: launcher `q.kq_gemm` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `kq_gemm_into` (`crates/konyok-quant/src/cube/kq.rs`, M4-S6b).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: `[xa, inv, w0.., out0..]`.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::kq::{ALL_FMTS, KqFmt, KqW, kq_gemm_into, sg8_layout};
use crate::cube::tensor_ops::{TopsMode, TopsTile, prepared_half};

/// One weight of the wrapper's `a`: format, rows, row bytes.
type Weight = (KqFmt, usize, usize);

/// The wrapper's settled launch arguments (`kq_gemm_into`'s scope `a`).
struct Args {
    tile: TopsTile,
    mode: TopsMode,
    sg8: bool,
    f32x: bool,
    split: bool,
    k: usize,
    tokens: usize,
    ws: Vec<Weight>,
    splits: usize,
}

/// `TopsMode` from the id the wrapper's `a` carries (`HiLo` 0, `Half` 1, `Int8` 2).
fn mode_of(v: u32) -> Option<TopsMode> {
    match v {
        0 => Some(TopsMode::HiLo),
        1 => Some(TopsMode::Half),
        2 => Some(TopsMode::Int8),
        _ => None,
    }
}

/// The wrapper's `a` (`cube/kq.rs` — `kq_gemm_into`): `[ra, rt, sg, ks, db, mode, sg8, f32x,
/// split, k, tokens, then per weight fmt.id(), rows, rb, then splits]`.
fn parse(a: &[u32]) -> Option<Args> {
    if a.len() < 15 || !(a.len() - 12).is_multiple_of(3) {
        return None;
    }
    let nw = (a.len() - 12) / 3;
    let mut ws = Vec::with_capacity(nw);
    for i in 0..nw {
        let b = 11 + 3 * i;
        ws.push((
            *ALL_FMTS.get(a[b] as usize)?,
            a[b + 1] as usize,
            a[b + 2] as usize,
        ));
    }
    Some(Args {
        tile: TopsTile::new(
            a[0] as usize,
            a[1] as usize,
            a[2] as usize,
            a[3] as usize,
            a[4] != 0,
        ),
        mode: mode_of(a[5])?,
        sg8: a[6] != 0,
        f32x: a[7] != 0,
        split: a[8] != 0,
        k: a[9] as usize,
        tokens: a[10] as usize,
        ws,
        splits: a[a.len() - 1] as usize,
    })
}

/// `splitk` (`cube/kq.rs` — private there, copied): `KONYOK_KQ_SPLITK` for launches under 1024
/// threadgroups with at least 4096 columns, else one split.
fn splitk(tgs: usize, k: usize, ks: usize) -> usize {
    let forced = crate::knobs::kq::get().splitk.map(|v| v as usize);
    let s = match forced {
        Some(f) if tgs < 1024 && k >= 4096 => f,
        _ => 1,
    };
    s.clamp(1, (k / ks).max(1))
}

/// The wrapper's checks and the settled row/token tiles, plus `kz` when split-K runs.
fn settle(g: &Args) -> Option<(usize, Vec<usize>, Option<usize>)> {
    if g.k == 0 || g.tokens == 0 || g.tile.ks == 0 {
        return None;
    }
    if !g.tile.valid() || g.tile.ks < 16 || !g.k.is_multiple_of(g.tile.ks) {
        return None;
    }
    if g.f32x && !(g.sg8 && g.mode == TopsMode::Half) {
        return None;
    }
    if g.sg8 && sg8_layout(g.tile).is_none() {
        return None;
    }
    let tiles_t = g.tokens.div_ceil(g.tile.rt);
    let tiles: Vec<usize> = g.ws.iter().map(|w| w.1.div_ceil(g.tile.ra)).collect();
    let tiles_r: usize = tiles.iter().sum();
    if tiles_t > 65_535 || tiles_r > 65_535 || g.ws.iter().any(|w| i32::try_from(w.1).is_err()) {
        return None;
    }
    if g.split && (g.splits < 2 || g.ws.iter().any(|w| !(w.1 * g.tokens).is_multiple_of(4))) {
        return None;
    }
    let kz = if g.split {
        let s0 = splitk(tiles_t * tiles_r, g.k, g.tile.ks);
        let kz = g.k.div_ceil(s0).next_multiple_of(g.tile.ks);
        if g.k.div_ceil(kz) != g.splits {
            return None;
        }
        Some(kz)
    } else {
        None
    };
    Some((tiles_t, tiles, kz))
}

/// A hand-MSL info word as the tap records it (`ltrace::wgpu_dispatch`: saturating to u32::MAX).
fn u32_of(v: u64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// `q.kq_gemm`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.kq_gemm"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if !caps.msl {
            return None;
        }
        let g = parse(a)?;
        let (tiles_t, tiles, kz) = settle(&g)?;
        let tiles_r: usize = tiles.iter().sum();
        let n = g.tokens as u64 * g.k as u64;
        let (xa, inv) = match g.mode {
            TopsMode::HiLo => (4 * n, 4 * g.tokens as u64),
            TopsMode::Half if g.f32x => (4 * n, 4),
            TopsMode::Half => (2 * n, 4),
            TopsMode::HalfScaled => (2 * n, 4 * g.tokens as u64),
            TopsMode::Int8 => (n.next_multiple_of(4), 4 * g.tokens as u64),
        };
        let planes = if g.split { g.splits as u64 } else { 1 };
        let mut sizes = Vec::with_capacity(2 * g.ws.len() + 2);
        for w in &g.ws {
            sizes.push((w.1 as u64 * w.2 as u64).div_ceil(4) * 4 + 8);
        }
        sizes.push(xa);
        sizes.push(inv);
        for w in &g.ws {
            sizes.push(planes * g.tokens as u64 * w.1 as u64 * 4);
        }
        let mut info = vec![g.k as u64, g.tokens as u64];
        for (w, t) in g.ws.iter().zip(&tiles) {
            info.extend([w.1 as u64, w.2 as u64, *t as u64]);
        }
        if let Some(kz) = kz {
            info.push(kz as u64);
        }
        let mut out = vec![Disp {
            name: "konyok_kq_gemm".to_owned(),
            grid: [tiles_t as u32, tiles_r as u32, planes as u32],
            sizes,
            info: info.iter().map(|&v| u32_of(v)).collect(),
        }];
        if g.split {
            for w in &g.ws {
                let n4 = w.1 as u64 * g.tokens as u64 / 4;
                let groups = n4.div_ceil(256);
                let gx = groups.min(65_535);
                let gy = groups.div_ceil(65_535).max(1);
                out.push(Disp {
                    name: "konyok_kq_splitk_sum".to_owned(),
                    grid: [gx as u32, gy as u32, 1],
                    sizes: vec![
                        g.splits as u64 * g.tokens as u64 * w.1 as u64 * 4,
                        g.tokens as u64 * w.1 as u64 * 4,
                    ],
                    info: vec![u32_of(n4), u32_of(g.splits as u64)],
                });
            }
        }
        Some(out)
    }

    /// Unpack `a` and `bufs`; [`kq_gemm_into`] re-runs the wrapper's checks (the ltrace scope is
    /// there, M4-S6b) and writes the trailing outputs in place.
    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let g = parse(a).ok_or_else(|| Error::InvalidInput(format!("q.kq_gemm: {a:?}")))?;
        let nw = g.ws.len();
        if bufs.len() != 2 + 2 * nw {
            return Err(Error::InvalidInput(format!(
                "q.kq_gemm: {} buffers, want [xa, inv, w0.., out0..] ({})",
                bufs.len(),
                2 + 2 * nw
            )));
        }
        let mut xp = prepared_half(cx.client, &bufs[0].handle, g.tokens, g.k)?;
        xp.mode = g.mode;
        xp.f32x = g.f32x;
        xp.inv = bufs[1].handle.clone();
        let ws: Vec<KqW<'_>> =
            g.ws.iter()
                .enumerate()
                .map(|(i, &(fmt, rows, rb))| (&bufs[2 + i], fmt, rows, rb))
                .collect();
        let outs: Vec<&CubeTensor> = bufs[2 + nw..].iter().collect();
        kq_gemm_into(cx.client, &xp, g.tile, &ws, &outs)
    }
}

konyok_core::register!(LaunchRegistry, L);
