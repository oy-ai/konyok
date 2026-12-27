// SPDX-License-Identifier: Apache-2.0

//! Task M4-L36 (H), template T-L: launcher `q.kq_swiglu` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `kq_swiglu_into` (`crates/konyok-quant/src/cube/kq.rs`, M4-S6c).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: `[wu, wg, x, out]` (the `_into`'s `ins` then `outs`; `kq_swiglu_into`'s `ins` are
//! `[wu, wg, x]`).
//!

use konyok_kernel::launch::prelude::*;

/// `q.kq_swiglu`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.kq_swiglu"
    }
}

impl Launcher for L {
    /// `swiglu_gemv`'s applicability checks and `kq_swiglu_into`'s launch shape over `caps`: the
    /// one-token SwiGLU runs as hand MSL only (`tensor_ops::runs_msl` becomes `caps.msl` here),
    /// both weights are KqFormats (`KqFmt::of`, ids into `ALL_FMTS`), rows ≠ 0, and
    /// `KONYOK_UNFUSED=kq_swiglu` turns the wrapper off. One dispatch: `konyok_kq_swiglu` over the row
    /// tiles on the wrapper's `exact_count` grid.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [fu, fg, nr, nsg, k, rows, rb0, rb1, ksplit] = a else {
            return None;
        };
        let _ = crate::cube::kq::ALL_FMTS.get(*fu as usize)?;
        let _ = crate::cube::kq::ALL_FMTS.get(*fg as usize)?;
        let unfused = konyok_config::section::<konyok_config::fixed::Fusion>()
            .disable
            .iter()
            .any(|p| p == "kq_swiglu");
        if *rows == 0 || !caps.msl || unfused {
            return None;
        }
        if *k == 0 || *rb0 == 0 || *rb1 == 0 || *nr == 0 || *nsg == 0 {
            return None;
        }
        let info = vec![*k, *rows, *rb0, *rb1];
        let (rows, nr, nsg) = (*rows as usize, *nr as usize, *nsg as usize);
        let tiles = if *ksplit != 0 {
            rows.div_ceil(nr)
        } else {
            rows.div_ceil(nr.checked_mul(nsg)?)
        };
        let (gx, gy) = konyok_backend::exact_grid_split(tiles)?;
        let wu = rows.checked_mul(*rb0 as usize)?.div_ceil(4) * 4 + 8;
        let wg = rows.checked_mul(*rb1 as usize)?.div_ceil(4) * 4 + 8;
        let x = (*k as usize).checked_mul(4)?;
        let mid = rows.checked_mul(4)?;
        Some(vec![Disp {
            name: "konyok_kq_swiglu".to_owned(),
            grid: [gx, gy, 1],
            sizes: vec![wu as u64, wg as u64, x as u64, mid as u64],
            info,
        }])
    }

    /// Unpack `a` and `bufs`; `kq_swiglu_into` re-derives nr / nsg / ksplit from the knobs (the
    /// ltrace scope lives there) and launches `konyok_kq_swiglu` into the trailing `out`.
    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [fu, fg, _nr, _nsg, k, rows, rb0, rb1, _ksplit] = a else {
            return Err(Error::InvalidInput(format!("q.kq_swiglu: {a:?}")));
        };
        let [wu, wg, x, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.kq_swiglu: {} bufs, want [wu, wg, x, out]",
                bufs.len()
            )));
        };
        let fmt_of = |v: u32| {
            crate::cube::kq::ALL_FMTS
                .get(v as usize)
                .copied()
                .ok_or_else(|| Error::InvalidInput(format!("q.kq_swiglu: {v} is not a KqFmt id")))
        };
        crate::cube::kq::kq_swiglu_into(
            [wu, wg, x],
            [out],
            [fmt_of(*fu)?, fmt_of(*fg)?],
            [*k as usize, *rows as usize],
            [*rb0 as usize, *rb1 as usize],
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
