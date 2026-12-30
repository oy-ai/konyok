// SPDX-License-Identifier: Apache-2.0

//! Task M4-L44 (H), template T-L: launcher `q.moe_gemm` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `gemm_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7; one weight or the up / gate pair).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: the `_into`'s tensors (bank words, `GemmIdInput`'s buffers) then outputs.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::portable_on;
use crate::cube::kq::{ALL_FMTS, KqFmt};
use crate::cube::tensor_ops::{MslKernel, TopsMode, TopsTile};

/// The scope line's `xp.mode` as the enum (`HiLo` 0, `Half` 1, `Int8` 2).
fn tops_mode(mode: u32) -> Option<TopsMode> {
    match mode {
        0 => Some(TopsMode::HiLo),
        1 => Some(TopsMode::Half),
        2 => Some(TopsMode::Int8),
        _ => None,
    }
}

/// The scope line's `w.fmt.id()` as the format.
fn kq_fmt(fmt: u32) -> Option<KqFmt> {
    ALL_FMTS.get(fmt as usize).copied()
}

/// `q.moe_gemm`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_gemm"
    }
}

impl Launcher for L {
    /// The MSL tail of `gemm_id_launch` (`cube/moe.rs`:831–909, M4-S7c): `a` is
    /// `[sg8, tile.ra, tile.rt, tile.sg, tile.ks, tile.db, xp.mode, w.fmt.id(), pair,
    /// token_grid, k, n, rows, rb, stride, n_active]`, the final tile and grid of the wrapper.
    /// Its applicability checks: Metal (hand-written MSL, not the forced portable kernels), a
    /// valid tile of `k`, the tensor-op unit on the sg8-disabled path (the sg8 layout on the
    /// other), and the wrapper's `k` / tile split. The launch: `konyok_moe_gemm`, grid
    /// `[token_grid, rows / ra, nout · n_active]` of `32 · sg` threads, bindings `w`, `xa`,
    /// `inv`, `out`, `tab`, the second bank, the second output, the info words
    /// `[k, n, rows, rb, stride, n_active]`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let chunk = a.first_chunk::<16>()?;
        let &[
            sg8,
            ra,
            rt,
            sg,
            ks,
            db,
            mode,
            fmt,
            pair,
            token_grid,
            k,
            n,
            rows,
            rb,
            stride,
            n_active,
        ] = chunk;
        let (kn, nn, rowsn) = (k as usize, n as usize, rows as usize);
        let mode = tops_mode(mode)?;
        let fmt = kq_fmt(fmt)?;
        let tile = TopsTile::new(ra as usize, rt as usize, sg as usize, ks as usize, db != 0);
        if kn == 0
            || nn == 0
            || rowsn == 0
            || n_active == 0
            || token_grid == 0
            || !tile.valid()
            || !kn.is_multiple_of(tile.ks)
        {
            return None;
        }
        if !caps.msl || (crate::knobs::moe::get().portable && portable_on(caps)) {
            return None;
        }
        if sg8 == 0 {
            if !caps.tensor_ops {
                return None;
            }
        } else if crate::cube::moe::gemm_id_source_sg8(tile, mode, fmt, pair != 0).is_none() {
            return None;
        }
        let nout = if pair != 0 { 2u64 } else { 1u64 };
        let words = (stride as u64) * (n_active as u64) + 8;
        let (xa, inv) = match mode {
            TopsMode::HiLo => ((4 * nn * kn) as u64, (4 * nn) as u64),
            TopsMode::Half => ((2 * nn * kn) as u64, 4),
            TopsMode::HalfScaled => ((2 * nn * kn) as u64, (4 * nn) as u64),
            TopsMode::Int8 => ((nn * kn).next_multiple_of(4) as u64, (4 * nn) as u64),
        };
        let out = (4 * nn * rowsn) as u64;
        let tab = 12 * (n_active as u64);
        Some(vec![Disp {
            name: "konyok_moe_gemm".into(),
            grid: [
                token_grid,
                rowsn.div_ceil(tile.ra) as u32,
                (nout * (n_active as u64)) as u32,
            ],
            sizes: vec![words, xa, inv, out, tab, words, out],
            info: vec![k, n, rows, rb, stride, n_active],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let Some(chunk) = a.first_chunk::<16>() else {
            return Err(Error::InvalidInput(format!(
                "q.moe_gemm: {} args, want 16",
                a.len()
            )));
        };
        let &[
            sg8,
            ra,
            rt,
            sg,
            ks,
            db,
            mode,
            fmt,
            pair,
            token_grid,
            k,
            n,
            rows,
            rb,
            stride,
            n_active,
        ] = chunk;
        let [w, xa, inv, out, tab, w2, out2] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.moe_gemm: {} bufs, want 7",
                bufs.len()
            )));
        };
        let tile = TopsTile::new(ra as usize, rt as usize, sg as usize, ks as usize, db != 0);
        let mode = tops_mode(mode)
            .ok_or_else(|| Error::InvalidInput(format!("q.moe_gemm: mode {mode}")))?;
        let fmt =
            kq_fmt(fmt).ok_or_else(|| Error::InvalidInput(format!("q.moe_gemm: fmt {fmt}")))?;
        if !tile.valid() || k == 0 || token_grid == 0 || !k.is_multiple_of(tile.ks as u32) {
            return Err(Error::InvalidInput(format!(
                "q.moe_gemm: tile {tile:?} for k {k}"
            )));
        }
        if !cx.caps.msl {
            return Err(Error::Unsupported(
                "q.moe_gemm: hand-written MSL, this device is not Metal".into(),
            ));
        }
        let pair = pair != 0;
        let (entry, source) = if sg8 != 0 {
            crate::cube::moe::gemm_id_source_sg8(tile, mode, fmt, pair).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "q.moe_gemm: tile {tile:?}: no simdgroup 8x8 layout"
                ))
            })?
        } else {
            crate::cube::moe::gemm_id_source(tile, mode, fmt, pair)
        };
        let info = vec![
            u64::from(k),
            u64::from(n),
            u64::from(rows),
            u64::from(rb),
            u64::from(stride),
            u64::from(n_active),
        ];
        let kargs = KernelArguments::new()
            .with_buffer(w.handle.clone().binding())
            .with_buffer(xa.handle.clone().binding())
            .with_buffer(inv.handle.clone().binding())
            .with_buffer(out.handle.clone().binding())
            .with_buffer(tab.handle.clone().binding())
            .with_buffer(w2.handle.clone().binding())
            .with_buffer(out2.handle.clone().binding());
        let nout = if pair { 2 } else { 1 };
        let kernel = MslKernel {
            name: "konyok_moe_gemm",
            entry,
            source,
            threads: 32 * sg,
        };
        cx.client.launch(
            Box::new(kernel),
            CubeCount::Static(token_grid, rows.div_ceil(ra), nout * n_active),
            kargs.with_info(MetadataBindingInfo::custom(info)),
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
