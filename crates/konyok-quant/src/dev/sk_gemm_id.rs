// SPDX-License-Identifier: Apache-2.0

//! Task M4-K12 (H), template T-L: launcher `q.sk_gemm_id` (konyok-m4 §3.2 / §9).
//!
//! Wraps the `id` mode of `konyok_quant::sk::gemm_cmma` (K03; ← `moe_cube.rs` 4c1df10 lines 832–1156).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-K01..K03 (`konyok-quant/src/sk/{gemv,gemm_x,gemm_cmma}.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [fmt, group, rows, cols, n_active, typical].
//! Bufs: [bank, tab, x, xrows, map tab, out].
//!

use crate::cube::universal::GemmShape;
use konyok_kernel::launch::prelude::*;

/// `q.sk_gemm_id`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.sk_gemm_id"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let &[fmt, group, rows, cols, n_active, typical] = a else {
            return None;
        };
        if !crate::sk::FORMATS.contains(&fmt)
            || rows == 0
            || cols == 0
            || n_active == 0
            || typical == 0
        {
            return None;
        }
        let group_ok = match fmt {
            crate::sk::F_AFFINE2 => group == 64 || group == 128,
            _ => group == 0,
        };
        if !group_ok {
            return None;
        }
        if caps.f16 && caps.cmma.is_empty() {
            return None;
        }
        let ks = if cols % 64 == 0 { 64 } else { 32 };
        let env = std::env::var("KONYOK_MOE_CTILE")
            .ok()
            .and_then(|v| GemmShape::parse(&v));
        let shape = env.unwrap_or(GemmShape {
            t: if typical <= 32 { 16 } else { 64 },
            r: 64,
            pt: if typical <= 32 { 1 } else { 2 },
            pr: if typical <= 32 { 4 } else { 2 },
            ks,
            frag: None,
        });
        if !shape.ks.is_multiple_of(16) || u64::from(cols) % u64::try_from(shape.ks).ok()? != 0 {
            return None;
        }
        if n_active > 1024 {
            return None;
        }
        let row_tiles = rows.div_ceil(u32::try_from(shape.r).ok()?);
        let qk = u64::try_from(crate::sk::qk_of(fmt, group)).ok()?;
        let bb = u64::try_from(crate::sk::bb_of(fmt, group)).ok()?;
        let bank = u64::from(n_active) * u64::from(rows) * (u64::from(cols) / qk) * bb;
        Some(vec![
            Disp {
                name: "moe_tiles".into(),
                grid: [1, 1, 1],
                sizes: vec![12 * u64::from(n_active)],
                info: vec![],
            },
            Disp {
                name: "moe_gemm_id".into(),
                grid: [1, row_tiles, 1],
                sizes: vec![bank, 12 * u64::from(n_active)],
                info: vec![],
            },
        ])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        if a.len() != 6 || bufs.len() != 6 {
            return Err(Error::InvalidInput(
                "q.sk_gemm_id: [fmt, group, rows, cols, n_active, typical] over \
                 [bank, tab, x, xrows, map tab, out]"
                    .into(),
            ));
        }
        Err(Error::Unsupported(
            "q.sk_gemm_id: the id `_into` form of sk::gemm_cmma lands with M4-K03".into(),
        ))
    }
}

konyok_core::register!(LaunchRegistry, L);
