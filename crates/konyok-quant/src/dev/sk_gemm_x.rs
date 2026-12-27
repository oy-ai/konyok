// SPDX-License-Identifier: Apache-2.0

//! Task M4-K09 (H), template T-L: launcher `q.sk_gemm_x` (konyok-m4 §3.2 / §9).
//!
//! Wraps `konyok_quant::sk::gemm_x::gemm_x_into` (konyok M4-K02).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-K01..K03 (`konyok-quant/src/sk/{gemv,gemm_x,gemm_cmma}.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [fmt, group, rows, cols, t].
//! Bufs: [w, tab, x, out].
//!

use crate::cube::kernels::GEMM_ROWS;
use crate::sk::gemv::SkArgs;
use crate::sk::{FORMATS, bb_of, qk_of, tab_of};
use konyok_kernel::launch::prelude::*;

/// `q.sk_gemm_x`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.sk_gemm_x"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = caps;
        if a.len() != 5 {
            return None;
        }
        let (fmt, group, rows, cols, t) = (a[0], a[1], a[2], a[3], a[4]);
        if !FORMATS.contains(&fmt) || rows == 0 || t == 0 {
            return None;
        }
        let qk = qk_of(fmt, group);
        if qk == 0 || !(cols as usize).is_multiple_of(qk) {
            return None;
        }
        let words = (rows as usize * (cols as usize / qk) * bb_of(fmt, group)).div_ceil(4) + 2;
        Some(vec![Disp {
            name: "sk_gemm_x".to_string(),
            grid: [t.div_ceil(16), rows.div_ceil(GEMM_ROWS as u32), 1],
            sizes: vec![
                (words * 4) as u64,
                (tab_of(fmt).len() * 4) as u64,
                u64::from(t) * u64::from(cols) * 4,
                u64::from(t) * u64::from(rows) * 4,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        if a.len() != 5 {
            return Err(Error::Internal(format!(
                "q.sk_gemm_x: {} args, expected 5",
                a.len()
            )));
        }
        if bufs.len() != 4 {
            return Err(Error::Internal(format!(
                "q.sk_gemm_x: {} buffers, expected 4",
                bufs.len()
            )));
        }
        let args = SkArgs {
            fmt: a[0],
            group: a[1],
            rows: a[2],
            cols: a[3],
            t: a[4],
        };
        crate::sk::gemm_x::gemm_x_into(&args, &bufs[0], &bufs[1], &bufs[2], &bufs[3])
    }
}

konyok_core::register!(LaunchRegistry, L);
