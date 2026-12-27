// SPDX-License-Identifier: Apache-2.0

//! Task M4-K10 (H), template T-L: launcher `q.sk_gemm_cmma` (konyok-m4 §3.2 / §9).
//!
//! Wraps `konyok_quant::sk::gemm_cmma::gemm_cmma_into` (konyok M4-K03).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-K01..K03 (`konyok-quant/src/sk/{gemv,gemm_x,gemm_cmma}.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [fmt, group, rows, cols, t, then the tuned tile].
//! Bufs: [w, tab, x, out].
//!

use crate::cube::universal::GemmShape;
use crate::sk::gemv::SkArgs;
use crate::sk::{FORMATS, bb_of, qk_of, tab_of};
use konyok_kernel::launch::prelude::*;

/// The fixed args of a `q.sk_gemm_cmma` launch: `[fmt, group, rows, cols, t]`; the tuned tile
/// knobs of M4-K07's candidates follow and this launcher ignores them.
struct Problem {
    fmt: u32,
    group: u32,
    rows: u32,
    cols: u32,
    t: u32,
}

/// The problem of `a`, or `None`: a shape no fixture exercises — an unknown format, an affine
/// format at a group other than 64 / 128, an empty dimension, or a row that is not whole blocks of
/// `qk` values along K.
fn problem(a: &[u32]) -> Option<Problem> {
    let [fmt, group, rows, cols, t, ..] = a else {
        return None;
    };
    if *rows == 0 || *cols == 0 || *t == 0 || !FORMATS.contains(fmt) {
        return None;
    }
    if *fmt == crate::sk::F_AFFINE2 && !matches!(*group, 64 | 128) {
        return None;
    }
    if !(*cols as usize).is_multiple_of(qk_of(*fmt, *group)) {
        return None;
    }
    Some(Problem {
        fmt: *fmt,
        group: *group,
        rows: *rows,
        cols: *cols,
        t: *t,
    })
}

/// `q.sk_gemm_cmma`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.sk_gemm_cmma"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = caps;
        let p = problem(a)?;
        let d = GemmShape::DEFAULT;
        let (rows, cols, t) = (p.rows as u64, p.cols as u64, p.t as u64);
        let qk = qk_of(p.fmt, p.group) as u64;
        let bb = bb_of(p.fmt, p.group) as u64;
        let words = (rows * (cols / qk) * bb).div_ceil(4) + 2;
        Some(vec![Disp {
            name: "sk_gemm_cmma".to_string(),
            grid: [p.t.div_ceil(d.t as u32), p.rows.div_ceil(d.r as u32), 1],
            sizes: vec![
                words * 4,
                tab_of(p.fmt).len() as u64 * 4,
                t * cols * 4,
                t * rows * 4,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let p = problem(a)
            .ok_or_else(|| Error::InvalidInput(format!("q.sk_gemm_cmma: bad args {a:?}")))?;
        let [w, tab, x, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.sk_gemm_cmma: needs [w, tab, x, out], got {} bufs",
                bufs.len()
            )));
        };
        crate::sk::gemm_cmma::gemm_cmma_into(
            &SkArgs {
                fmt: p.fmt,
                group: p.group,
                rows: p.rows,
                cols: p.cols,
                t: p.t,
            },
            w,
            tab,
            x,
            out,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
