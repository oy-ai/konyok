// SPDX-License-Identifier: Apache-2.0

//! Task M4-L33 (H), template T-L: launcher `q.kq_gemv` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `kq_gemv_into` (`crates/konyok-quant/src/cube/kq.rs`, M4-S6a; `konyok_kq_gemv` + `konyok_kq_splitk_sum`, 1–3 weights).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): the `a` of its scope line, element for element (M4-A rule).
//! Bufs: `[x, w0.., out0..]`.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::kq::{ALL_FMTS, GEMV_MAX_TOKENS, KqFmt, KqW, MAX_GROUPED, kq_gemv_into};

/// The [`KqFmt`] of a `ggml` format id (`KqFmt::id` is the index in [`ALL_FMTS`]), or `None`.
fn fmt_of(id: u32) -> Option<KqFmt> {
    ALL_FMTS.get(usize::try_from(id).ok()?).copied()
}

/// `q.kq_gemv`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.kq_gemv"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if !caps.msl {
            return None;
        }
        let [nsg, k, tokens, rest @ ..] = a else {
            return None;
        };
        if rest.is_empty() || !rest.len().is_multiple_of(4) {
            return None;
        }
        let (groups, _) = rest.as_chunks::<4>();
        let nw = groups.len();
        if nw > MAX_GROUPED || *nsg == 0 {
            return None;
        }
        let (k32, tokens32) = (*k, *tokens);
        let (k, tokens) = (k32 as usize, tokens32 as usize);
        if k == 0 || tokens == 0 || tokens > GEMV_MAX_TOKENS {
            return None;
        }
        let mut info = Vec::with_capacity(2 + 3 * nw);
        info.extend([k32, tokens32]);
        let mut weights: Vec<u64> = Vec::with_capacity(nw);
        let mut rows_all: u64 = 0;
        for chunk in groups {
            let [f, rows, rb, tiles] = *chunk;
            let fmt = fmt_of(f)?;
            let (rows, rb, tiles) = (rows as usize, rb as usize, tiles as usize);
            if rows == 0 || tiles == 0 || !k.is_multiple_of(fmt.qk()) {
                return None;
            }
            rows_all += tiles as u64;
            info.extend([rows as u32, rb as u32, tiles as u32]);
            weights.push((rows as u64).checked_mul(rb as u64)?.div_ceil(4) * 4 + 8);
        }
        let mut sizes = weights;
        sizes.push((tokens as u64).checked_mul(k as u64)?.checked_mul(4)?);
        for chunk in groups {
            sizes.push(
                (tokens as u64)
                    .checked_mul(chunk[1] as u64)?
                    .checked_mul(4)?,
            );
        }
        let gx = rows_all.min(32_768);
        let gy = rows_all.div_ceil(gx);
        let _ = u32::try_from(gy).ok()?;
        Some(vec![Disp {
            name: "konyok_kq_gemv".to_owned(),
            grid: [gx as u32, gy as u32, tokens32],
            sizes,
            info,
        }])
    }

    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [_, k, tokens, rest @ ..] = a else {
            return Err(Error::InvalidInput(format!(
                "q.kq_gemv: {} args, want at least 3",
                a.len()
            )));
        };
        if rest.is_empty() || !rest.len().is_multiple_of(4) {
            return Err(Error::InvalidInput(format!(
                "q.kq_gemv: {} weight args, want one (fmt, rows, rb, tiles) group per weight",
                rest.len()
            )));
        }
        let nw = rest.len() / 4;
        if nw > MAX_GROUPED {
            return Err(Error::InvalidInput(format!(
                "q.kq_gemv: {nw} weights, at most {MAX_GROUPED}"
            )));
        }
        let (groups, _) = rest.as_chunks::<4>();
        let [x, tail @ ..] = bufs else {
            return Err(Error::InvalidInput("q.kq_gemv: no buffers".into()));
        };
        if tail.len() != 2 * nw {
            return Err(Error::InvalidInput(format!(
                "q.kq_gemv: {} buffers, want {} ([x, w0.., out0..])",
                bufs.len(),
                1 + 2 * nw
            )));
        }
        let (wb, ob) = tail.split_at(nw);
        let mut ws: Vec<KqW<'_>> = Vec::with_capacity(nw);
        for (chunk, w) in groups.iter().zip(wb) {
            let fmt = fmt_of(chunk[0]).ok_or_else(|| {
                Error::InvalidInput(format!("q.kq_gemv: {} is not a KqFmt id", chunk[0]))
            })?;
            ws.push((w, fmt, chunk[1] as usize, chunk[2] as usize));
        }
        let outs: Vec<&CubeTensor> = ob.iter().collect();
        kq_gemv_into(x, &ws, &outs, *k as usize, *tokens as usize)
    }
}

konyok_core::register!(LaunchRegistry, L);
