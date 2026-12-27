// SPDX-License-Identifier: Apache-2.0

//! Task M4-L32 (H), template T-L: launcher `q.plain_gemm` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `plain_gemm_into` and `plain_gemm_many_into` (`crates/konyok-quant/src/cube/tensor_ops.rs`, M4-S6g / S6h); one id, the weight count in `a`.
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [many, elem, tpt, k, tokens, n weights, rows...] (S6g / S6h's scope lists).
//! Bufs: `[w.., x, out..]` as the `_into`s take them.
//!

use crate::cube::kernels::GEMV_MAX_TOKENS;
use crate::cube::tensor_ops::PLAIN_MANY_MAX;
use konyok_kernel::launch::prelude::*;

/// Bytes of a plain weight's device buffer: the row bytes of all rows plus the two zero pad
/// words the uploader appends (`cube/mod.rs::upload_words`; the same `+8` every metal trace
/// records for a weight binding, `dev/rows.rs`'s `upload_words` note).
fn weight_bytes(rows: usize, k: usize, es: u64) -> u64 {
    ((rows as u64) * (k as u64) * es).div_ceil(4) * 4 + 8
}

/// The wrapper's `grid` property (`cube/mod.rs` — private there, copied): `n` cubes as a 1-D
/// grid up to 65 535, else 2-D, one dimension capped at 65 535.
fn grid_of(n: u64) -> Option<[u32; 3]> {
    let n = u32::try_from(n).ok()?;
    let x = n.clamp(1, 65_535);
    Some([x, n.div_ceil(x).max(1), 1])
}

/// `q.plain_gemm`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.plain_gemm"
    }
}

impl Launcher for L {
    /// The wrapper's two MSL launches: `plain_gemm_into`'s (`plain.rs:1425–1433`: one weight,
    /// `tokens > GEMV_MAX_TOKENS`, no tiled / reg mode) and `plain_gemm_many_into`'s (S6h:
    /// 2..=[`PLAIN_MANY_MAX`] weights, `KONYOK_PLAIN_MANY` on, f32 accumulation, `TPT` 1); the `+8`
    /// pad words of every weight; the info words `[rows, k, tokens]` / `[k, tokens, total,
    /// starts.., total]`. Off Metal (`caps.msl`) the hand MSL cannot launch.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if !caps.msl {
            return None;
        }
        let (&many, rest) = a.split_first()?;
        let [elem, tpt, k, tokens, nw, rows @ ..] = rest else {
            return None;
        };
        let es: u64 = match *elem {
            0 => 4,
            1 | 2 => 2,
            _ => return None,
        };
        let (tokens, nw, k) = (*tokens as usize, *nw as usize, *k as usize);
        if k == 0 || !k.is_multiple_of(8) || tokens == 0 || rows.len() != nw {
            return None;
        }
        let k_u = u32::try_from(k).ok()?;
        let tokens_u = u32::try_from(tokens).ok()?;
        if u32::try_from((tokens as u64) * (k as u64)).is_err() {
            return None;
        }
        match many {
            0 => {
                if nw != 1 || tokens <= GEMV_MAX_TOKENS {
                    return None;
                }
                if matches!(
                    crate::knobs::plain::get().gemm.as_deref(),
                    Some("tiled" | "tiled16" | "reg")
                ) {
                    return None;
                }
                let rows = *rows.first()? as usize;
                let tpt = *tpt as usize;
                if rows == 0 || !(1..=8).contains(&tpt) {
                    return None;
                }
                let rows_u = u32::try_from(rows).ok()?;
                if u32::try_from((rows as u64) * (k as u64)).is_err() {
                    return None;
                }
                let n = (rows as u64) * (tokens as u64).div_ceil(tpt as u64);
                if n + 64 * 65_535 > u32::MAX as u64 {
                    return None;
                }
                Some(vec![Disp {
                    name: "konyok_plain_gemm".to_owned(),
                    grid: grid_of(n.div_ceil(64))?,
                    sizes: vec![
                        weight_bytes(rows, k, es),
                        (tokens as u64) * (k as u64) * 4,
                        (tokens as u64) * (rows as u64) * 4,
                    ],
                    info: vec![rows_u, k_u, tokens_u],
                }])
            }
            1 => {
                if !(2..=PLAIN_MANY_MAX).contains(&nw) || tokens <= GEMV_MAX_TOKENS || *tpt != 1 {
                    return None;
                }
                if !crate::knobs::plain::get().many || caps.f64 {
                    return None;
                }
                if rows
                    .iter()
                    .any(|&r| r == 0 || u32::try_from(u64::from(r) * k as u64).is_err())
                {
                    return None;
                }
                let total: u32 = rows.iter().copied().sum();
                let gx = u32::try_from((tokens as u64).div_ceil(8)).ok()?;
                let gy = u32::try_from(u64::from(total).div_ceil(32)).ok()?;
                let mut sizes = Vec::with_capacity(2 * nw + 1);
                for &r in rows {
                    sizes.push(weight_bytes(r as usize, k, es));
                }
                sizes.push((tokens as u64) * (k as u64) * 4);
                for &r in rows {
                    sizes.push((tokens as u64) * u64::from(r) * 4);
                }
                let mut info = vec![k_u, tokens_u, total];
                let mut start = 0;
                for &r in rows {
                    info.push(start);
                    start += r;
                }
                info.push(start);
                Some(vec![Disp {
                    name: "konyok_plain_gemm".to_owned(),
                    grid: [gx, gy, 1],
                    sizes,
                    info,
                }])
            }
            _ => None,
        }
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let Some((&many, rest)) = a.split_first() else {
            return Err(Error::InvalidInput(
                "q.plain_gemm: expected the many flag".into(),
            ));
        };
        let [elem, _tpt, k, tokens, nw, rows @ ..] = rest else {
            return Err(Error::InvalidInput(format!(
                "q.plain_gemm: {} args, want [many, elem, tpt, k, tokens, n weights, rows..]",
                a.len()
            )));
        };
        let (nw, k, tokens) = (*nw as usize, *k as usize, *tokens as usize);
        if rows.len() != nw {
            return Err(Error::InvalidInput(format!(
                "q.plain_gemm: {} rows for {nw} weights",
                rows.len()
            )));
        }
        match many {
            0 => {
                let [w, x, out] = bufs else {
                    return Err(Error::InvalidInput(format!(
                        "q.plain_gemm: {} bufs, want [w, x, out]",
                        bufs.len()
                    )));
                };
                let Some(&rows) = rows.first() else {
                    return Err(Error::InvalidInput("q.plain_gemm: no weight rows".into()));
                };
                crate::cube::tensor_ops::plain_gemm_into(
                    cx.client,
                    *elem,
                    &w.handle,
                    &x.handle,
                    &out.handle,
                    rows as usize,
                    k,
                    tokens,
                )
            }
            1 => {
                let Some((ws, tail)) = bufs.split_at_checked(nw) else {
                    return Err(Error::InvalidInput(format!(
                        "q.plain_gemm: {} bufs for {nw} weights",
                        bufs.len()
                    )));
                };
                let Some((x, outs)) = tail.split_first() else {
                    return Err(Error::InvalidInput(
                        "q.plain_gemm: no activation buffer".into(),
                    ));
                };
                if outs.len() != nw {
                    return Err(Error::InvalidInput(format!(
                        "q.plain_gemm: {} outs for {nw} weights",
                        outs.len()
                    )));
                }
                let mut pairs = Vec::with_capacity(nw);
                for ((w, o), &r) in ws.iter().zip(outs).zip(rows) {
                    pairs.push((&w.handle, &o.handle, r as usize));
                }
                crate::cube::tensor_ops::plain_gemm_many_into(
                    cx.client, *elem, &pairs, &x.handle, k, tokens,
                )
            }
            _ => Err(Error::InvalidInput(format!("q.plain_gemm: many = {many}"))),
        }
    }
}

konyok_core::register!(LaunchRegistry, L);
