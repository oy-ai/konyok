// SPDX-License-Identifier: Apache-2.0

//! Task M4-L30 (H), template T-L: launcher `q.tops_x` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `tops_x_into` (`crates/konyok-quant/src/cube/tensor_ops.rs`, M4-S6e).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): `[mode, k, tokens, v1]` (its scope line), element for element (M4-A rule).
//! Bufs: `[x, xa, inv]` (`xa` / `inv` the outputs).
//!

use crate::cube::tensor_ops::TopsMode;
use konyok_kernel::launch::prelude::*;

/// The wrapper's `grid` (`cube/mod.rs` — private there, copied): `n` cubes as a 1-D grid up to
/// 65 535, else 2-D with one dimension capped at 65 535 (the `Half` branch's `(n / 4)` over 256).
fn grid_of(n: u64) -> Option<[u32; 3]> {
    let n = u32::try_from(n).ok()?;
    let x = n.clamp(1, 65_535);
    Some([x, n.div_ceil(x).max(1), 1])
}

/// `q.tops_x`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.tops_x"
    }
}

impl Launcher for L {
    /// The wrapper's three hand-MSL launches (`tops_x_into`): `konyok_split_hilo` (`HiLo`, one cube
    /// per token), `konyok_to_half` (`Half`, `(n / 4) / 256` cubes) and `konyok_quant_i8` (`Int8`, one
    /// cube per token); the bindings each writes with the bytes `prepare_x` allocates (`x` f32
    /// `4·n`; `xa` `4·n` / `2·n` / `n` rounded up to 4; `inv` `4·tokens` — `Half` binds neither
    /// `inv` nor anything else) and the info words `[k, tokens, v1]` / `[n]` / `[k]`. The hand
    /// MSL cannot launch off Metal (`caps.msl`); the inputs are `prepare_x`'s check (its only
    /// caller): `k` a nonzero multiple of 32, `tokens` nonzero, `2·tokens·k` within `i32`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        if !caps.msl {
            return None;
        }
        let [mode, k, tokens, v1] = a else {
            return None;
        };
        let (k, tokens) = (*k as usize, *tokens as usize);
        if k == 0 || !k.is_multiple_of(32) || tokens == 0 {
            return None;
        }
        let n = (tokens as u64) * (k as u64);
        if n > (i32::MAX as u64) / 2 {
            return None;
        }
        let (k_u, tokens_u) = (u32::try_from(k).ok()?, u32::try_from(tokens).ok()?);
        let d = match *mode {
            0 => Disp {
                name: "konyok_split_hilo".to_owned(),
                grid: [tokens_u, 1, 1],
                sizes: vec![4 * n, 4 * n, 4 * u64::from(tokens_u)],
                info: vec![k_u, tokens_u, *v1],
            },
            1 => Disp {
                name: "konyok_to_half".to_owned(),
                grid: grid_of((n / 4).div_ceil(256))?,
                sizes: vec![4 * n, 2 * n],
                info: vec![u32::try_from(n).ok()?],
            },
            2 => Disp {
                name: "konyok_quant_i8".to_owned(),
                grid: [tokens_u, 1, 1],
                sizes: vec![4 * n, n.next_multiple_of(4), 4 * u64::from(tokens_u)],
                info: vec![k_u],
            },
            3 => Disp {
                name: "konyok_scale_half".to_owned(),
                grid: [tokens_u, 1, 1],
                sizes: vec![4 * n, 2 * n, 4 * u64::from(tokens_u)],
                info: vec![k_u, tokens_u, *v1],
            },
            _ => return None,
        };
        Some(vec![d])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [mode, k, tokens, _v1] = a else {
            return Err(Error::InvalidInput(format!(
                "q.tops_x: {} args, want [mode, k, tokens, v1]",
                a.len()
            )));
        };
        let [x, xa, inv] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.tops_x: {} bufs, want [x, xa, inv]",
                bufs.len()
            )));
        };
        let mode = match *mode {
            0 => TopsMode::HiLo,
            1 => TopsMode::Half,
            2 => TopsMode::Int8,
            3 => TopsMode::HalfScaled,
            m => return Err(Error::InvalidInput(format!("q.tops_x: mode {m}"))),
        };
        crate::cube::tensor_ops::tops_x_into(
            cx.client,
            mode,
            &x.handle,
            [*tokens as usize, *k as usize],
            &xa.handle,
            &inv.handle,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
