// SPDX-License-Identifier: Apache-2.0

//! Task M4-K11 (H), template T-L: launcher `q.sk_gemv_id` (konyok-m4 §3.2 / §9).
//!
//! Wraps the `id` mode of `konyok_quant::sk::gemv` (K01; expert indirection ← `moe_cube.rs` 4c1df10 lines 291–467).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-K01..K03 (`konyok-quant/src/sk/{gemv,gemm_x,gemm_cmma}.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [fmt, group, rows, cols, t, n_expert, k, exact].
//! Bufs: [bank, tab, x, ids, out].
//!

use crate::sk;
use konyok_kernel::launch::prelude::*;

/// `q.sk_gemv_id`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.sk_gemv_id"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let _ = caps;
        if a.len() < 8 {
            return None;
        }
        let (fmt, group, rows, cols, t, n_expert, k) = (a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
        let known = sk::FORMATS.contains(&fmt);
        let shaped = rows > 0 && cols > 0 && t > 0 && n_expert > 0 && k > 0 && k <= n_expert;
        if !known || !shaped {
            return None;
        }
        let qk = u64::try_from(sk::qk_of(fmt, group)).ok()?;
        let bb = u64::try_from(sk::bb_of(fmt, group)).ok()?;
        if qk == 0 || bb == 0 {
            return None;
        }
        let slots = u64::from(t) * u64::from(k);
        let gz = u32::try_from(slots).ok()?;
        let bank = u64::from(n_expert) * u64::from(rows) * u64::from(cols) / qk * bb;
        let tab = u64::try_from(sk::tab_of(fmt).len()).ok()? * 4;
        let sizes = vec![
            bank,
            tab,
            slots * u64::from(cols) * 4,
            slots * 4,
            slots * u64::from(rows) * 4,
        ];
        Some(vec![Disp {
            name: "sk_gemv_id".to_string(),
            grid: [rows.div_ceil(32), 1, gz],
            sizes,
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        if a.len() < 8 || bufs.len() < 5 {
            return Err(Error::Internal(format!(
                "q.sk_gemv_id: expected 8 args and 5 buffers, got {} args and {} buffers",
                a.len(),
                bufs.len()
            )));
        }
        let args = sk::gemv::SkArgs {
            fmt: a[0],
            group: a[1],
            rows: a[2],
            cols: a[3],
            t: a[4],
        };
        let exact = a[7] != 0;
        sk::gemv::gemv_into(&args, exact, &bufs[0], &bufs[1], &bufs[2], &bufs[4])
    }
}

konyok_core::register!(LaunchRegistry, L);
