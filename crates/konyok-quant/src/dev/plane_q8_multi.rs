// SPDX-License-Identifier: Apache-2.0

//! Task M4-L51 (H), template T-L: launcher `q.plane_q8_multi` (konyok-m4 §3.2 / §9).
//!
//! Wraps `q8_multi` (`git show 4c1df10:crates/konyok-quant/src/cube/mod.rs` lines 1413–1488).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S5 (`konyok-quant/src/cube/mod.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [n weights (1–3), swiglu, tokens, cols, rows of each weight].
//! Bufs: [w0 (, w1 (, w2)), x, outs in weight order (one out when swiglu)].
//! Expected on Vulkan (instantiated from M4-J0's fixtures; check the id there before starting).
//!

use konyok_kernel::launch::prelude::*;

/// `PLANE_ROWS_PER_CUBE` (`cube/mod.rs:202`, private there): rows per cube of the plane kernels.
const RPC: usize = 4;

/// `q.plane_q8_multi`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.plane_q8_multi"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [n, swiglu, tokens, cols, rows @ ..] = a else {
            return None;
        };
        let (n, swiglu, tokens, cols) =
            (*n as usize, *swiglu != 0, *tokens as usize, *cols as usize);
        if rows.len() != n || !(2..=3).contains(&n) {
            return None;
        }
        if (swiglu && (n != 2 || rows[0] != rows[1]))
            || tokens != 1
            || cols == 0
            || !cols.is_multiple_of(32)
            || rows
                .iter()
                .any(|&r| r == 0 || !r.is_multiple_of(RPC as u32))
        {
            return None;
        }
        let uni = crate::knobs::gemm::get()
            .q8_uni
            .as_deref()
            .unwrap_or("gemm");
        if uni.split(',').any(|p| p == "gemv")
            || std::env::var("KONYOK_UNFUSED").is_ok_and(|v| v.split(',').any(|p| p == "q8_multi"))
            || !caps.seg32()
            || (caps.plane32() && caps.kind == konyok_backend::DeviceKind::Metal)
        {
            return None;
        }
        let rows: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
        let rb = crate::row_bytes(&crate::formats::Q8_0, cols).ok()?;
        let total = if swiglu { rows[0] } else { rows.iter().sum() };
        let cubes = u32::try_from(total.div_ceil(RPC)).ok()?;
        let x = cubes.clamp(1, 65_535);
        let y = cubes.div_ceil(x).max(1);
        let w = |r: usize| -> Option<u64> {
            let bytes = r.checked_mul(rb)?;
            u64::try_from(bytes.div_ceil(4) * 4 + 8).ok()
        };
        let o = |r: usize| -> Option<u64> { u64::try_from(r.checked_mul(4)?).ok() };
        let mut sizes = vec![
            w(rows[0])?,
            w(rows[1])?,
            if n == 3 { w(rows[2])? } else { w(rows[1])? },
            o(cols)?,
        ];
        if swiglu {
            sizes.extend([o(rows[0])?, 4, 4]);
        } else {
            for &r in &rows {
                sizes.push(o(r)?);
            }
            while sizes.len() < 7 {
                sizes.push(4);
            }
        }
        Some(vec![Disp {
            name: "qgemv_plane_q8_multi".to_string(),
            grid: [x, y, 1],
            sizes,
            info: Vec::new(),
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = cx;
        let [n, swiglu, tokens, cols, rows @ ..] = a else {
            return Err(Error::Internal("q.plane_q8_multi: short args".into()));
        };
        let (n, swiglu, tokens, cols) =
            (*n as usize, *swiglu != 0, *tokens as usize, *cols as usize);
        if !(2..=3).contains(&n) || rows.len() != n || (swiglu && n != 2) || tokens != 1 {
            return Err(Error::Internal("q.plane_q8_multi: bad args".into()));
        }
        let n_out = if swiglu { 1 } else { n };
        if bufs.len() != n + 1 + n_out {
            return Err(Error::Internal(format!(
                "q.plane_q8_multi: {} bufs, want {}",
                bufs.len(),
                n + 1 + n_out
            )));
        }
        let rows: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
        let rb = crate::row_bytes(&crate::formats::Q8_0, cols)?;
        let ins = [
            &bufs[0],
            &bufs[1],
            &bufs[if n == 3 { 2 } else { 1 }],
            &bufs[n],
        ];
        let last = &bufs[bufs.len() - 1];
        let outs = if swiglu {
            [last, last, last]
        } else if n == 2 {
            [&bufs[n + 1], last, last]
        } else {
            [&bufs[n + 1], &bufs[n + 2], &bufs[n + 3]]
        };
        crate::cube::plane_q8_multi_into(ins, outs, &rows, [cols, rb], swiglu)
    }
}

konyok_core::register!(LaunchRegistry, L);
