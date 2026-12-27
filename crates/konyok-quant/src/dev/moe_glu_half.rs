// SPDX-License-Identifier: Apache-2.0

//! Task M4-L48b (H), template T-L: launcher `q.moe_glu_half` (konyok-m4 §3.2 / §3.4; stub m4a 12-11).
//!
//! Wraps `glu_half_into` (`crates/konyok-quant/src/cube/moe.rs`, M4-S7; a launcher id with no L row in the plan: added 12-11 by m4a).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim / threads,
//! the bytes of every binding, the info words of hand MSL) over [`DevCaps`] (never
//! `client.properties()`) and the same env statics, with no device; a branch no fixture exercises
//! answers `None`. `launch` unpacks `a` and `bufs` and calls the `_into` (nothing is allocated,
//! outputs are the trailing `bufs`, written in place). Template: `crates/konyok-quant/src/dev/rows.rs`.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): `[act, f, n]` (its scope line), element for element (M4-A rule).
//! Bufs: `[gu, xa]`.
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::moe_cube::portable_on;
use crate::cube::moe::GluAct;

/// `moe::unfused` (`moe.rs` — private there, copied): the `KONYOK_UNFUSED` list holds `part`.
fn unfused(part: &str) -> bool {
    konyok_config::section::<konyok_config::fixed::Fusion>()
        .disable
        .iter()
        .any(|p| p == part)
}

/// The scope line's `act` as the enum (`Silu` 0, `GeluTanh` 1).
fn glu_act(v: u32) -> Option<GluAct> {
    match v {
        0 => Some(GluAct::Silu),
        1 => Some(GluAct::GeluTanh),
        _ => None,
    }
}

/// `q.moe_glu_half`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.moe_glu_half"
    }
}

impl Launcher for L {
    /// The MSL branch of `glu_merged_half_dev` (`4c1df10:q:moe.rs`:1508–1556; kernel source
    /// `:1521–1543`; the dispatch itself moved to
    /// [`glu_half_into`](crate::cube::moe::glu_half_into), M4-S7g). Its applicability checks:
    /// `KONYOK_UNFUSED` without `moe_gather`, `f % 32`, and the hand MSL on a device that compiles
    /// it (the wrapper's `msl_only`); the `mode_for_kq(rows_hint, f)` check of `:1514` is the
    /// rule's (the scope line carries no `rows_hint`). Off Metal (`msl`) the hand MSL cannot
    /// launch, and the portable kernels take the launch where they run (`KONYOK_MOE_PORTABLE` plus
    /// `moe_cube::runs_on`) — not this branch. The launch: one 256-thread `konyok_moe_glu_half`
    /// dispatch, grid `[n.div_ceil(256), 1, 1]`, bindings `gu` as `[z, 2·f]` f32 (`8·n` bytes,
    /// `n = z·f`) and `xa` as half (`2·n` bytes), the info words `[f, n]`.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [act, f, n] = *a.first_chunk::<3>()?;
        if glu_act(act).is_none() || f == 0 || n == 0 || f % 32 != 0 || unfused("moe_gather") {
            return None;
        }
        if !caps.msl || (crate::knobs::moe::get().portable && portable_on(caps)) {
            return None;
        }
        Some(vec![Disp {
            name: "konyok_moe_glu_half".into(),
            grid: [n.div_ceil(256), 1, 1],
            sizes: vec![8 * u64::from(n), 2 * u64::from(n)],
            info: vec![f, n],
        }])
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [act, f, n] = *a.first_chunk::<3>().ok_or_else(|| {
            Error::InvalidInput(format!("q.moe_glu_half: {} args, want 3", a.len()))
        })?;
        let [gu, xa] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.moe_glu_half: {} bufs, want 2",
                bufs.len()
            )));
        };
        if !cx.caps.msl {
            return Err(Error::Unsupported(
                "q.moe_glu_half: hand-written MSL, this device is not Metal".into(),
            ));
        }
        let act = glu_act(act)
            .ok_or_else(|| Error::InvalidInput(format!("q.moe_glu_half: act {act}")))?;
        if f == 0 || n == 0 || f % 32 != 0 {
            return Err(Error::InvalidInput("q.moe_glu_half: empty shape".into()));
        }
        crate::cube::moe::glu_half_into(gu, act, [f as usize, n as usize], &xa.handle)
    }
}

konyok_core::register!(LaunchRegistry, L);
