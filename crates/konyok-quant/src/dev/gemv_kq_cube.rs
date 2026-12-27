// SPDX-License-Identifier: Apache-2.0

//! Task M4-L38 (H), template T-L: launcher `q.gemv_kq_cube` (konyok-m4 §3.2 / §9).
//!
//! Wraps `gemv` (`git show 4c1df10:crates/konyok-quant/src/cube/kq_gemv_cube.rs` lines 990–1086) over `gemv_with` (834–921: `QgemvQ80`, `QgemvQ4k`, `QgemvQ5k`, `QgemvQ6k`); the knob config comes through `Launcher::tune` (candidates of `GemvCfg`, cold tuner `with_cfg` 959–966).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-S8 (`plain`, `q8f`, `universal`, `kq_gemv_cube`, `kq_cube`, `mmq`, `skinny`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [fmt (`GemvFmt` as its discriminant), rows, k, tokens, then the tuned knobs appended by `tune`].
//! Bufs: [w (packed words), x, out].
//!

use konyok_kernel::launch::prelude::*;

use crate::cube::kq_gemv_cube::{GemvCfg, GemvFmt, gemv_kq_cube_into};
use crate::cube::universal::tune_on;

/// The `#[cube]` kernel `fmt`'s GEMV launches (the four `qgemv_*::launch_unchecked` arms of
/// `gemv_with`, `cube/kq_gemv_cube.rs`).
fn kernel_name(fmt: GemvFmt) -> &'static str {
    match fmt {
        GemvFmt::Q8_0 => "qgemv_q8_0",
        GemvFmt::Q4K => "qgemv_q4k",
        GemvFmt::Q5K => "qgemv_q5k",
        GemvFmt::Q6K => "qgemv_q6k",
        GemvFmt::Mxfp8 => "qgemv_mxfp8",
    }
}

/// `GemvFmt` from the discriminant `a` carries (Q8_0 0, Q4K 1, Q5K 2, Q6K 3: M4-S8m's doc;
/// MXFP8 4).
fn fmt_of(v: u32) -> Option<GemvFmt> {
    match v {
        0 => Some(GemvFmt::Q8_0),
        1 => Some(GemvFmt::Q4K),
        2 => Some(GemvFmt::Q5K),
        3 => Some(GemvFmt::Q6K),
        4 => Some(GemvFmt::Mxfp8),
        _ => None,
    }
}

/// `q.gemv_kq_cube`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.gemv_kq_cube"
    }
}

impl Launcher for L {
    /// `gemv_with`'s applicability checks and launch shape over `caps` (its `plane_width` and
    /// `max_units` client reads become the `caps` fields; the env statics only pick the `cfg`,
    /// which `a` already carries from [`Launcher::tune`]). One dispatch: the format's kernel.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [f, rows, k, tokens, nr, lpb, pr, ks] = a else {
            return None;
        };
        let fmt = fmt_of(*f)?;
        let cfg = GemvCfg {
            nr: *nr as usize,
            lpb: *lpb as usize,
            pr: *pr as usize,
            ks: *ks as usize,
        };
        let pdim = (caps.plane[0] == caps.plane[1] && caps.plane[0] > 0)
            .then_some(caps.plane[0] as usize)?;
        let mu = caps.max_units.min(caps.max_cube_dim[0]) as usize;
        if !cfg.valid(fmt, pdim, mu) {
            return None;
        }
        let (rows, k, tokens) = (*rows as usize, *k as usize, *tokens as usize);
        if k == 0 || !k.is_multiple_of(fmt.qk()) || rows == 0 || tokens == 0 {
            return None;
        }
        let cubes = rows.div_ceil(cfg.pr * cfg.nr);
        let gx = cubes.clamp(1, 65_535);
        let grid = [gx as u32, cubes.div_ceil(gx) as u32, tokens as u32];
        let need = rows.checked_mul(fmt.row_bytes(k))?;
        let need = need.div_ceil(4) * 4 + 8;
        let x = (tokens as u64).checked_mul(k as u64)?.checked_mul(4)?;
        let out = (tokens as u64).checked_mul(rows as u64)?.checked_mul(4)?;
        Some(vec![Disp {
            name: kernel_name(fmt).to_string(),
            grid,
            sizes: vec![need as u64, x, out],
            info: vec![],
        }])
    }

    /// `gemv`'s chain minus the state a launcher cannot see (the thread's forced shape, the
    /// per-device cold picks): `KONYOK_KQ_GEMV`, then the hand shape when `KONYOK_UNI_TUNE=0`, else the
    /// tuner's pick over the format's candidates — the knob product with ≤ 8 planes per cube
    /// (`GemvCfg::candidates`' device-independent part; its `valid` filters need the device),
    /// under exact numerics only those of the hand shape's summation order (`GemvCfg::order`).
    fn tune(&self, a: &[u32], t: &mut dyn Tuner) -> Result<Vec<u32>> {
        let [f, rows, k, tokens] = a else {
            return Err(Error::InvalidInput(format!("q.gemv_kq_cube: {a:?}")));
        };
        let Some(fmt) = fmt_of(*f) else {
            return Err(Error::InvalidInput(format!(
                "q.gemv_kq_cube: fmt {f} is not a GemvFmt discriminant"
            )));
        };
        let knobs = |c: GemvCfg| vec![c.nr as u32, c.lpb as u32, c.pr as u32, c.ks as u32];
        if let Some(v) = std::env::var("KONYOK_KQ_GEMV")
            .ok()
            .and_then(|v| GemvCfg::parse(&v))
        {
            return Ok(knobs(v));
        }
        if !tune_on() {
            return Ok(knobs(GemvCfg::hand(fmt)));
        }
        let decl = GemvCfg::knobs(fmt);
        let mut cands: Vec<GemvCfg> = konyok_kernel::product(decl)
            .iter()
            .filter_map(|c| GemvCfg::from_config(decl, c))
            .filter(|c| c.pr * c.ks <= 8)
            .collect();
        let h = GemvCfg::hand(fmt);
        if !cands.contains(&h) {
            cands.push(h);
        }
        let cands = konyok_kernel::tune::order_pinned(cands, &h, GemvCfg::order);
        let key = format!("kq-cube-gemv-{fmt:?}-{rows}x{k}-t{tokens}");
        let names: Vec<String> = cands.iter().map(|c| c.to_string()).collect();
        let i = t.pick("konyok-kq-cube-gemv", &key, &names)?;
        let c = *cands.get(i).ok_or_else(|| {
            Error::Internal(format!(
                "q.gemv_kq_cube: the tuner picked {i} of {} candidates",
                names.len()
            ))
        })?;
        Ok(knobs(c))
    }

    /// Unpack `a` and `bufs`; [`gemv_kq_cube_into`] re-runs `gemv_with`'s checks (the ltrace
    /// scope lives there, M4-S8m) and launches the format's kernel into the trailing `out`.
    fn launch(&self, _cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let [f, rows, k, tokens, nr, lpb, pr, ks] = a else {
            return Err(Error::InvalidInput(format!("q.gemv_kq_cube: {a:?}")));
        };
        let Some(fmt) = fmt_of(*f) else {
            return Err(Error::InvalidInput(format!(
                "q.gemv_kq_cube: fmt {f} is not a GemvFmt discriminant"
            )));
        };
        let [w, x, out] = bufs else {
            return Err(Error::InvalidInput(format!(
                "q.gemv_kq_cube: {} buffers, want [w, x, out]",
                bufs.len()
            )));
        };
        let cfg = GemvCfg {
            nr: *nr as usize,
            lpb: *lpb as usize,
            pr: *pr as usize,
            ks: *ks as usize,
        };
        gemv_kq_cube_into(
            [w, x],
            [out],
            fmt,
            [*rows as usize, *k as usize, *tokens as usize],
            cfg,
        )
    }
}

konyok_core::register!(LaunchRegistry, L);
