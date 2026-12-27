// SPDX-License-Identifier: Apache-2.0

//! Task M4-K01 (S): the GEMV skeleton. Design closed 12-11 (m4a), split in three rows:
//!
//! - **M4-K01a** `gemv_into(.., exact = true, ..)`: the documented exact order (`super` module doc,
//!   host twin `order::gemv_row`). Recipe: one `#[cube(launch)]` kernel, comptime `fmt`, `group`,
//!   `nwarps` (= `konyok_quant::cuda_emu::mmvq_nwarps(t)`); cube dim `(32·nwarps, 1, 1)`, one cube per
//!   output `(ti, r)` (grid `rows × t`, split over x / y as `q:mod.rs::grid` does when > 65 535).
//!   Thread `tid` walks the row's 16-value units `u = tid, tid + 32·nwarps, ..`: `ld16` + `dc16`
//!   (block `b = r·nb + u / units_per_block`, `kb` = unit inside the block) → 16 values, then
//!   `acc = fma(w[e], x[ti, 16u + e], acc)` for `e = 0..16` in order. Shared `tmp[32·nwarps]`;
//!   `sync_cube`; threads `l < 32`: `v = tmp[l]; for wp in 1..nwarps { v += tmp[32·wp + l] }`
//!   (sequential, as the twin); xor butterfly in shared memory (NO plane ops: cube-cpu has none):
//!   five rounds `off = 16, 8, 4, 2, 1`, each `nv = s[l] + s[l ^ off]; sync; s[l] = nv; sync`
//!   (= `konyok_quant::act::xor_butterfly_sum`); thread 0 writes `out[ti·rows + r]`. Bit-equal to the
//!   twin on cube-cpu is the accept; speed is the fast mode's job. Q6 decided 12-11: no Q8_1 mode
//!   in the skeleton (GgmlCuda stays host emulation + the incumbent `q.rows` / `q.gemm_q8`
//!   until keep-or-kill says otherwise), so K05 is closed as not needed.
//! - **M4-K01b** `exact = false`: the fast order ← `q:kq_gemv_iq.rs:597–729` (`dsk_body`) with
//!   `dot16x`, `lane_dot` (`q:moe_cube.rs:233–290`), weights through `ld16` / `dc16`; launch
//!   shape from `super::shape` (K07; until K07, the `dsk` defaults of `q:kq_gemv_iq.rs:817–910`
//!   with no tuner). Accept `tests/sk_fast.rs -- gemv_fast` (within `rel 1e-4` of the f64 dot).
//! - **M4-K01c** [`gemv_id_into`]: the expert indirection of `q:moe_cube.rs:291–467` over a bank
//!   (`n_expert` weights of `rows × cols`, back to back) and `ids[t·k]` (i32 expert per (token,
//!   slot)): `out[t·k + j, rows]` = the plain GEMV of expert `ids[t·k + j]` on `x[t]`, same order
//!   as [`gemv_into`] for the same `exact`. Modes up + gate + SwiGLU / down + combine are NOT in
//!   the skeleton (decided 12-11): rules compose them from `ops.swiglu` / `q.sk_moe` launches;
//!   a fused mode comes back only through a keep-or-kill row. Accept `tests/sk_fast.rs -- gemv_id`
//!   (bit-equal to `gemv_into` per expert, exact mode).
//!

use super::Fmt;
use crate::for_each_fmt;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_core::{Error, Result};

/// One skeleton launch over a weight of `rows × cols` values in format `fmt` (`group`: the
/// affine group, else 0) and `t` activation rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkArgs {
    pub fmt: u32,
    pub group: u32,
    pub rows: u32,
    pub cols: u32,
    pub t: u32,
}

konyok_backend::with_cube! {
    use konyok_backend::cubecl;
    use cubecl::prelude::{ComptimeOption, *};
    use super::RAW;

    /// One output (`r` of slot `j`) per cube: the MMVQ order of `super::order::gemv_row` over
    /// `32·nwarps` virtual threads. Slot `j` is a token (plain) or a token's expert slot (`indirect`:
    /// `ti = j / slots`, the expert `ids[j]` starts at byte `ids[j] · per_expert` of `w`).
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_exact_kernel<F: Fmt>(
        w: &Tensor<i32>,
        tab: &Tensor<i32>,
        x: &Tensor<f32>,
        ids: &Tensor<i32>,
        out: &mut Tensor<f32>,
        rows: u32,
        cols: u32,
        slots: u32,
        per_expert: u32,
        #[comptime] indirect: bool,
        #[comptime] nwarps: usize,
    ) {
        let rows = rows as usize;
        let cols = cols as usize;
        let r = CUBE_POS_X as usize;
        let j = CUBE_POS_Y as usize;
        let mut ti = j;
        let mut base = 0usize;
        if comptime![indirect] {
            ti = j / slots as usize;
            base = ids[j] as usize * per_expert as usize;
        }
        let nthreads = comptime![32 * nwarps];
        let qk = comptime![F::QK];
        let upb = comptime![qk / 16];
        let bb = comptime![F::BB];
        let bpr = cols / qk;
        let units = cols / 16;
        let mut part = Shared::<[f32]>::new_slice(comptime![32 * nwarps]);
        let mut lane = Shared::<[f32]>::new_slice(comptime![64usize]);
        let mut vt = UNIT_POS_X as usize;
        while vt < nthreads {
            let mut acc = 0.0f32;
            let mut raw = Array::<u32>::new(RAW);
            let mut v = Array::<f32>::new(16usize);
            let mut u = vt;
            while u < units {
                let b = base + (r * bpr + u / upb) * bb;
                let kb = (u % upb) * 16;
                F::load(w, tab, b, kb, &mut raw, 0);
                F::decode(&raw, tab, 0, kb, &mut v);
                #[unroll]
                for e in 0..16usize {
                    acc = fma(v[e], x[ti * cols + u * 16 + e], acc);
                }
                u += nthreads;
            }
            part[vt] = acc;
            vt += CUBE_DIM_X as usize;
        }
        sync_cube();
        let mut i = UNIT_POS_X as usize;
        while i < 32 {
            let mut acc = part[i];
            #[unroll]
            for wp in 1..nwarps {
                acc += part[32 * wp + i];
            }
            lane[i] = acc;
            i += CUBE_DIM_X as usize;
        }
        sync_cube();
        #[unroll]
        for step in 0..5u32 {
            let off = comptime![16usize] >> step as usize;
            let src = (step % 2) as usize * 32;
            let dst = 32 - src;
            let mut i = UNIT_POS_X as usize;
            while i < 32 {
                lane[dst + i] = lane[src + i] + lane[src + (i ^ off)];
                i += CUBE_DIM_X as usize;
            }
            sync_cube();
        }
        if UNIT_POS_X == 0 {
            out[j * rows + r] = lane[32];
        }
    }
}

/// The schedule of the fast GEMV: `rows` rows per plane; `planes` row groups per cube, each served by
/// `splits` planes that share the steps of its rows; the grid table read from the cube's `staged`
/// copy; `flat`: every (row, step) pair in one stride, no activations shared between rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemvKnobs {
    pub rows: usize,
    pub planes: usize,
    pub splits: usize,
    pub staged: bool,
    pub flat: bool,
}

konyok_backend::with_cube! {
    use super::fmt::{Grid, U2, grid_entries};
    use super::rows::Rows;
    use crate::cube::kernels::F4;
    use crate::cube::kq_gemv_cube::{reduce_store, rows_init};

    /// [`Fmt::dot_unit`] into a variable: the kernels this template replaced returned one, and their
    /// pinned IR has it.
    #[cube]
    #[allow(unused_assignments)]
    fn dot_step<F: Fmt>(w: &Tensor<i32>, grid: &Grid<'_>, row: usize, u: usize, y: &Array<F4>) -> f32 {
        let mut sum = 0.0f32;
        sum = F::dot_unit(w, grid, row, u, y);
        sum
    }

    /// `out[row of R] = Σ_k w[r, k]·x[token, k]` in the fast order: a lane takes the steps
    /// `u, u + splits·PLANE_DIM, ..` of its rows, reads a step's activations once for all of them, and
    /// the lane sums meet by plane sums and, over the splits, in shared memory; the last partial round
    /// goes over (row, step) pairs, so the lanes share it. `pairs` and `words` are
    /// the format's grid table ([`Fmt::TAB`]) bound twice. Launched unchecked: `cols % F::QK == 0`,
    /// `planes·splits·PLANE_DIM` units per cube; rows past `rows` read the last row and write nothing.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_fast_kernel<F: Fmt, R: Rows>(
        w: &Tensor<i32>,
        x: &Tensor<F4>,
        pairs: &Tensor<U2>,
        words: &Tensor<i32>,
        ids: &Tensor<i32>,
        out: &mut Tensor<f32>,
        rows: u32,
        cols: u32,
        slots: u32,
        #[comptime] knobs: GemvKnobs,
    ) {
        let row_count = comptime![knobs.rows];
        let planes = comptime![knobs.planes];
        let splits = comptime![knobs.splits];
        let width = PLANE_DIM as usize;
        let lane = UNIT_POS_PLANE as usize;
        let plane = UNIT_POS as usize / width;
        let group = plane / splits;
        let split = plane % splits;
        let rows = rows as usize;
        let cols = cols as usize;
        let row_bytes = cols / comptime![F::QK] * comptime![F::BB];
        let token = CUBE_POS_Z as usize;
        let mut tile = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let mut start = 0usize;
        let mut output = token;
        R::place(ids, slots, rows, row_bytes, token, &mut tile, &mut start, &mut output);
        let by_pairs = comptime![F::ENTRY_WORDS == 2];
        let entries = comptime![grid_entries::<F>()];
        let mut pair_copy = Shared::<[U2]>::new_slice(comptime![if knobs.staged && by_pairs { entries } else { 1 }]);
        let mut word_copy = Shared::<[u32]>::new_slice(comptime![if knobs.staged && !by_pairs { entries } else { 1 }]);
        if comptime![knobs.staged] {
            let mut i = UNIT_POS as usize;
            let units = CUBE_DIM as usize;
            while i < entries {
                if comptime![by_pairs] {
                    pair_copy[i] = pairs[i];
                } else {
                    word_copy[i] = u32::reinterpret(words[i]);
                }
                i += units;
            }
            sync_cube();
        }
        let staged_words = if comptime![knobs.staged] {
            ComptimeOption::new_Some(&word_copy)
        } else {
            ComptimeOption::new_None()
        };
        let staged_pairs = if comptime![knobs.staged] {
            ComptimeOption::new_Some(&pair_copy)
        } else {
            ComptimeOption::new_None()
        };
        let grid = Grid::new(words, ComptimeOption::new_Some(pairs), staged_words, staged_pairs);
        let mut base = Array::<usize>::new(row_count);
        let mut sums = Array::<f32>::new(row_count);
        rows_init(&mut base, &mut sums, (tile * planes + group) * row_count, rows, row_bytes, start, row_count);
        let first = token * (cols / 4);
        let steps = cols / comptime![F::STEP];
        let mut y = Array::<F4>::new(comptime![F::STEP / 4]);
        let stride = splits * width;
        let mut full = steps - steps % stride;
        if comptime![knobs.flat] {
            full = 0;
        }
        let mut u = split * width + lane;
        while u < full {
            F::step_input(x, first, u, &mut y);
            #[unroll]
            for i in 0..row_count {
                sums[i] += dot_step::<F>(w, &grid, base[i], u, &y);
            }
            u += stride;
        }
        let rest = steps - full;
        let mut pair = split * width + lane;
        while pair < row_count * rest {
            let row = pair / rest;
            let u = full + pair % rest;
            F::step_input(x, first, u, &mut y);
            let sum = dot_step::<F>(w, &grid, base[row], u, &y);
            #[unroll]
            for i in 0..row_count {
                if i == row {
                    sums[i] += sum;
                }
            }
            pair += stride;
        }
        reduce_store(&sums, out, tile, group, split, output, rows, row_count, planes, splits);
    }
}

/// The exact GEMV launch shared by [`gemv_into`] and [`gemv_id_into`], on the [`Fmt`] type of `a`:
/// `slots` picks the expert path (expert `ids[j]` per slot, `slots` per token) and writes
/// `out[j·rows + r]`.
#[allow(clippy::too_many_arguments)]
fn launch_exact(
    a: &SkArgs,
    slots: Option<u32>,
    ids: &CubeTensor,
    w: &CubeTensor,
    tab: &CubeTensor,
    x: &CubeTensor,
    out: &CubeTensor,
) -> Result<()> {
    for_each_fmt!(a.fmt, a.group, F => launch_exact_as::<F>(a, slots, ids, w, tab, x, out))
        .unwrap_or_else(|| {
            Err(Error::InvalidInput(format!(
                "sk gemv: no format {} with group {}",
                a.fmt, a.group
            )))
        })
}

/// [`launch_exact`] of one format.
#[allow(clippy::too_many_arguments)]
fn launch_exact_as<F: Fmt>(
    a: &SkArgs,
    slots: Option<u32>,
    ids: &CubeTensor,
    w: &CubeTensor,
    tab: &CubeTensor,
    x: &CubeTensor,
    out: &CubeTensor,
) -> Result<()> {
    if a.rows == 0 || a.cols == 0 || a.t == 0 {
        return Ok(());
    }
    let nwarps = crate::cuda_emu::mmvq_nwarps(a.t as usize);
    let nw = u32::try_from(nwarps)
        .map_err(|_| Error::Internal("sk gemv: nwarps does not fit u32".to_string()))?;
    let expert_bytes = (a.rows as usize)
        .saturating_mul(a.cols as usize / F::QK)
        .saturating_mul(F::BB);
    let per_expert = match slots {
        Some(_) => u32::try_from(expert_bytes)
            .map_err(|_| Error::Internal("sk gemv: expert stride does not fit u32".to_string()))?,
        None => 0,
    };
    let jobs = a.t.saturating_mul(slots.unwrap_or(1));
    let client = out.client.clone();
    // SAFETY: cube `(r, j)` writes `out[j·rows + r]` for `j < jobs` and reads row `r` of the
    unsafe {
        gemv_exact_kernel::launch_unchecked::<F>(
            &client,
            CubeCount::Static(a.rows, jobs, 1),
            CubeDim::new_1d(32 * nw),
            w.clone().into_tensor_arg(),
            tab.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            ids.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            a.rows,
            a.cols,
            slots.unwrap_or(1),
            per_expert,
            slots.is_some(),
            nwarps,
        );
    }
    Ok(())
}

/// `out[t, rows] = x[t, cols] · wᵀ` in the exact order (`exact`) or the fast one; `w` = packed
/// words (+ 2), `tab` = `super::tab_of(fmt)` on the device.
pub fn gemv_into(
    a: &SkArgs,
    exact: bool,
    w: &CubeTensor,
    tab: &CubeTensor,
    x: &CubeTensor,
    out: &CubeTensor,
) -> Result<()> {
    if !exact {
        return Err(Error::not_yet("M4-K01b"));
    }
    launch_exact(a, None, w, w, tab, x, out)
}

/// M4-K01c: `out[t·k + j, rows]` = [`gemv_into`] of expert `ids[t·k + j]` of `bank` (`n_expert`
/// weights of `a.rows × a.cols` values, packed back to back, + 2 words) on `x[t]`.
///
#[allow(clippy::too_many_arguments)]
pub fn gemv_id_into(
    a: &SkArgs,
    n_expert: u32,
    k: u32,
    exact: bool,
    bank: &CubeTensor,
    tab: &CubeTensor,
    x: &CubeTensor,
    ids: &CubeTensor,
    out: &CubeTensor,
) -> Result<()> {
    let _ = n_expert;
    if !exact {
        return Err(Error::not_yet("M4-K01b"));
    }
    launch_exact(a, Some(k), ids, bank, tab, x, out)
}
