// SPDX-License-Identifier: Apache-2.0

//! Task M4-K04b (H): the kernels `moe_map`, `moe_swiglu`, `moe_combine` moved verbatim (doc comments,
//! `#[cube(launch_unchecked)]`, `#[allow(..)]` and bodies) from `crates/konyok-quant/src/cube/moe_cube.rs`
//! lines 698–828 at `4c1df10` (`git show 4c1df10:crates/konyok-quant/src/cube/moe_cube.rs | sed -n '698,828p'`),
//! replacing the empty stubs below. Same signatures; nothing else changes. `moe_tiles` (line 830+)
//! is NOT part of this row. If a body names a helper that does not exist in this file's scope,
//! import it from the old module (`crate::cube::kernels::..`) or report it.
//!

use cubecl::prelude::*;
use konyok_backend::cubecl;

/// Expert grouping (see the module docs): cube e (of `units` threads, a power of two) counts the
/// slot rows routed to experts below e and to e, then writes e's rows in z order:
/// `tab[3e..3e+3] = (e, start, count)`, `xrows[p] = z / k`, `inv[z] = p`.
#[cube(launch_unchecked)]
#[allow(unused_variables)]
pub fn moe_map(
    ids: &Tensor<i32>,
    xrows: &mut Tensor<i32>,
    inv: &mut Tensor<i32>,
    tab: &mut Tensor<i32>,
    nz: u32,
    k: u32,
    #[comptime] units: usize,
) {
    let e = CUBE_POS as i32;
    let tid = UNIT_POS as usize;
    let nz = nz as usize;
    let per = nz.div_ceil(units);
    let mut z0 = tid * per;
    if z0 > nz {
        z0 = nz;
    }
    let mut z1 = z0 + per;
    if z1 > nz {
        z1 = nz;
    }
    let mut less = 0u32;
    let mut eq = 0u32;
    for z in z0..z1 {
        let v = ids[z];
        if v < e {
            less += 1;
        }
        if v == e {
            eq += 1;
        }
    }
    let mut sl = Shared::<[u32]>::new_slice(units);
    let mut se = Shared::<[u32]>::new_slice(units);
    sl[tid] = less;
    se[tid] = eq;
    sync_cube();
    #[unroll]
    for lv in 0..comptime![units.trailing_zeros() as usize] {
        let off = comptime![1usize << lv];
        let mut a = se[tid];
        if tid >= off {
            a += se[tid - off];
        }
        let mut b = 0u32;
        if tid.is_multiple_of(2 * off) && tid + off < units {
            b = sl[tid + off];
        }
        sync_cube();
        se[tid] = a;
        let c = sl[tid] + b;
        sl[tid] = c;
        sync_cube();
    }
    let start = sl[0];
    let cnt = se[units - 1];
    let before = se[tid] - eq;
    if tid == 0 {
        let b = 3 * e as usize;
        tab[b] = e;
        tab[b + 1] = start as i32;
        tab[b + 2] = cnt as i32;
    }
    let mut p = (start + before) as usize;
    for z in z0..z1 {
        if ids[z] == e {
            xrows[p] = (z / k as usize) as i32;
            inv[z] = p as i32;
            p += 1;
        }
    }
}

/// `out[i] = silu(g[i])·u[i]` (`n` values).
#[cube(launch_unchecked)]
#[allow(unused_variables)]
pub fn moe_swiglu(g: &Tensor<f32>, u: &Tensor<f32>, out: &mut Tensor<f32>, n: u32) {
    let i =
        (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize * CUBE_DIM as usize + UNIT_POS as usize;
    if i < n as usize {
        let gv = g[i];
        out[i] = gv / (1.0f32 + (-gv).exp()) * u[i];
    }
}

/// `out[t·E + i] = Σ_s w[t·k + s]·y[row(t, s)·E + i] (+ sigmoid(g[t])·sh[t·E + i])`, `row(t, s)`
/// = `inv[t·k + s]` (`gathered`) or `t·k + s`; the slots summed in order, then the shared expert
/// added. Grid: (⌈E / units⌉, T).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_variables)]
pub fn moe_combine(
    y: &Tensor<f32>,
    inv: &Tensor<i32>,
    w: &Tensor<f32>,
    sh: &Tensor<f32>,
    g: &Tensor<f32>,
    out: &mut Tensor<f32>,
    width: u32,
    k: u32,
    #[comptime] gathered: bool,
    #[comptime] shared: bool,
) {
    let t = CUBE_POS_Y as usize;
    let i = CUBE_POS_X as usize * CUBE_DIM as usize + UNIT_POS as usize;
    let ew = width as usize;
    let kk = k as usize;
    if i < ew {
        let mut acc = 0.0f32;
        for s in 0..kk {
            let z = t * kk + s;
            let mut row = z;
            if comptime![gathered] {
                row = inv[z] as usize;
            }
            let v = y[row * ew + i] * w[z];
            if s == 0 {
                acc = v;
            } else {
                acc += v;
            }
        }
        if comptime![shared] {
            let gs = 1.0f32 / (1.0f32 + (-g[t]).exp());
            acc += sh[t * ew + i] * gs;
        }
        out[t * ew + i] = acc;
    }
}
