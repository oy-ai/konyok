// SPDX-License-Identifier: Apache-2.0

//! Task M4-K13 (H), template T-L: launcher `q.sk_moe` (konyok-m4 §3.2 / §9).
//!
//! Wraps `konyok_quant::sk::moe_aux::{moe_route, moe_map, moe_swiglu, moe_combine}` (konyok M4-K04, moved from `moe_cube.rs` 4c1df10 lines 546–831).
//! `describe` = that wrapper's applicability checks and launch shape (grid, cube dim, the bytes
//! of every binding) over [`DevCaps`] (never `client.properties()`) and the same env statics, with
//! no device; a branch no fixture exercises answers `None`. `launch` unpacks `a` and `bufs` and
//! calls the wrapper's `_into` form (made by M4-K01..K03 (`konyok-quant/src/sk/{gemv,gemm_x,gemm_cmma}.rs`)); nothing is allocated, outputs are the
//! trailing `bufs`, written in place.
//!
//! Args `a` (u32 each; `usize` as u32, `bool` as 0 / 1, `f32` as `f32::to_bits`, arrays element
//! by element): [op (0 route, 1 map, 2 swiglu, 3 combine), then that kernel's scalars in signature order].
//! Bufs: that kernel's tensors in signature order, outputs last.
//!

use konyok_kernel::launch::prelude::*;

use crate::sk::moe_aux::{moe_combine, moe_map, moe_route, moe_swiglu};

/// The route args `[op, tokens, e, k, norm, scale]` as the three shape numbers, or `None` when
/// the shape is one the kernel does not run (the applicability checks of `moe_cube.rs::route`).
fn route_shape(a: &[u32]) -> Option<(u32, u32, u32)> {
    if a.len() != 6 || a[1] == 0 || a[2] == 0 || a[3] == 0 || a[3] > a[2] || a[4] > 1 {
        return None;
    }
    Some((a[1], a[2], a[3]))
}

/// `q.sk_moe`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "q.sk_moe"
    }
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        match *a.first()? {
            0 => {
                let (tokens, e, k) = route_shape(a)?;
                let units = e.next_power_of_two().clamp(32, 256);
                if k > units {
                    return None;
                }
                Some(vec![Disp {
                    name: "moe_route".into(),
                    grid: [tokens, 1, 1],
                    sizes: vec![
                        (tokens * e * 4) as u64,
                        (tokens * k * 4) as u64,
                        (tokens * k * 4) as u64,
                    ],
                    info: Vec::new(),
                }])
            }
            1 => {
                if a.len() != 4 || a[2] == 0 || a[3] == 0 {
                    return None;
                }
                let (nz, e) = (a[1], a[2]);
                Some(vec![Disp {
                    name: "moe_map".into(),
                    grid: [e, 1, 1],
                    sizes: vec![
                        (nz * 4) as u64,
                        (nz * 4) as u64,
                        (nz * 4) as u64,
                        (3 * e * 4) as u64,
                    ],
                    info: Vec::new(),
                }])
            }
            2 => {
                if a.len() != 2 || a[1] == 0 {
                    return None;
                }
                let n = a[1];
                Some(vec![Disp {
                    name: "moe_swiglu".into(),
                    grid: [n.div_ceil(256), 1, 1],
                    sizes: vec![(n * 4) as u64, (n * 4) as u64, (n * 4) as u64],
                    info: Vec::new(),
                }])
            }
            3 => {
                if a.len() != 6 || a[1] == 0 || a[2] == 0 || a[3] == 0 || a[4] > 1 || a[5] > 1 {
                    return None;
                }
                let (t, k, e) = (a[1], a[2], a[3]);
                Some(vec![Disp {
                    name: "moe_combine".into(),
                    grid: [e.div_ceil(256), t, 1],
                    sizes: vec![
                        (t * k * e * 4) as u64,
                        (t * k * 4) as u64,
                        (t * k * 4) as u64,
                        (t * e * 4) as u64,
                        (t * 4) as u64,
                        (t * e * 4) as u64,
                    ],
                    info: Vec::new(),
                }])
            }
            _ => None,
        }
    }

    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        match a.first().copied() {
            Some(0) => {
                let Some((tokens, e, k)) = route_shape(a) else {
                    return Err(Error::InvalidInput("q.sk_moe route: args".into()));
                };
                if bufs.len() != 3 {
                    return Err(Error::InvalidInput("q.sk_moe route: bufs".into()));
                }
                let units = e.next_power_of_two().clamp(32, 256);
                if k > units {
                    return Err(Error::InvalidInput(format!("moe route: top {k} of {e}")));
                }
                let per = e.div_ceil(units);
                let scale = f32::from_bits(a[5]);
                let scaled = u32::from(scale != 0.0 && scale != 1.0);
                // SAFETY: cube t reads the logits row t (e values) and writes ids / wts
                unsafe {
                    moe_route::launch_unchecked(
                        cx.client,
                        CubeCount::Static(tokens, 1, 1),
                        CubeDim::new_1d(units),
                        bufs[0].clone().into_tensor_arg(),
                        bufs[1].clone().into_tensor_arg(),
                        bufs[2].clone().into_tensor_arg(),
                        e,
                        k,
                        a[4],
                        scaled,
                        scale,
                        units as usize,
                        per as usize,
                    );
                }
                Ok(())
            }
            Some(1) => {
                if a.len() != 4 || a[2] == 0 || a[3] == 0 || bufs.len() != 4 {
                    return Err(Error::InvalidInput("q.sk_moe map: args or bufs".into()));
                }
                let (nz, e, k) = (a[1], a[2], a[3]);
                // SAFETY: cube e reads ids[0..nz] and writes tab[3e..3e+3] and, for each z with
                unsafe {
                    moe_map::launch_unchecked(
                        cx.client,
                        CubeCount::Static(e, 1, 1),
                        CubeDim::new_1d(256),
                        bufs[0].clone().into_tensor_arg(),
                        bufs[1].clone().into_tensor_arg(),
                        bufs[2].clone().into_tensor_arg(),
                        bufs[3].clone().into_tensor_arg(),
                        nz,
                        k,
                        256usize,
                    );
                }
                Ok(())
            }
            Some(2) => {
                if a.len() != 2 || a[1] == 0 || bufs.len() != 3 {
                    return Err(Error::InvalidInput("q.sk_moe swiglu: args or bufs".into()));
                }
                let n = a[1];
                // SAFETY: unit i < n reads g[i], u[i] and writes out[i] (all n floats).
                unsafe {
                    moe_swiglu::launch_unchecked(
                        cx.client,
                        CubeCount::Static(n.div_ceil(256), 1, 1),
                        CubeDim::new_1d(256),
                        bufs[0].clone().into_tensor_arg(),
                        bufs[1].clone().into_tensor_arg(),
                        bufs[2].clone().into_tensor_arg(),
                        n,
                    );
                }
                Ok(())
            }
            Some(3) => {
                if a.len() != 6
                    || a[1] == 0
                    || a[2] == 0
                    || a[3] == 0
                    || a[4] > 1
                    || a[5] > 1
                    || bufs.len() != 6
                {
                    return Err(Error::InvalidInput("q.sk_moe combine: args or bufs".into()));
                }
                let (t, k, e) = (a[1], a[2], a[3]);
                // SAFETY: cube (X, t) unit i < e reads y rows inv[t·k + s] (< t·k) or t·k + s,
                unsafe {
                    moe_combine::launch_unchecked(
                        cx.client,
                        CubeCount::Static(e.div_ceil(256), t, 1),
                        CubeDim::new_1d(256),
                        bufs[0].clone().into_tensor_arg(),
                        bufs[1].clone().into_tensor_arg(),
                        bufs[2].clone().into_tensor_arg(),
                        bufs[3].clone().into_tensor_arg(),
                        bufs[4].clone().into_tensor_arg(),
                        bufs[5].clone().into_tensor_arg(),
                        e,
                        k,
                        a[4] == 1,
                        a[5] == 1,
                    );
                }
                Ok(())
            }
            _ => Err(Error::InvalidInput(format!(
                "q.sk_moe: unknown op {:?}",
                a.first()
            ))),
        }
    }
}

konyok_core::register!(LaunchRegistry, L);
