// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Launcher `ops.hc_collapse_lowrank`: the low-rank hyper-connection collapse of brick
//! `hc_collapse` (`konyok-bricks/src/bricks/hc_collapse.rs`) as one portable `#[cube]` launch.
//!
//! The gated form (`kind: lowrank`): `x a[T, L, E]` (L streams of E) and `mix a[T, M]` (the gate
//! is the first `L·E` values of a row, already through the sigmoid; `M` is `L·E + L` or `L·E`),
//! the weight `norm[L·E]` and `eps`; per stream `xn_s = x_s · (1 / sqrt(Σ x_s² / E + eps)) ·
//! norm_s`, then `out = (Σ_s xn_s · gate_s) · (1 / L)`. The lane form: `out = x[:, lane]`.
//!
//! `collapse_streams_kernel` runs one cube per row (token): every unit sums the squares of its
//! columns `unit, unit + units, …` of each stream, the cube adds the unit sums (with plane
//! operations: `plane_sum` per plane, then the plane sums in plane order, `PLANE_DIM` read at run
//! time, so wave32 and wave64 devices take the same source; without them: the unit sums in unit
//! order), and one unit per stream turns the total into the stream's scale. The output pass adds
//! the streams of a column in stream order, `((x · scale) · norm) · gate` each, then scales by
//! `1 / L`: the brick's order term for term, so only the sums of squares differ from
//! `Brick::eval`, by their summation order. `copy_lane_kernel` copies one stream per row.
//!
//! Args `a` (u32 each; `f32` as `f32::to_bits`): `[tokens, streams, n, mix, eps, lane]`, `lane`
//! = the copied stream + 1, 0 for the gated form. Bufs: `[x, mix, norm, out]` (gated), `[x, out]`
//! (lane). `out` is written in place.

use konyok_backend::cubecl;
use konyok_kernel::launch::prelude::*;

/// The `#[cube]` kernels (`if comptime { .. }` stays nested: the expansion keeps that branch apart).
#[allow(clippy::collapsible_if, clippy::manual_div_ceil)]
mod kernel {
    use super::cubecl;
    use cubecl::prelude::*;

    /// The gated collapse, one cube of `units` units per row of `x` (`tokens` rows of `streams ·
    /// n`); `mix` rows are `mix_width` wide, `out` rows `n`. `plane`: add the unit sums with
    /// `plane_sum` (the device has plane operations).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn collapse_streams_kernel(
        x: &Tensor<f32>,
        mix: &Tensor<f32>,
        norm: &Tensor<f32>,
        out: &mut Tensor<f32>,
        #[comptime] streams: usize,
        width: u32,
        mix_width: u32,
        share: f32,
        eps: f32,
        tokens: u32,
        #[comptime] units: usize,
        #[comptime] plane: bool,
    ) {
        if CUBE_POS >= tokens as usize {
            terminate!();
        }
        let token = CUBE_POS;
        let unit = UNIT_POS as usize;
        let n = width as usize;
        let mut partial = Shared::new_slice(comptime!(streams * units));
        let mut scale = Shared::new_slice(streams);
        #[unroll]
        for stream in 0..streams {
            let base = (token * streams + stream) * n;
            let mut sum = f32::new(0.0_f32);
            let mut col = unit;
            while col < n {
                let value = x[base + col];
                sum += value * value;
                col += units;
            }
            if plane {
                let sum = plane_sum(sum);
                if UNIT_POS_PLANE == 0 {
                    partial[stream * units + unit / PLANE_DIM as usize] = sum;
                }
            } else {
                partial[stream * units + unit] = sum;
            }
        }
        sync_cube();
        let mut stream = unit;
        while stream < streams {
            let mut total = f32::new(0.0_f32);
            if plane {
                let planes = (CUBE_DIM + PLANE_DIM - 1) / PLANE_DIM;
                for part in 0..planes as usize {
                    total += partial[stream * units + part];
                }
            } else {
                for part in 0..units {
                    total += partial[stream * units + part];
                }
            }
            scale[stream] = f32::new(1.0_f32) / (total / width as f32 + eps).sqrt();
            stream += units;
        }
        sync_cube();
        let row = token * mix_width as usize;
        let mut col = unit;
        while col < n {
            let mut sum = f32::new(0.0_f32);
            #[unroll]
            for stream in 0..streams {
                let value = x[(token * streams + stream) * n + col] * scale[stream];
                sum += value * norm[stream * n + col] * mix[row + stream * n + col];
            }
            out[token * n + col] = sum * share;
            col += units;
        }
    }

    /// The lane form: row `token` of `out` is stream `lane` of row `token` of `x`.
    #[cube(launch)]
    pub fn copy_lane_kernel(
        x: &Tensor<f32>,
        out: &mut Tensor<f32>,
        width: u32,
        streams: u32,
        lane: u32,
        tokens: u32,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= tokens as usize {
            terminate!();
        }
        let token = CUBE_POS;
        let n = width as usize;
        let base = (token * streams as usize + lane as usize) * n;
        let mut col = UNIT_POS as usize;
        while col < n {
            out[token * n + col] = x[base + col];
            col += units;
        }
    }
}

/// `ops.hc_collapse_lowrank`.
#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        "ops.hc_collapse_lowrank"
    }
}

/// The checked args: `(tokens, streams, n, mix, eps, lane)` (`lane` 0: the gated form).
fn unpack(a: &[u32]) -> Option<(usize, usize, usize, usize, f32, usize)> {
    let &[tokens, streams, n, mix, eps, lane] = a else {
        return None;
    };
    let (streams, n, mix, lane) = (streams as usize, n as usize, mix as usize, lane as usize);
    let gate = streams.checked_mul(n)?;
    let mix_ok = lane > 0 || mix == gate || mix == gate + streams;
    (streams > 0 && n > 0 && lane <= streams && mix_ok).then_some((
        tokens as usize,
        streams,
        n,
        mix,
        f32::from_bits(eps),
        lane,
    ))
}

/// Whether the unit sums are added with plane operations on `client`'s device.
fn plane_ops(client: &cubecl::client::Client) -> bool {
    let props = client.properties();
    props.features.plane.contains(cubecl::features::Plane::Ops) && props.hardware.plane_size_min > 0
}

impl Launcher for L {
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let (tokens, streams, n, mix, _, lane) = unpack(a)?;
        let grid = konyok_backend::padded_grid(tokens);
        let row = 4 * tokens as u64;
        let stream_bytes = row * (streams * n) as u64;
        let out_bytes = row * n as u64;
        let (name, sizes) = if lane == 0 {
            (
                "collapse_streams_kernel",
                vec![
                    stream_bytes,
                    row * mix as u64,
                    4 * (streams * n) as u64,
                    out_bytes,
                ],
            )
        } else {
            ("copy_lane_kernel", vec![stream_bytes, out_bytes])
        };
        Some(vec![Disp {
            name: name.to_string(),
            grid: [grid.0, grid.1, grid.2],
            sizes,
            info: Vec::new(),
        }])
    }

    fn launch(&self, _context: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let (tokens, streams, n, mix, eps, lane) = unpack(a).ok_or_else(|| {
            Error::InvalidInput(format!(
                "ops.hc_collapse_lowrank: a = {a:?}, want [tokens, streams, n, mix, eps, lane]"
            ))
        })?;
        let _scope = konyok_backend::ltrace::scope("ops.hc_collapse_lowrank", a);
        if tokens == 0 {
            return Ok(());
        }
        let first = bufs.first().ok_or_else(|| {
            Error::InvalidInput("ops.hc_collapse_lowrank: no buffers".to_string())
        })?;
        let client = first.client.clone();
        let units = crate::cube::launch_units(&client, crate::cube::rms_norm_threads(n, tokens));
        let count = konyok_backend::cube_count(tokens);
        let dim = cubecl::CubeDim::new_1d(units as u32);
        match (lane, bufs) {
            (0, [x, mixed, norm, out]) => kernel::collapse_streams_kernel::launch(
                &client,
                count,
                dim,
                x.clone().into_tensor_arg(),
                mixed.clone().into_tensor_arg(),
                norm.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                streams,
                n as u32,
                mix as u32,
                1.0 / streams as f32,
                eps,
                tokens as u32,
                units,
                plane_ops(&client),
            ),
            (1.., [x, out]) => kernel::copy_lane_kernel::launch(
                &client,
                count,
                dim,
                x.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                n as u32,
                streams as u32,
                (lane - 1) as u32,
                tokens as u32,
                units,
            ),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "ops.hc_collapse_lowrank: {} bufs for lane {lane}, want [x, mix, norm, out] \
                     (lane 0) or [x, out]",
                    bufs.len()
                )));
            }
        }
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, L);
