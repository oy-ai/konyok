// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Launchers `ops.ngram_gate` and `ops.ngram_conv`: brick `ngram_gate` of kind `conv` (the
//! per-layer embedding gate of qwen4exp; reference `konyok-bricks/src/bricks/ngram_gate_conv.rs`,
//! Metal twin `q_ple_gate` + `q_ple_conv`) as two portable `#[cube]` kernels, one source for every
//! CubeCL device.
//!
//! `ops.ngram_gate`: args `[rows, streams, width, eps]` (`eps` as `f32::to_bits`), bufs
//! `[x, e, nk, nq, nc, gated, normed]` with `x [rows, streams·width]`, `e [rows, (streams + 1)·width]`
//! (the key of every stream, then one value row), `nk`, `nq`, `nc [streams·width]`; outputs
//! `gated`, `normed [rows, streams·width]`. One cube per (row, stream): the key and the stream
//! RMS-normalised and weighted, their dot over `sqrt(width)` gives the gate
//! `g = sigmoid(sign(d)·sqrt(max(|d|, 1e-6)))`, `gated = value·g`, `normed = rms(gated)·nc`.
//!
//! `ops.ngram_conv`: args `[rows, channels, taps, dilation]`, bufs `[x, normed, conv, history, y]`
//! with `conv [channels, taps]` and `history` the `(taps − 1)·dilation` normalised rows before the
//! call (`[rows, channels]` each, oldest first); outputs `history` and `y` (it holds `gated` on
//! entry). One unit per channel, the rows in order: `y = x + (gated + silu(acc))` with
//! `acc = Σ_tap conv[c][tap] · normed[row − (taps − 1 − tap)·dilation][c]` (rows before the call
//! from `history`), then `history` = the last `(taps − 1)·dilation` rows of `[history | normed]`.
//! The rows of one sequence: a rule launches it once per sequence, on that sequence's history.
//!
//! Numerics: every sum has a fixed order on every runtime. A reduction over `width` is
//! `threads` partial sums (columns `p, p + threads, ..`), added in order by every unit; a cube
//! with fewer units than `threads` (the CubeCL CPU runtime) runs the partials in turn, so the
//! bits do not depend on the cube size or the plane width (no plane ops). The tap sum runs from
//! the oldest tap to the newest, as the reference.

use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::devcaps::DevCaps;
use konyok_backend::ltrace::Disp;
use konyok_core::{Error, Plugin, Result};
use konyok_kernel::launch::{LaunchCx, LaunchRegistry, Launcher};

/// The `#[cube]` kernels of both launchers.
mod kernel {
    use konyok_backend::cubecl;
    use konyok_backend::cubecl::prelude::*;

    /// `1 / (1 + exp(−v))`, the reference's sigmoid.
    #[cube]
    fn sigmoid(value: f32) -> f32 {
        f32::new(1.0_f32) / (f32::new(1.0_f32) + (-value).exp())
    }

    /// One cube per (row, stream) of `ops.ngram_gate` (module doc). `count` = `width` as `f32`,
    /// `root` = its square root (host-rounded, as the reference).
    #[cube(launch)]
    pub fn ngram_gate_kernel(
        x: &Tensor<f32>,
        embed: &Tensor<f32>,
        norm_key: &Tensor<f32>,
        norm_query: &Tensor<f32>,
        norm_conv: &Tensor<f32>,
        gated: &mut Tensor<f32>,
        normed: &mut Tensor<f32>,
        streams: u32,
        width: u32,
        count: f32,
        root: f32,
        eps: f32,
        cubes: u32,
        #[comptime] threads: usize,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let lanes = streams as usize;
        let size = width as usize;
        let channels = lanes * size;
        let row = CUBE_POS / lanes;
        let lane = (CUBE_POS % lanes) * size;
        let stream_base = row * channels + lane;
        let key_base = row * (channels + size) + lane;
        let value_base = row * (channels + size) + channels;
        let one = f32::new(1.0_f32);
        let zero = f32::new(0.0_f32);
        let mut first = Shared::new_slice(threads);
        let mut second = Shared::new_slice(threads);
        let mut slot = UNIT_POS as usize;
        while slot < threads {
            let mut key_sum = zero;
            let mut stream_sum = zero;
            let mut col = slot;
            while col < size {
                let key = embed[key_base + col];
                key_sum += key * key;
                let stream = x[stream_base + col];
                stream_sum += stream * stream;
                col += threads;
            }
            first[slot] = key_sum;
            second[slot] = stream_sum;
            slot += units;
        }
        sync_cube();
        let mut key_total = zero;
        let mut stream_total = zero;
        #[unroll]
        for part in 0..threads {
            key_total += first[part];
            stream_total += second[part];
        }
        let key_scale = one / (key_total / count + eps).sqrt();
        let stream_scale = one / (stream_total / count + eps).sqrt();
        sync_cube();
        let mut slot = UNIT_POS as usize;
        while slot < threads {
            let mut dot = zero;
            let mut col = slot;
            while col < size {
                let key = (embed[key_base + col] * key_scale) * norm_key[lane + col];
                let query = (x[stream_base + col] * stream_scale) * norm_query[lane + col];
                dot += key * query;
                col += threads;
            }
            first[slot] = dot;
            slot += units;
        }
        sync_cube();
        let mut dot_total = zero;
        #[unroll]
        for part in 0..threads {
            dot_total += first[part];
        }
        let score = dot_total / root;
        let mut sign = zero;
        let mut magnitude = score;
        if score > zero {
            sign = one;
        }
        if score < zero {
            sign = -one;
            magnitude = -score;
        }
        if magnitude < f32::new(1e-6_f32) {
            magnitude = f32::new(1e-6_f32);
        }
        let gate = sigmoid(sign * magnitude.sqrt());
        let mut slot = UNIT_POS as usize;
        while slot < threads {
            let mut value_sum = zero;
            let mut col = slot;
            while col < size {
                let value = embed[value_base + col] * gate;
                value_sum += value * value;
                col += threads;
            }
            second[slot] = value_sum;
            slot += units;
        }
        sync_cube();
        let mut value_total = zero;
        #[unroll]
        for part in 0..threads {
            value_total += second[part];
        }
        let value_scale = one / (value_total / count + eps).sqrt();
        let mut col = UNIT_POS as usize;
        while col < size {
            let value = embed[value_base + col] * gate;
            gated[stream_base + col] = value;
            normed[stream_base + col] = (value * value_scale) * norm_conv[lane + col];
            col += units;
        }
    }

    /// One unit per channel of `ops.ngram_conv` (module doc), `units` units per cube.
    #[cube(launch)]
    pub fn ngram_conv_kernel(
        x: &Tensor<f32>,
        normed: &Tensor<f32>,
        conv: &Tensor<f32>,
        history: &mut Tensor<f32>,
        y: &mut Tensor<f32>,
        rows: u32,
        channels: u32,
        taps: u32,
        dilation: u32,
        cubes: u32,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= cubes as usize {
            terminate!();
        }
        let channel = CUBE_POS * units + UNIT_POS as usize;
        let width = channels as usize;
        if channel >= width {
            terminate!();
        }
        let count = rows as usize;
        let span = taps as usize;
        let step = dilation as usize;
        let depth = (span - 1) * step;
        let mut row = 0usize;
        while row < count {
            let mut total = f32::new(0.0_f32);
            let mut tap = 0usize;
            while tap < span {
                let back = (span - 1 - tap) * step;
                let value = if row >= back {
                    normed[(row - back) * width + channel]
                } else {
                    history[(depth + row - back) * width + channel]
                };
                total += value * conv[channel * span + tap];
                tap += 1;
            }
            let at = row * width + channel;
            y[at] = x[at] + (y[at] + total * sigmoid(total));
            row += 1;
        }
        let mut slot = 0usize;
        while slot < depth {
            let source = count + slot;
            if source < depth {
                history[slot * width + channel] = history[source * width + channel];
            } else {
                history[slot * width + channel] = normed[(source - depth) * width + channel];
            }
            slot += 1;
        }
    }
}

/// The partial sums of a reduction over `width` (`ops.ngram_gate`): 256, or the next power of two
/// of a narrower row.
fn gate_threads(width: usize) -> usize {
    width.next_power_of_two().clamp(1, 256)
}

/// The units per cube of `ops.ngram_conv` on a device whose cubes take `max` units.
fn conv_units(max: usize) -> usize {
    crate::cube::fit_units(256, max)
}

/// Each buffer of `bufs` holds at least the elements `want` names, in order.
fn check_sizes(id: &str, bufs: &[CubeTensor], want: &[(&str, usize)]) -> Result<()> {
    for (buf, (name, need)) in bufs.iter().zip(want) {
        let have = buf.meta.shape().num_elements();
        if have < *need {
            return Err(Error::InvalidInput(format!(
                "{id}: buf {name} has {have} elements, the args need {need}"
            )));
        }
    }
    Ok(())
}

/// `ops.ngram_gate`.
#[derive(Debug)]
pub(crate) struct Gate;

impl Plugin for Gate {
    fn id(&self) -> &'static str {
        "ops.ngram_gate"
    }
}

impl Launcher for Gate {
    /// One `ngram_gate_kernel` dispatch over `rows · streams` cubes (padded grid), the seven f32
    /// bindings in order; none for zero rows.
    fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        let [rows, streams, width, _eps] = <[u32; 4]>::try_from(a).ok()?;
        let (rows, streams, width) = (u64::from(rows), u64::from(streams), u64::from(width));
        if streams == 0 || width == 0 {
            return None;
        }
        if rows == 0 {
            return Some(Vec::new());
        }
        let channels = streams * width;
        let grid = konyok_backend::padded_grid((rows * streams) as usize);
        let act = 4 * rows * channels;
        Some(vec![Disp {
            name: "ngram_gate_kernel".to_string(),
            grid: [grid.0, grid.1, grid.2],
            sizes: vec![
                act,
                4 * rows * (channels + width),
                4 * channels,
                4 * channels,
                4 * channels,
                act,
                act,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, launch: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let (
            Ok([rows, streams, width, eps]),
            [x, embed, norm_key, norm_query, norm_conv, gated, normed],
        ) = (<[u32; 4]>::try_from(a), bufs)
        else {
            return Err(Error::InvalidInput(format!(
                "ops.ngram_gate: want args [rows, streams, width, eps] and bufs [x, e, nk, nq, nc, \
                 gated, normed], got {} and {}",
                a.len(),
                bufs.len()
            )));
        };
        let (rows, streams, width) = (rows as usize, streams as usize, width as usize);
        if streams == 0 || width == 0 {
            return Err(Error::InvalidInput(format!(
                "ops.ngram_gate: streams {streams}, width {width}"
            )));
        }
        let channels = streams * width;
        check_sizes(
            "ops.ngram_gate",
            bufs,
            &[
                ("x", rows * channels),
                ("e", rows * (channels + width)),
                ("nk", channels),
                ("nq", channels),
                ("nc", channels),
                ("gated", rows * channels),
                ("normed", rows * channels),
            ],
        )?;
        let _scope = konyok_backend::ltrace::scope("ops.ngram_gate", a);
        if rows == 0 {
            return Ok(());
        }
        let threads = gate_threads(width);
        let units = crate::cube::fit_units(threads, launch.caps.units() as usize);
        let cubes = rows * streams;
        kernel::ngram_gate_kernel::launch(
            &x.client.clone(),
            konyok_backend::cube_count(cubes),
            konyok_backend::cubecl::CubeDim::new_1d(units as u32),
            x.clone().into_tensor_arg(),
            embed.clone().into_tensor_arg(),
            norm_key.clone().into_tensor_arg(),
            norm_query.clone().into_tensor_arg(),
            norm_conv.clone().into_tensor_arg(),
            gated.clone().into_tensor_arg(),
            normed.clone().into_tensor_arg(),
            streams as u32,
            width as u32,
            width as f32,
            (width as f32).sqrt(),
            f32::from_bits(eps),
            cubes as u32,
            threads,
            units,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, Gate);

/// `ops.ngram_conv`.
#[derive(Debug)]
pub(crate) struct Conv;

impl Plugin for Conv {
    fn id(&self) -> &'static str {
        "ops.ngram_conv"
    }
}

impl Launcher for Conv {
    /// One `ngram_conv_kernel` dispatch, a unit per channel ([`conv_units`] per cube, padded
    /// grid), the five f32 bindings in order; none for zero rows.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let [rows, channels, taps, dilation] = <[u32; 4]>::try_from(a).ok()?;
        let (rows, channels, taps, dilation) = (
            u64::from(rows),
            u64::from(channels),
            u64::from(taps),
            u64::from(dilation),
        );
        if channels == 0 || taps == 0 || dilation == 0 {
            return None;
        }
        if rows == 0 {
            return Some(Vec::new());
        }
        let units = conv_units(caps.units() as usize) as u64;
        let grid = konyok_backend::padded_grid(channels.div_ceil(units) as usize);
        let act = 4 * rows * channels;
        Some(vec![Disp {
            name: "ngram_conv_kernel".to_string(),
            grid: [grid.0, grid.1, grid.2],
            sizes: vec![
                act,
                act,
                4 * channels * taps,
                4 * (taps - 1) * dilation * channels,
                act,
            ],
            info: Vec::new(),
        }])
    }

    fn launch(&self, launch: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let (Ok([rows, channels, taps, dilation]), [x, normed, conv, history, y]) =
            (<[u32; 4]>::try_from(a), bufs)
        else {
            return Err(Error::InvalidInput(format!(
                "ops.ngram_conv: want args [rows, channels, taps, dilation] and bufs [x, normed, \
                 conv, history, y], got {} and {}",
                a.len(),
                bufs.len()
            )));
        };
        let (rows, channels, taps, dilation) = (
            rows as usize,
            channels as usize,
            taps as usize,
            dilation as usize,
        );
        if channels == 0 || taps == 0 || dilation == 0 {
            return Err(Error::InvalidInput(format!(
                "ops.ngram_conv: channels {channels}, taps {taps}, dilation {dilation}"
            )));
        }
        check_sizes(
            "ops.ngram_conv",
            bufs,
            &[
                ("x", rows * channels),
                ("normed", rows * channels),
                ("conv", channels * taps),
                ("history", (taps - 1) * dilation * channels),
                ("y", rows * channels),
            ],
        )?;
        let _scope = konyok_backend::ltrace::scope("ops.ngram_conv", a);
        if rows == 0 {
            return Ok(());
        }
        let units = conv_units(launch.caps.units() as usize);
        let cubes = channels.div_ceil(units);
        kernel::ngram_conv_kernel::launch(
            &x.client.clone(),
            konyok_backend::cube_count(cubes),
            konyok_backend::cubecl::CubeDim::new_1d(units as u32),
            x.clone().into_tensor_arg(),
            normed.clone().into_tensor_arg(),
            conv.clone().into_tensor_arg(),
            history.clone().into_tensor_arg(),
            y.clone().into_tensor_arg(),
            rows as u32,
            channels as u32,
            taps as u32,
            dilation as u32,
            cubes as u32,
            units,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, Conv);
