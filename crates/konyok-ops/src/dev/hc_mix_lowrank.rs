// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Launcher `ops.hc_mix_lowrank`: the low-rank hyper-connection mix of brick `hc_mix`
//! (`kind: lowrank`, `konyok-bricks/src/bricks/hc_mix_lowrank.rs`) on a CubeCL device.
//!
//! For x `[T, L, E]` (L streams of E, `D = L * E`), per token: `xn_s = (x_s / sqrt(sum x_s^2 / E +
//! eps)) * norm_s`, `low = silu((down . xn) / L)`, `gate = sigmoid(up . low)` and, with the inject
//! weight, `post = 2 sigmoid((inject . xn) / L)`. The mix row is `[gate (D) | post (L)]`, or
//! `[gate (D)]` without it.
//!
//! Launches, in order: `normalize_streams_kernel` (one cube per token and stream), the `down`
//! projection, with `post` the `inject` projection, `activate_low_kernel` (one cube per token), the
//! `up` projection, `write_mix_kernel` (one cube per token and stream). The projections are the
//! portable launchers of `konyok-quant`, taken by id from the registry: F32 weights through
//! `q.plain_gemv` or `q.plain_gemm_cube`, whichever describes the token count, Q8_0 weights through
//! `q.gemv_kq_cube`, which reads the weight once per token and needs plane operations and a fixed
//! plane width; elsewhere `describe` refuses Q8_0. The kernels of this file use no plane operation:
//! the units of a cube stride over a row by `CUBE_DIM`.
//!
//! Numerics: f32, term for term the brick's order except for three sums. The squares of a stream
//! are added per unit, then in unit order (one unit: the brick's order); the projections add in
//! the order of their launchers.
//!
//! Args `a` (u32 each; `f32` as `f32::to_bits`): `[tokens, streams, width, rank, eps, post,
//! format]`, `post` 1 with the inject weight, else 0; `format` of `down` and `up`: 0 F32, 1 Q8_0
//! (then the knobs `tune` appends, `down`'s before `up`'s).
//! Bufs: `[x, norm, down, up, (inject), normed, low, (gains), out]`, those in brackets with `post`
//! only. `down` is `[rank, D]`, `up` `[D, rank]`, both as packed 32-bit words; `norm` `[D]` and
//! `inject` `[L, D]` are f32. `normed` `[T, D]`, `low` `[T, rank]` and `gains` `[T, L]` are f32
//! scratch, overwritten; `out` `[T, D + L]` (`[T, D]` without `post`) is written in place.

use konyok_backend::cubecl;
use konyok_kernel::launch::prelude::*;

/// The launcher id.
const ID: &str = "ops.hc_mix_lowrank";
/// Most units per cube.
const MAX_UNITS: u32 = 256;
/// The projection launchers of F32 weights: one describes few tokens, the other many.
const PLAIN_PROJECTIONS: [&str; 2] = ["q.plain_gemv", "q.plain_gemm_cube"];
/// The projection launcher of Q8_0 weights.
const Q8_PROJECTION: &str = "q.gemv_kq_cube";

mod kernel {
    use super::cubecl;
    use cubecl::prelude::*;

    /// `1 / (1 + exp(-value))`.
    #[cube]
    fn sigmoid(value: f32) -> f32 {
        let one = f32::new(1.0_f32);
        one / (one + (-value).exp())
    }

    /// One cube per row `token * streams + stream` of `rows`: `normed[row, col] = (x[row, col] *
    /// scale) * norm[stream, col]` with `scale = 1 / sqrt(sum x[row]^2 / width + eps)`.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn normalize_streams_kernel(
        x: &Tensor<f32>,
        norm: &Tensor<f32>,
        normed: &mut Tensor<f32>,
        streams: u32,
        width: u32,
        eps: f32,
        rows: u32,
        #[comptime] units: usize,
    ) {
        if CUBE_POS >= rows as usize {
            terminate!();
        }
        let cols = width as usize;
        let base = CUBE_POS * cols;
        let weight = CUBE_POS % streams as usize * cols;
        let mut squares = Shared::new_slice(units);
        let mut sum = f32::new(0.0_f32);
        let mut col = UNIT_POS as usize;
        while col < cols {
            sum += x[base + col] * x[base + col];
            col += units;
        }
        squares[UNIT_POS as usize] = sum;
        sync_cube();
        let mut total = f32::new(0.0_f32);
        #[unroll]
        for unit in 0..units {
            total += squares[unit];
        }
        let scale = f32::new(1.0_f32) / (total / width as f32 + eps).sqrt();
        let mut col = UNIT_POS as usize;
        while col < cols {
            normed[base + col] = x[base + col] * scale * norm[weight + col];
            col += units;
        }
    }

    /// One cube per row of `rows`: `low = silu(low * share)` over its `rank` values, in place.
    #[cube(launch)]
    pub fn activate_low_kernel(low: &mut Tensor<f32>, rank: u32, share: f32, rows: u32) {
        if CUBE_POS >= rows as usize {
            terminate!();
        }
        let base = CUBE_POS * rank as usize;
        let mut col = UNIT_POS as usize;
        while col < rank as usize {
            let value = low[base + col] * share;
            low[base + col] = value * sigmoid(value);
            col += CUBE_DIM as usize;
        }
    }

    /// One cube per row `token * streams + stream` of `rows`: `out[token]` is the sigmoid of the
    /// token's `streams * width` gates, then with `post` `2 sigmoid(gains[token, stream] * share)`
    /// per stream. Without `post` `gains` is not read.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn write_mix_kernel(
        gates: &Tensor<f32>,
        gains: &Tensor<f32>,
        out: &mut Tensor<f32>,
        streams: u32,
        width: u32,
        share: f32,
        rows: u32,
        #[comptime] post: bool,
    ) {
        if CUBE_POS >= rows as usize {
            terminate!();
        }
        let row = CUBE_POS;
        let cols = width as usize;
        let mut base = row * cols;
        if comptime!(post) {
            let count = streams as usize;
            let token = row / count;
            base += token * count;
            if UNIT_POS == 0 {
                let gain = sigmoid(gains[row] * share);
                out[(token + 1) * count * cols + row] = f32::new(2.0_f32) * gain;
            }
        }
        let mut col = UNIT_POS as usize;
        while col < cols {
            out[base + col] = sigmoid(gates[row * cols + col]);
            col += CUBE_DIM as usize;
        }
    }
}

/// One projection `[tokens, columns] -> [tokens, rows]` behind its launcher and arguments.
struct Projection {
    launcher: &'static dyn Launcher,
    args: Vec<u32>,
}

/// The checked arguments of one mixing site.
struct Site<'a> {
    tokens: u32,
    streams: u32,
    width: u32,
    rank: u32,
    eps: f32,
    post: bool,
    q8: bool,
    knobs: &'a [u32],
}

impl<'a> Site<'a> {
    /// `None` for a wrong argument list, a zero size or a size beyond u32.
    fn of(a: &'a [u32]) -> Option<Site<'a>> {
        let (&[tokens, streams, width, rank, eps, post, format], knobs) = a.split_first_chunk()?;
        let sized = tokens > 0 && streams > 0 && width > 0 && rank > 0;
        let known = post <= 1 && (format == 1 || format == 0 && knobs.is_empty());
        let row = streams.checked_mul(width)?.checked_add(streams)?;
        row.checked_mul(tokens.max(rank))?;
        (sized && known).then_some(Site {
            tokens,
            streams,
            width,
            rank,
            eps: f32::from_bits(eps),
            post: post == 1,
            q8: format == 1,
            knobs,
        })
    }

    fn dense(&self) -> u32 {
        self.streams * self.width
    }

    /// The values of one mix row.
    fn row(&self) -> u32 {
        self.dense() + if self.post { self.streams } else { 0 }
    }

    /// The f32 projection the device's launchers describe.
    fn plain(&self, caps: &DevCaps, rows: u32, columns: u32) -> Option<Projection> {
        let args = vec![0, 0, 0, 0, rows, columns, self.tokens];
        let launcher = PLAIN_PROJECTIONS
            .iter()
            .filter_map(|id| LaunchRegistry::get(id))
            .find(|launcher| launcher.describe(&args, caps).is_some())?;
        Some(Projection { launcher, args })
    }

    /// The `(rows, columns)` of `down` and `up`.
    fn shapes(&self) -> [(u32, u32); 2] {
        [(self.rank, self.dense()), (self.dense(), self.rank)]
    }

    /// The projections `down`, `up` in the weights' format, then `inject` with `post`.
    fn projections(&self, caps: &DevCaps) -> Option<Vec<Projection>> {
        let mut all = Vec::with_capacity(3);
        let (first, second) = self.knobs.split_at(self.knobs.len() / 2);
        for ((rows, columns), knobs) in self.shapes().into_iter().zip([first, second]) {
            if self.q8 {
                let launcher = LaunchRegistry::get(Q8_PROJECTION)?;
                let mut args = vec![0, rows, columns, self.tokens];
                args.extend_from_slice(knobs);
                launcher.describe(&args, caps)?;
                all.push(Projection { launcher, args });
            } else {
                all.push(self.plain(caps, rows, columns)?);
            }
        }
        if self.post {
            all.push(self.plain(caps, self.streams, self.dense())?);
        }
        Some(all)
    }

    /// The bytes of `values` f32 per token.
    fn bytes(&self, values: u32) -> u64 {
        4 * u64::from(self.tokens) * u64::from(values)
    }
}

/// The units of one cube on `caps`.
fn units(caps: &DevCaps) -> u32 {
    caps.units().min(MAX_UNITS)
}

/// A dispatch of one cube per row.
fn per_row(name: &str, rows: u32, sizes: Vec<u64>) -> Disp {
    let grid = konyok_backend::padded_grid(rows as usize);
    Disp {
        name: name.into(),
        grid: [grid.0, grid.1, grid.2],
        sizes,
        info: Vec::new(),
    }
}

/// `ops.hc_mix_lowrank`.
#[derive(Debug)]
pub(crate) struct StreamMix;

impl Plugin for StreamMix {
    fn id(&self) -> &'static str {
        ID
    }
}

impl Launcher for StreamMix {
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>> {
        let site = Site::of(a)?;
        let projections = site.projections(caps)?;
        let mut projected = Vec::with_capacity(projections.len());
        for projection in &projections {
            projected.push(projection.launcher.describe(&projection.args, caps)?);
        }
        let mut projected = projected.into_iter();
        let (down, up) = (projected.next()?, projected.next()?);
        let rows = site.tokens * site.streams;
        let dense = site.bytes(site.dense());
        let norm = 4 * u64::from(site.dense());
        let gains = if site.post {
            site.bytes(site.streams)
        } else {
            dense
        };
        let mut all = vec![per_row(
            "normalize_streams_kernel",
            rows,
            vec![dense, norm, dense],
        )];
        all.extend(down);
        all.extend(projected.flatten());
        all.push(per_row(
            "activate_low_kernel",
            site.tokens,
            vec![site.bytes(site.rank)],
        ));
        all.extend(up);
        all.push(per_row(
            "write_mix_kernel",
            rows,
            vec![dense, gains, site.bytes(site.row())],
        ));
        Some(all)
    }

    fn tune(&self, a: &[u32], tuner: &mut dyn Tuner) -> Result<Vec<u32>> {
        let mut knobs = Vec::new();
        if let Some(site) = Site::of(a).filter(|site| site.q8) {
            let launcher = LaunchRegistry::get(Q8_PROJECTION)
                .ok_or_else(|| Error::Internal(format!("{ID}: no launcher {Q8_PROJECTION}")))?;
            for (rows, columns) in site.shapes() {
                knobs.extend(launcher.tune(&[0, rows, columns, site.tokens], tuner)?);
            }
        }
        Ok(knobs)
    }

    fn launch(&self, launch: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let site = Site::of(a).ok_or_else(|| {
            Error::InvalidInput(format!(
                "{ID}: a = [tokens, streams, width, rank, eps, post, format, knobs..], got {a:?}"
            ))
        })?;
        let (x, norm, down, up, inject, normed, low, out) = match (site.post, bufs) {
            (true, [x, norm, down, up, inject, normed, low, gains, out]) => {
                (x, norm, down, up, Some((inject, gains)), normed, low, out)
            }
            (false, [x, norm, down, up, normed, low, out]) => {
                (x, norm, down, up, None, normed, low, out)
            }
            _ => {
                return Err(Error::InvalidInput(format!(
                    "{ID}: {} bufs, want [x, norm, down, up, (inject), normed, low, (gains), out]",
                    bufs.len()
                )));
            }
        };
        let [tokens, dense, rank] = [site.tokens, site.dense(), site.rank].map(u64::from);
        let projected = if site.q8 { 0 } else { rank * dense };
        let mut wants = vec![
            (x, tokens * dense),
            (norm, dense),
            (down, projected),
            (up, projected),
            (normed, tokens * dense),
            (low, tokens * rank),
            (out, tokens * u64::from(site.row())),
        ];
        if let Some((inject, gains)) = inject {
            let streams = u64::from(site.streams);
            wants.extend([(inject, streams * dense), (gains, tokens * streams)]);
        }
        for (place, (buf, want)) in wants.into_iter().enumerate() {
            let len = buf.meta.shape().num_elements() as u64;
            if len < want {
                return Err(Error::InvalidInput(format!(
                    "{ID}: size check {place}: {len} elements, want {want} for {a:?}"
                )));
            }
        }
        let projections = site.projections(launch.caps).ok_or_else(|| {
            Error::Unsupported(format!("{ID}: no projection launcher here for {a:?}"))
        })?;
        let project = |place: usize, weight: &CubeTensor, input: &CubeTensor, to: &CubeTensor| {
            let projection = projections
                .get(place)
                .ok_or_else(|| Error::Internal(format!("{ID}: no projection {place}")))?;
            let bufs = [weight.clone(), input.clone(), to.clone()];
            projection.launcher.launch(launch, &projection.args, &bufs)
        };
        let _scope = konyok_backend::ltrace::scope(ID, a);
        let client = x.client.clone();
        let units = units(launch.caps);
        let dim = cubecl::CubeDim::new_1d(units);
        let rows = site.tokens * site.streams;
        let share = 1.0 / site.streams as f32;
        kernel::normalize_streams_kernel::launch(
            &client,
            konyok_backend::cube_count(rows as usize),
            dim,
            x.clone().into_tensor_arg(),
            norm.clone().into_tensor_arg(),
            normed.clone().into_tensor_arg(),
            site.streams,
            site.width,
            site.eps,
            rows,
            units as usize,
        );
        project(0, down, normed, low)?;
        if let Some((inject, gains)) = inject {
            project(2, inject, normed, gains)?;
        }
        kernel::activate_low_kernel::launch(
            &client,
            konyok_backend::cube_count(site.tokens as usize),
            dim,
            low.clone().into_tensor_arg(),
            site.rank,
            share,
            site.tokens,
        );
        project(1, up, low, normed)?;
        let gains = inject.map_or(normed, |(_, gains)| gains);
        kernel::write_mix_kernel::launch(
            &client,
            konyok_backend::cube_count(rows as usize),
            dim,
            normed.clone().into_tensor_arg(),
            gains.clone().into_tensor_arg(),
            out.clone().into_tensor_arg(),
            site.streams,
            site.width,
            share,
            rows,
            site.post,
        );
        Ok(())
    }
}

konyok_core::register!(LaunchRegistry, StreamMix);
