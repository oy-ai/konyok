// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The dispatch bodies the plan kernel families share: GEMV and half-GEMM launches (`ds_mm`, `hy_mm`), the prefill
//! mixture of experts (`*_moe_pre`, `q_moe_tiles`) and the decode experts (`ds_moe_dec`, `dsp_ffn`). A family passes
//! its pipeline entries, launch names and buffers; the launch order is the order of the calls.

use super::ds::{self, DsEnc};
use super::hy::HyEnc;
use super::pointwise::BUCKETS;
use super::q::QEnc;
use crate::metal::fmt::{Fmt, NSG};
use crate::plan::cx::{B, PlanLoad, Pso, Wt};
use konyok_core::{Error, Result};
use konyok_quant::cube::kq::{self, KqFmt};
use konyok_quant::cube::moe;
use konyok_quant::cube::tensor_ops::{TopsMode, TopsTile};

/// What the shared bodies need of a family's encoder wrapper.
pub(crate) trait LaunchEnc {
    /// An entry of the load-time library.
    fn pso(&mut self, entry: &str) -> Result<Pso>;
    /// A pipeline of its own source, cached by entry.
    fn pso_src(&mut self, entry: &str, source: &str) -> Result<Pso>;
    /// One launch: `buffers` at 0.., `info` as the bytes after them; a 0 in `grid` is no launch.
    fn dispatch(
        &mut self,
        name: &str,
        pipeline: &Pso,
        buffers: &[&B],
        info: &[u64],
        grid: (usize, usize, usize),
        threads: usize,
    );
}

macro_rules! launch_enc {
    ($($family:ident),+) => {$(
        impl LaunchEnc for $family<'_> {
            fn pso(&mut self, entry: &str) -> Result<Pso> {
                $family::pso(self, entry)
            }
            fn pso_src(&mut self, entry: &str, source: &str) -> Result<Pso> {
                $family::pso_src(self, entry, source)
            }
            fn dispatch(
                &mut self,
                name: &str,
                pipeline: &Pso,
                buffers: &[&B],
                info: &[u64],
                grid: (usize, usize, usize),
                threads: usize,
            ) {
                $family::dispatch(self, name, pipeline, buffers, info, grid, threads);
            }
        }
    )+};
}
launch_enc!(DsEnc, HyEnc, QEnc);

/// A weight, its input rows and its output rows.
pub(crate) struct Operands<'a> {
    pub weight: &'a Wt,
    pub input: &'a B,
    /// Floats between two input rows.
    pub input_stride: usize,
    pub output: &'a B,
    /// (rows per group, input offset per group) of a grouped weight; (0, 0): not grouped.
    pub group: (usize, usize),
}

impl Operands<'_> {
    fn rows(&self) -> usize {
        self.weight.rows * self.weight.n_expert
    }

    /// The GEMV `entry` over `grid`, output rows `output_stride` floats apart, named `<label>_<rows>x<columns>`.
    pub fn gemv(
        &self,
        enc: &mut impl LaunchEnc,
        (entry, label): (&str, &str),
        output_stride: usize,
        grid: (usize, usize, usize),
        threads: usize,
    ) -> Result<()> {
        let (weight, rows) = (self.weight, self.rows());
        let pipeline = enc.pso(entry)?;
        enc.dispatch(
            &format!("{label}_{rows}x{}", weight.k),
            &pipeline,
            &[&weight.buf, self.input, self.output],
            &[
                weight.k,
                rows,
                weight.rb,
                self.input_stride,
                output_stride,
                self.group.0,
                self.group.1,
            ]
            .map(|word| word as u64),
            grid,
            threads,
        );
        Ok(())
    }

    /// The GEMV of the weight's format (`ds_gemv_<format>`) over `tokens` rows, each its own grid layer.
    pub fn gemv_tokens(
        &self,
        enc: &mut impl LaunchEnc,
        format: Fmt,
        output_stride: usize,
        tokens: usize,
    ) -> Result<()> {
        let tag = format.tag();
        self.gemv(
            enc,
            (&format!("ds_gemv_{tag}"), &format!("gemv_{tag}")),
            output_stride,
            (format.tiles(self.rows()), 1, tokens),
            format.threads(),
        )
    }

    /// A grouped weight over `tokens` rows as one half GEMM ([`grouped_gemm`]) of `columns` values per group; `half`
    /// takes the converted input. The group rows must be a multiple of the tile's.
    pub fn grouped_half_gemm(
        &self,
        enc: &mut impl LaunchEnc,
        (tile, format): (TopsTile, KqFmt),
        columns: usize,
        half: &B,
        tokens: usize,
    ) -> Result<()> {
        let (rows, (group_rows, group_offset)) = (self.rows(), self.group);
        if !group_rows.is_multiple_of(tile.ra) {
            return Err(Error::Unsupported(format!(
                "group rows {group_rows} vs tile {}",
                tile.ra
            )));
        }
        let (entry, source) = kq::gemm_source(tile, TopsMode::Half, &[format]);
        let (entry, source) = grouped_gemm(&entry, &source);
        let pipeline = enc.pso_src(&entry, &source)?;
        let convert = enc.pso("ds_to_half")?;
        let stride = self.input_stride;
        to_half(
            enc,
            &convert,
            (self.input, half),
            (stride, tokens),
            [0, stride, 0, 0],
        );
        let row_tiles = rows.div_ceil(tile.ra);
        enc.dispatch(
            &format!("gemm_{}_{rows}x{columns}_grouped", format.tag()),
            &pipeline,
            &[&self.weight.buf, half, half, self.output],
            &[
                columns,
                tokens,
                rows,
                self.weight.rb,
                row_tiles,
                stride,
                group_rows,
                group_offset,
            ]
            .map(|word| word as u64),
            (tokens.div_ceil(tile.rt), row_tiles, 1),
            32 * tile.sg,
        );
        Ok(())
    }
}

/// konyok-quant's single-weight GEMM made grouped: the activations have row stride `info[5]` and row
/// tile `r0` reads them from `(r0 / info[6]) * info[7]` (all head groups of an output projection in one launch).
fn grouped_gemm(entry: &str, source: &str) -> (String, String) {
    let grouped_entry = format!("{entry}_grp");
    let mut grouped = source
        .replacen(entry, &grouped_entry, 1)
        .replace("array<int, 2>({1, K})", "array<int, 2>({1, XS})")
        .replace("t0 * K", "t0 * XS")
        .replace("(device half*)xa", "(device half*)xg");
    let marker = "    const int t0 = (int)tg.x * ";
    let at = grouped.find(marker).unwrap_or(0);
    grouped.insert_str(
        at,
        "    const int XS = (int)info[5];\n    device const half* xg = xa + (ulong)(r0 / (int)info[6]) * info[7];\n",
    );
    (grouped_entry, grouped)
}

/// The GEMM tile for `rows` x `columns`, its K step halved until it divides `columns`.
pub(crate) fn fitted_tile(rows: usize, columns: usize) -> TopsTile {
    let mut tile = TopsTile::for_shape(rows, columns);
    while !columns.is_multiple_of(tile.ks) {
        tile.ks /= 2;
    }
    tile
}

/// Converts (columns, tokens) floats of `input` to halves in `half`; `layout` holds the kernel's layout words.
pub(crate) fn to_half(
    enc: &mut impl LaunchEnc,
    pipeline: &Pso,
    (input, half): (&B, &B),
    (columns, tokens): (usize, usize),
    layout: [usize; 4],
) {
    let [kind, stride, group_columns, group] = layout;
    enc.dispatch(
        "to_half",
        pipeline,
        &[input, half],
        &[columns, tokens, kind, stride, group_columns, group].map(|word| word as u64),
        (columns.div_ceil(256), tokens, 1),
        256,
    );
}

/// A half GEMM: its tile, weight format and pipeline.
pub(crate) struct HalfGemm {
    pub tile: TopsTile,
    pub format: KqFmt,
    pub pipeline: Pso,
}

impl HalfGemm {
    /// `weight` (rows, columns, bytes per row) times `tokens` rows of `half` into `output`.
    pub fn launch(
        &self,
        enc: &mut impl LaunchEnc,
        weight: &B,
        (rows, columns, row_bytes): (usize, usize, usize),
        (half, output): (&B, &B),
        tokens: usize,
    ) {
        let row_tiles = rows.div_ceil(self.tile.ra);
        enc.dispatch(
            &format!("gemm_{}_{rows}x{columns}", self.format.tag()),
            &self.pipeline,
            &[weight, half, half, output],
            &[columns, tokens, rows, row_bytes, row_tiles].map(|word| word as u64),
            (tokens.div_ceil(self.tile.rt), row_tiles, 1),
            32 * self.tile.sg,
        );
    }
}

/// The routed and the shared expert weights of a layer.
#[derive(Clone, Copy)]
pub(crate) struct ExpertWeights<'a> {
    pub gate: &'a Wt,
    pub up: &'a Wt,
    pub down: &'a Wt,
    pub shared_gate: &'a Wt,
    pub shared_up: &'a Wt,
    pub shared_down: &'a Wt,
}

/// [`ExpertWeights`] of a family's layer weights.
macro_rules! expert_weights {
    ($layer:expr) => {
        $crate::mk::shared_matmul::ExpertWeights {
            gate: &$layer.gate_exps,
            up: &$layer.up_exps,
            down: &$layer.down_exps,
            shared_gate: &$layer.gate_sh,
            shared_up: &$layer.up_sh,
            shared_down: &$layer.down_sh,
        }
    };
}
pub(crate) use expert_weights;

/// The prefill experts of one call: the sizes and the scratch buffers of the bucketed path.
pub(crate) struct ExpertPrefill {
    pub tokens: usize,
    /// Experts per token.
    pub used: usize,
    pub experts: usize,
    /// The source token of each bucketed row.
    pub source_rows: B,
    /// The bucketed row of each (token, choice).
    pub inverse: B,
    /// The bucket bounds per expert.
    pub table: B,
    pub columns: usize,
    /// The bucketed input rows, half.
    pub gathered: B,
    pub hidden: usize,
    pub gate_out: B,
    pub up_out: B,
    pub activated: B,
    pub routed_out: B,
    pub shared_gate: B,
    pub shared_up: B,
    pub shared_mid: B,
}

/// [`ExpertPrefill`] of a family's context (`hp`, `a`) for `tokens` rows.
macro_rules! expert_prefill {
    ($context:expr, $tokens:expr) => {{
        let (sizes, buffers) = (&$context.hp, &$context.a);
        $crate::mk::shared_matmul::ExpertPrefill {
            tokens: $tokens,
            used: sizes.n_used,
            experts: sizes.n_expert,
            source_rows: buffers.xrows.clone(),
            inverse: buffers.inv.clone(),
            table: buffers.tab.clone(),
            columns: sizes.n_embd,
            gathered: buffers.xg.clone(),
            hidden: sizes.n_ff_exp,
            gate_out: buffers.g_out.clone(),
            up_out: buffers.u_out.clone(),
            activated: buffers.act_h.clone(),
            routed_out: buffers.yg.clone(),
            shared_gate: buffers.sh_g.clone(),
            shared_up: buffers.sh_u.clone(),
            shared_mid: buffers.smid.clone(),
        }
    }};
}
pub(crate) use expert_prefill;

/// How an expert GEMM walks the bucketed rows.
#[derive(Clone, Copy)]
pub(crate) enum ExpertGrid<'a> {
    /// This many token tiles for every expert.
    PerExpert(usize),
    /// A list of this many expert-sorted tiles.
    Sorted(usize, &'a B),
}

/// One expert GEMM: its (entry, source), its tile, the `bank` whose shape it reads and the bound weight buffers.
pub(crate) struct ExpertGemm<'a> {
    pub kernel: (String, String),
    pub tile: TopsTile,
    pub format: KqFmt,
    pub bank: &'a Wt,
    pub weights: [&'a B; 2],
    pub grid: ExpertGrid<'a>,
}

impl ExpertPrefill {
    /// Bucketed rows: one per token and chosen expert.
    pub fn batch(&self) -> usize {
        self.tokens * self.used
    }

    /// Buckets the routed rows of `input` by expert and gathers them as halves (pipeline `gather`).
    pub fn bucket(&self, enc: &mut impl LaunchEnc, gather: &str, input: &B, ids: &B) -> Result<()> {
        let map = enc.pso(BUCKETS)?;
        enc.dispatch(
            "moe_map",
            &map,
            &[ids, &self.source_rows, &self.inverse, &self.table],
            &[self.batch(), self.experts, self.used].map(|word| word as u64),
            (self.experts, 1, 1),
            256,
        );
        let gather = enc.pso(gather)?;
        enc.dispatch(
            "gather_half",
            &gather,
            &[input, &self.source_rows, &self.gathered],
            &[self.columns as u64],
            (self.columns.div_ceil(256), self.batch(), 1),
            256,
        );
        Ok(())
    }

    /// Bucketed rows per expert, on average.
    fn bucket_rows(&self) -> usize {
        self.batch().div_ceil(self.experts)
    }

    /// The gate/up GEMM's tile: its token rows follow the average bucket.
    pub fn pair_tile(&self) -> TopsTile {
        let tokens = match self.bucket_rows() {
            0..=8 => 16,
            9..=24 => 32,
            _ => 64,
        };
        expert_tile(self.hidden, self.columns, tokens)
    }

    /// The down GEMM's tile of `tokens` token rows.
    pub fn down_tile(&self, tokens: usize) -> TopsTile {
        expert_tile(self.columns, self.hidden, tokens)
    }

    /// Token tiles per expert: twice the average bucket.
    pub fn token_tiles(&self, tile: TopsTile) -> usize {
        (2 * self.bucket_rows()).div_ceil(tile.rt).max(1)
    }

    /// The gate and up GEMMs in one launch, over the gathered rows.
    pub fn gate_up(&self, enc: &mut impl LaunchEnc, gemm: &ExpertGemm<'_>) -> Result<()> {
        self.expert_gemm(
            enc,
            gemm,
            "pair",
            (self.columns, self.hidden),
            &self.gathered,
            &[&self.gate_out, &self.up_out],
        )
    }

    /// The down GEMM, over the activated rows.
    pub fn down(&self, enc: &mut impl LaunchEnc, gemm: &ExpertGemm<'_>) -> Result<()> {
        self.expert_gemm(
            enc,
            gemm,
            "down",
            (self.hidden, self.columns),
            &self.activated,
            &[&self.routed_out],
        )
    }

    /// One weight bank per output; a single output binds twice.
    fn expert_gemm(
        &self,
        enc: &mut impl LaunchEnc,
        gemm: &ExpertGemm<'_>,
        label: &str,
        (columns, rows): (usize, usize),
        input: &B,
        outputs: &[&B],
    ) -> Result<()> {
        let (tile, banks) = (gemm.tile, outputs.len());
        let row_tiles = rows.div_ceil(tile.ra);
        let (tiles, grid) = match gemm.grid {
            ExpertGrid::PerExpert(count) => (input, (count, row_tiles, banks * self.experts)),
            ExpertGrid::Sorted(count, list) => (list, (count, row_tiles, banks)),
        };
        let (entry, source) = &gemm.kernel;
        let pipeline = if source.is_empty() {
            enc.pso(entry)?
        } else {
            enc.pso_src(entry, source)?
        };
        enc.dispatch(
            &format!("gemm_id_{label}_{}", gemm.format.tag()),
            &pipeline,
            &[
                gemm.weights[0],
                input,
                tiles,
                outputs[0],
                &self.table,
                gemm.weights[1],
                outputs[banks - 1],
            ],
            &[
                columns as u64,
                self.batch() as u64,
                rows as u64,
                gemm.bank.rb as u64,
                gemm.bank.stride(),
                self.experts as u64,
            ],
            grid,
            32 * tile.sg,
        );
        Ok(())
    }

    /// SwiGLU of the routed gate and up rows; `tail`: the kernel's words after the length.
    pub fn activate_routed(
        &self,
        enc: &mut impl LaunchEnc,
        entry: &str,
        tail: &[u64],
    ) -> Result<()> {
        swiglu(
            enc,
            (entry, "swiglu_h"),
            &[
                &self.gate_out,
                &self.up_out,
                &self.activated,
                &self.gate_out,
            ],
            self.batch() * self.hidden,
            tail,
        )
    }

    /// SwiGLU of the shared expert's gate and up rows of `hidden` floats; `tail` as in [`Self::activate_routed`].
    pub fn activate_shared(
        &self,
        enc: &mut impl LaunchEnc,
        entry: &str,
        hidden: usize,
        tail: &[u64],
    ) -> Result<()> {
        swiglu(
            enc,
            (entry, "swiglu_f"),
            &[
                &self.shared_gate,
                &self.shared_up,
                &self.activated,
                &self.shared_mid,
            ],
            self.tokens * hidden,
            tail,
        )
    }

    /// The routed experts of `input` up to their down GEMM, clamped at `clamp`, over a per-expert grid of `tile`.
    pub fn routed(
        &self,
        enc: &mut impl LaunchEnc,
        weights: ExpertWeights<'_>,
        tile: TopsTile,
        clamp: f32,
    ) -> Result<()> {
        let (gate_format, down_format) = expert_formats(weights.gate, weights.down)?;
        let grid = ExpertGrid::PerExpert(self.token_tiles(tile));
        self.gate_up(
            enc,
            &ExpertGemm {
                kernel: moe::gemm_id_source(tile, TopsMode::Half, gate_format, true),
                tile,
                format: gate_format,
                bank: weights.gate,
                weights: [&weights.gate.buf, &weights.up.buf],
                grid,
            },
        )?;
        self.activate_routed(enc, "ds_swiglu", &[ds::fb(clamp), 0])?;
        let tile = self.down_tile(tile.rt);
        self.down(
            enc,
            &ExpertGemm {
                kernel: moe::gemm_id_source(tile, TopsMode::Half, down_format, false),
                tile,
                format: down_format,
                bank: weights.down,
                weights: [&weights.down.buf; 2],
                grid,
            },
        )
    }

    /// The weighted sum of the routed rows with the shared expert (pipeline `entry`); `tail`: the buffers after the
    /// routed rows and their inverse map.
    pub fn combine(&self, enc: &mut impl LaunchEnc, entry: &str, tail: &[&B]) -> Result<()> {
        let pipeline = enc.pso(entry)?;
        enc.dispatch(
            "combine",
            &pipeline,
            &[&[&self.routed_out, &self.inverse][..], tail].concat(),
            &[self.columns as u64, self.used as u64],
            (self.columns.div_ceil(256), self.tokens, 1),
            256,
        );
        Ok(())
    }
}

/// An expert GEMM's tile: one 64-value K step, `tokens` token rows, single-buffered.
fn expert_tile(rows: usize, columns: usize, tokens: usize) -> TopsTile {
    TopsTile {
        ks: 64,
        db: false,
        rt: tokens,
        ..TopsTile::for_shape(rows, columns)
    }
}

/// The formats of the gate/up and the down expert banks: the ones the expert GEMMs take.
pub(crate) fn expert_formats(gate: &Wt, down: &Wt) -> Result<(KqFmt, KqFmt)> {
    match (gate.fmt()?, down.fmt()?) {
        (Fmt::Kq(gate), Fmt::Kq(down)) => Ok((gate, down)),
        _ => Err(Error::Unsupported("expert format".into())),
    }
}

/// Refuses experts whose gate and up weights have different formats: every kernel of the routed and of the shared
/// experts reads both in the format of the gate, so another one would give wrong values without an error.
pub(crate) fn same_formats(load: &PlanLoad, weights: ExpertWeights<'_>) -> Result<()> {
    let pairs = [
        (weights.gate, weights.up),
        (weights.shared_gate, weights.shared_up),
    ];
    match pairs.into_iter().find(|(gate, up)| gate.ty != up.ty) {
        None => Ok(()),
        Some((gate, up)) => Err(Error::Unsupported(format!(
            "{} has ggml type {} and {} type {}: the Metal kernels read both in one format",
            tensor_name(load, gate),
            gate.ty,
            tensor_name(load, up),
            up.ty
        ))),
    }
}

/// Refuses routed experts in a format the prompt's GEMMs do not take ([`expert_formats`]).
pub(crate) fn product_formats(load: &PlanLoad, weights: ExpertWeights<'_>) -> Result<()> {
    for bank in [weights.gate, weights.up, weights.down] {
        if !matches!(bank.fmt, Some(Fmt::Kq(_))) {
            return Err(no_kernel(load, bank));
        }
    }
    Ok(())
}

/// The error of a weight whose format no Metal kernel reads.
pub(crate) fn no_kernel(load: &PlanLoad, weight: &Wt) -> Error {
    Error::Unsupported(format!(
        "{} has ggml type {}, which the Metal kernels do not read there",
        tensor_name(load, weight),
        weight.ty
    ))
}

/// The name of the file tensor behind `weight`.
fn tensor_name(load: &PlanLoad, weight: &Wt) -> String {
    super::q::file_of(load, weight).map_or_else(|| "a converted weight".into(), |(_, name)| name)
}

/// SwiGLU (pipeline, launch name) of `length` floats: buffers gate, up, half output, float output.
fn swiglu(
    enc: &mut impl LaunchEnc,
    (entry, name): (&str, &str),
    buffers: &[&B; 4],
    length: usize,
    tail: &[u64],
) -> Result<()> {
    let pipeline = enc.pso(entry)?;
    enc.dispatch(
        name,
        &pipeline,
        buffers,
        &[&[length as u64][..], tail].concat(),
        (length.div_ceil(256), 1, 1),
        256,
    );
    Ok(())
}

/// Sets `slot` from the environment variable `name` when it holds one of `allowed`.
pub(crate) fn env_choice(slot: &mut usize, name: &str, allowed: &[usize]) {
    if let Some(value) = env_count(name).filter(|value| allowed.contains(value)) {
        *slot = value;
    }
}

/// The number in the environment variable `name`.
pub(crate) fn env_count(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

/// The F32 router GEMV (K split over the simdgroups): (columns, experts) of `gate` over `tokens` rows of `input`.
pub(crate) fn router_gemv(
    enc: &mut impl LaunchEnc,
    name: &str,
    gate: &Wt,
    (input, logits): (&B, &B),
    (columns, experts): (usize, usize),
    tokens: usize,
) -> Result<()> {
    let pipeline = enc.pso("ds_gemv_f32ks")?;
    enc.dispatch(
        name,
        &pipeline,
        &[&gate.buf, input, logits],
        &[columns, gate.rows, gate.rb, columns, experts].map(|word| word as u64),
        (gate.rows.div_ceil(2), 1, tokens),
        128,
    );
    Ok(())
}

/// The decode experts of one call: the routed and the shared expert fused in one GLU and one down launch.
pub(crate) struct ExpertDecode<'a> {
    weights: ExpertWeights<'a>,
    columns: usize,
    /// Experts per token.
    used: usize,
    tokens: usize,
    pub input: B,
    pub ids: B,
    pub route_weights: B,
    pub mid: B,
    pub shared_mid: B,
    pub output: B,
}

impl<'a> ExpertDecode<'a> {
    pub fn new(
        weights: ExpertWeights<'a>,
        buffers: &ds::Act,
        columns: usize,
        used: usize,
        tokens: usize,
    ) -> ExpertDecode<'a> {
        ExpertDecode {
            weights,
            columns,
            used,
            tokens,
            input: buffers.cur.clone(),
            ids: buffers.ids.clone(),
            route_weights: buffers.wts.clone(),
            mid: buffers.mid.clone(),
            shared_mid: buffers.smid.clone(),
            output: buffers.ffo.clone(),
        }
    }

    /// Gate, up and SwiGLU of the routed experts, then of the shared one unless it is `shared_apart`; `clamps`:
    /// (routed, shared).
    pub fn gate_up(
        &self,
        enc: &mut impl LaunchEnc,
        name: &str,
        clamps: (f32, f32),
        shared_apart: bool,
    ) -> Result<()> {
        let (routed, shared) = (self.weights.gate, self.weights.shared_gate);
        let (pipeline, tile_rows) = fused_pipeline(enc, "ds_glu2", routed, shared)?;
        let launches = self.tokens * self.used;
        enc.dispatch(
            name,
            &pipeline,
            &[
                &routed.buf,
                &self.weights.up.buf,
                &self.input,
                &self.ids,
                &self.mid,
                &shared.buf,
                &self.weights.shared_up.buf,
                &self.shared_mid,
            ],
            &[
                self.columns as u64,
                routed.rows as u64,
                routed.rb as u64,
                self.weights.up.rb as u64,
                routed.stride(),
                self.weights.up.stride(),
                self.used as u64,
                ds::fb(clamps.0),
                shared.rb as u64,
                self.weights.shared_up.rb as u64,
                ds::fb(clamps.1),
                launches as u64,
            ],
            (
                routed.rows.div_ceil(tile_rows),
                1,
                launches + if shared_apart { 0 } else { self.tokens },
            ),
            32 * NSG,
        );
        Ok(())
    }

    /// The weighted down projections of the routed experts, plus the shared one's unless it is `shared_apart`.
    pub fn down(&self, enc: &mut impl LaunchEnc, name: &str, shared_apart: bool) -> Result<()> {
        let (routed, shared) = (self.weights.down, self.weights.shared_down);
        let (pipeline, tile_rows) = fused_pipeline(enc, "ds_down", routed, shared)?;
        enc.dispatch(
            name,
            &pipeline,
            &[
                &routed.buf,
                &self.mid,
                &self.ids,
                &self.route_weights,
                &shared.buf,
                &self.shared_mid,
                &self.output,
            ],
            &[
                routed.k as u64,
                routed.rows as u64,
                routed.rb as u64,
                routed.stride(),
                self.used as u64,
                shared.k as u64,
                shared.rb as u64,
                u64::from(shared_apart),
            ],
            (routed.rows.div_ceil(tile_rows), 1, self.tokens),
            32 * NSG,
        );
        Ok(())
    }
}

/// The pipeline `<stem>_<routed format>_<shared format>` and the weight rows one of its threadgroups takes.
fn fused_pipeline(
    enc: &mut impl LaunchEnc,
    stem: &str,
    routed: &Wt,
    shared: &Wt,
) -> Result<(Pso, usize)> {
    let (routed, shared) = (routed.fmt()?, shared.fmt()?);
    let pipeline = enc.pso(&format!("{stem}_{}_{}", routed.tag(), shared.tag()))?;
    Ok((pipeline, routed.nr().min(shared.nr()) * NSG))
}
