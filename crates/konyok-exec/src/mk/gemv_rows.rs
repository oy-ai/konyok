// SPDX-License-Identifier: Apache-2.0

//! GEMV of a decode call's rows with each weight tile read once, as `#[cube]` kernels: one cube owns
//! a tile and runs it for every row. A row has the bits of its own one-row launch (`q_gemv_<format>`).

use super::attn_rows::{float_word, index_word};
use super::tile_dot::{
    Quad, Tile, brain_float_tile, eight_bit_tile, five_bit_lane, four_bit_lane, plane_totals,
    six_bit_lane, six_bit_tile,
};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::metal::fmt::{Fmt, NSG};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;
use konyok_quant::cube::kq::KqFmt;

/// Threads of a cube: [`NSG`] planes of 32 lanes.
pub(crate) const THREADS: usize = 32 * NSG;

/// The tile of this plane, over all cubes.
#[cube]
fn tile() -> usize {
    CUBE_POS_X as usize * NSG + PLANE_POS as usize
}

/// Stores the plane sums of a tile (`sums[line * tokens + token]`) in the output rows from `token`
/// on, through `silu(value * scale)` when the launch asks for the activation.
///
/// The words of a launch: columns, weight rows, bytes per weight row, values per activation row,
/// values per output row, whether it activates, the scale (`f32` bits), activation rows.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_rows(
    sums: &Array<f32>,
    out: &mut [f32],
    info: &[u64],
    from: usize,
    first_row: usize,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    if UNIT_POS_PLANE == 0 {
        let rows = index_word(info, 1);
        let stride = index_word(info, 4);
        let activation = info[5] != 0;
        let scale = float_word(info, 6);
        let at = from * stride;
        #[unroll]
        for line in 0..height {
            if first_row + line < rows {
                #[unroll]
                for token in 0..tokens {
                    let mut value = sums[line * tokens + token];
                    if activation {
                        let scaled = value * scale;
                        value = scaled / (1.0f32 + (-scaled).exp());
                    }
                    out[at + token * stride + first_row + line] = value;
                }
            }
        }
    }
}

/// Q6_K weights times `tokens` activation rows, each block loaded once for all of them.
#[cube(launch_unchecked)]
fn gemv_rows_six_bit(
    weight: &[u16],
    input: &[Quad],
    out: &mut [f32],
    info: &[u64],
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    let rows = index_word(info, 1);
    let first_row = tile() * height;
    if first_row < rows {
        let mut sums = Array::<f32>::new(height * tokens);
        six_bit_tile(
            weight,
            input,
            &mut sums,
            index_word(info, 0),
            rows,
            index_word(info, 2),
            first_row,
            index_word(info, 3) / 4,
            height,
            tokens,
        );
        plane_totals(&mut sums, height, tokens);
        store_rows(&sums, out, info, 0, first_row, height, tokens);
    }
}

/// The block weights of [`gemv_rows_blocks`] and of the gated kernels built on the same tiles, by the
/// bits of a value: Q4_K, Q5_K, Q6_K, Q8_0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Blocks {
    Four,
    Five,
    Six,
    Eight,
}

/// [`super::tile_dot`]'s tile of `format` for one input row, with its plane sums.
#[cube]
pub(crate) fn block_tile(
    weight: &[u16],
    input: &[Quad],
    sums: &mut Array<f32>,
    tile: &Tile,
    #[comptime] format: Blocks,
    #[comptime] height: usize,
) {
    block_tiles(weight, input, sums, tile, 0usize, format, height, 1usize);
}

/// The plane sums of a tile of `format` for `tokens` input rows `stride` quads apart, each block's
/// weights decoded once for all of them (Q8_0: one row only): row `line` and `token` in `sums[line *
/// tokens + token]`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_tiles(
    weight: &[u16],
    input: &[Quad],
    sums: &mut Array<f32>,
    tile: &Tile,
    stride: usize,
    #[comptime] format: Blocks,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    #[unroll]
    for place in 0..height * tokens {
        sums[place] = 0.0f32;
    }
    let lane = UNIT_POS_PLANE as usize;
    match format {
        Blocks::Four => four_bit_lane(weight, input, sums, tile, stride, lane, height, tokens),
        Blocks::Five => five_bit_lane(weight, input, sums, tile, stride, lane, height, tokens),
        Blocks::Six => six_bit_lane(weight, input, sums, tile, stride, lane, height, tokens),
        Blocks::Eight => eight_bit_tile(weight, input, sums, tile, height),
    }
    plane_totals(sums, height, tokens);
}

/// Weights of `format` times the activation rows, one after the other over the same tile.
#[cube(launch_unchecked)]
fn gemv_rows_blocks(
    weight: &[u16],
    input: &[Quad],
    out: &mut [f32],
    info: &[u64],
    #[comptime] format: Blocks,
    #[comptime] height: usize,
) {
    let rows = index_word(info, 1);
    let first_row = tile() * height;
    if first_row < rows {
        let mut sums = Array::<f32>::new(height);
        for token in 0..index_word(info, 7) {
            let place = Tile {
                origin: 0usize,
                columns: index_word(info, 0),
                rows,
                row_bytes: index_word(info, 2),
                first_row,
                from: token * (index_word(info, 3) / 4),
            };
            block_tile(weight, input, &mut sums, &place, format, height);
            store_rows(&sums, out, info, token, first_row, height, 1usize);
        }
    }
}

/// The plane sums of the BF16 tile from `first_row` times the input row at quad `from`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn brain_float_sums(
    weight: &[Vector<u16, Const<4>>],
    input: &[Quad],
    sums: &mut Array<f32>,
    from: usize,
    columns: usize,
    rows: usize,
    row_bytes: usize,
    first_row: usize,
    #[comptime] height: usize,
) {
    #[unroll]
    for line in 0..height {
        sums[line] = 0.0f32;
    }
    brain_float_tile(
        weight, input, from, sums, columns, rows, row_bytes, first_row, height,
    );
    plane_totals(sums, height, 1usize);
}

/// Activation row `token` times the BF16 tile from `first_row` on, stored with [`store_rows`].
#[cube]
pub(crate) fn brain_float_row(
    weight: &[Vector<u16, Const<4>>],
    input: &[Quad],
    out: &mut [f32],
    info: &[u64],
    token: usize,
    first_row: usize,
    #[comptime] height: usize,
) {
    let mut sums = Array::<f32>::new(height);
    brain_float_sums(
        weight,
        input,
        &mut sums,
        token * (index_word(info, 3) / 4),
        index_word(info, 0),
        index_word(info, 1),
        index_word(info, 2),
        first_row,
        height,
    );
    store_rows(&sums, out, info, token, first_row, height, 1usize);
}

/// [`gemv_rows_blocks`] for BF16 weights.
#[cube(launch_unchecked)]
fn gemv_rows_brain_float(
    weight: &[Vector<u16, Const<4>>],
    input: &[Quad],
    out: &mut [f32],
    info: &[u64],
    #[comptime] height: usize,
) {
    let rows = index_word(info, 1);
    let first_row = tile() * height;
    if first_row < rows {
        for token in 0..index_word(info, 7) {
            brain_float_row(weight, input, out, info, token, first_row, height);
        }
    }
}

/// `$kernel` on `$target`: weights, activations, output, words, then the values fixed at compile
/// time.
macro_rules! rows_kernel {
    ($kernel:path, $target:ident, $($fixed:expr),+) => {
        Box::new(<$kernel>::new(
            Target::settings(THREADS as u32),
            $target.device,
            $target.runtime,
            buffer(),
            buffer(),
            buffer(),
            buffer(),
            $($fixed),+
        ))
    };
}

/// The pipeline of the GEMV of `tokens` rows of `format` weights with every tile read once (`None`:
/// the format has no such kernel, or its own GEMV already reads a tile once).
pub(crate) fn entry(format: Fmt, tokens: usize) -> Option<&'static str> {
    match format {
        Fmt::Kq(KqFmt::Q6K) => SIX_BIT
            .iter()
            .find(|kernel| kernel.tokens == tokens)
            .map(|kernel| kernel.entry),
        Fmt::Kq(KqFmt::Q4K) => Some(FOUR_BIT.entry),
        Fmt::Kq(KqFmt::Q5K) => Some(FIVE_BIT.entry),
        Fmt::Bf16 => Some(BrainFloat.id()),
        Fmt::Kq(_) => None,
    }
}

/// [`gemv_rows_six_bit`] for one row count.
struct SixBit {
    entry: &'static str,
    tokens: usize,
}

impl Plugin for SixBit {
    fn id(&self) -> &'static str {
        self.entry
    }
}

impl CubeEntry for SixBit {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        let height = Fmt::Kq(KqFmt::Q6K).nr();
        rows_kernel!(
            gemv_rows_six_bit::GemvRowsSixBit,
            target,
            height,
            self.tokens
        )
    }
}

/// [`gemv_rows_blocks`] for one format.
struct RowLoop {
    entry: &'static str,
    format: Blocks,
    weight: KqFmt,
}

impl Plugin for RowLoop {
    fn id(&self) -> &'static str {
        self.entry
    }
}

impl CubeEntry for RowLoop {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        let height = Fmt::Kq(self.weight).nr();
        rows_kernel!(
            gemv_rows_blocks::GemvRowsBlocks,
            target,
            self.format,
            height
        )
    }
}

/// [`gemv_rows_brain_float`].
struct BrainFloat;

impl Plugin for BrainFloat {
    fn id(&self) -> &'static str {
        "gemv_rows_bf16"
    }
}

impl CubeEntry for BrainFloat {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        let height = Fmt::Bf16.nr();
        rows_kernel!(gemv_rows_brain_float::GemvRowsBrainFloat, target, height)
    }
}

const fn six_bit(entry: &'static str, tokens: usize) -> SixBit {
    SixBit { entry, tokens }
}

static SIX_BIT: [SixBit; 7] = [
    six_bit("gemv_rows_q6k_2", 2),
    six_bit("gemv_rows_q6k_3", 3),
    six_bit("gemv_rows_q6k_4", 4),
    six_bit("gemv_rows_q6k_5", 5),
    six_bit("gemv_rows_q6k_6", 6),
    six_bit("gemv_rows_q6k_7", 7),
    six_bit("gemv_rows_q6k_8", 8),
];
static FOUR_BIT: RowLoop = RowLoop {
    entry: "gemv_rows_q4k",
    format: Blocks::Four,
    weight: KqFmt::Q4K,
};
static FIVE_BIT: RowLoop = RowLoop {
    entry: "gemv_rows_q5k",
    format: Blocks::Five,
    weight: KqFmt::Q5K,
};
konyok_core::register!(CubeEntryRegistry, SIX_BIT[0]);
konyok_core::register!(CubeEntryRegistry, SIX_BIT[1]);
konyok_core::register!(CubeEntryRegistry, SIX_BIT[2]);
konyok_core::register!(CubeEntryRegistry, SIX_BIT[3]);
konyok_core::register!(CubeEntryRegistry, SIX_BIT[4]);
konyok_core::register!(CubeEntryRegistry, SIX_BIT[5]);
konyok_core::register!(CubeEntryRegistry, SIX_BIT[6]);
konyok_core::register!(CubeEntryRegistry, FOUR_BIT);
/// The rows of a Q8_0 weight as the expert kernels sum them ([`Blocks::Eight`]), not as `q_gemvt_q8`.
static EIGHT_BIT: RowLoop = RowLoop {
    entry: EIGHT_BIT_TILES,
    format: Blocks::Eight,
    weight: KqFmt::Q8_0,
};
pub(crate) const EIGHT_BIT_TILES: &str = "gemv_rows_q8_tiles";
konyok_core::register!(CubeEntryRegistry, FIVE_BIT);
konyok_core::register!(CubeEntryRegistry, EIGHT_BIT);
konyok_core::register!(CubeEntryRegistry, BrainFloat);
