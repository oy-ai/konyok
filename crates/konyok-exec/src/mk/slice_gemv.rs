// SPDX-License-Identifier: Apache-2.0

//! The GEMV of one row per slice of the grid, for one weight or for two that share their input, as
//! `#[cube]` kernels under the names and launches of `q_gemv_<format>` and `q_gemv2_<format>`. A
//! tile is that of [`super::gemv_rows`].

use super::attn_rows::{entries, index_word};
use super::gemv_rows::{
    Blocks, THREADS, block_tile, brain_float_row, brain_float_sums, store_rows,
};
use super::tile_dot::{Quad, Tile};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::metal::fmt::{Fmt, NSG};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;
use konyok_quant::cube::kq::KqFmt;

/// Weight rows of a tile of `format`.
fn height(format: Blocks) -> usize {
    match format {
        Blocks::Four => Fmt::Kq(KqFmt::Q4K).nr(),
        Blocks::Five => Fmt::Kq(KqFmt::Q5K).nr(),
        Blocks::Six => Fmt::Kq(KqFmt::Q6K).nr(),
        Blocks::Eight => Fmt::Kq(KqFmt::Q8_0).nr(),
    }
}

/// Four BF16 weights.
type HalfQuad = Vector<u16, Const<4>>;

/// The words: columns, weight rows, bytes per weight row, values per input row, values per output
/// row, whether it activates, the scale (`f32` bits). Grid: (tiles, 1, rows of the call).
#[cube(launch_unchecked)]
fn slice_blocks(
    weight: &[u16],
    input: &[Quad],
    out: &mut [f32],
    info: &[u64],
    #[comptime] format: Blocks,
    #[comptime] height: usize,
) {
    let rows = index_word(info, 1);
    let first_row = (CUBE_POS_X as usize * NSG + PLANE_POS as usize) * height;
    if first_row < rows {
        let token = CUBE_POS_Z as usize;
        let place = Tile {
            origin: 0usize,
            columns: index_word(info, 0),
            rows,
            row_bytes: index_word(info, 2),
            first_row,
            from: token * (index_word(info, 3) / 4),
        };
        let mut sums = Array::<f32>::new(height);
        block_tile(weight, input, &mut sums, &place, format, height);
        store_rows(&sums, out, info, token, first_row, height, 1usize);
    }
}

/// [`slice_blocks`] for BF16 weights.
#[cube(launch_unchecked)]
fn slice_brain_float(
    weight: &[HalfQuad],
    input: &[Quad],
    out: &mut [f32],
    info: &[u64],
    #[comptime] height: usize,
) {
    let rows = index_word(info, 1);
    let first_row = (CUBE_POS_X as usize * NSG + PLANE_POS as usize) * height;
    if first_row < rows {
        let token = CUBE_POS_Z as usize;
        brain_float_row(weight, input, out, info, token, first_row, height);
    }
}

/// Stores the plane sums of a tile from `out[at + first_row]` on.
#[cube]
fn store_tile(
    sums: &Array<f32>,
    out: &mut [f32],
    at: usize,
    rows: usize,
    first_row: usize,
    #[comptime] height: usize,
) {
    if UNIT_POS_PLANE == 0 {
        #[unroll]
        for line in 0..height {
            if first_row + line < rows {
                out[at + first_row + line] = sums[line];
            }
        }
    }
}

/// Where a cube of a two-weight launch works: whether on the second weight, and the first row of
/// this plane's tile in its weight.
#[cube]
fn pair_place(info: &[u64], #[comptime] height: usize) -> (bool, usize) {
    let cube = CUBE_POS_X as usize;
    let tiles = index_word(info, 5);
    let second = cube >= tiles;
    let tile = select(second, cube - tiles, cube);
    (second, (tile * NSG + PLANE_POS as usize) * height)
}

/// The words: columns, rows of each weight, bytes per row of each weight, tiles of the first weight,
/// values per input row. Grid: (tiles of both, 1, rows of the call).
#[cube(launch_unchecked)]
fn slice_blocks_pair(
    first: &[u16],
    second: &[u16],
    input: &[Quad],
    first_out: &mut [f32],
    second_out: &mut [f32],
    info: &[u64],
    #[comptime] format: Blocks,
    #[comptime] height: usize,
) {
    let (other, first_row) = pair_place(info, height);
    let rows = select(other, index_word(info, 2), index_word(info, 1));
    if first_row < rows {
        let token = CUBE_POS_Z as usize;
        let place = Tile {
            origin: 0usize,
            columns: index_word(info, 0),
            rows,
            row_bytes: select(other, index_word(info, 4), index_word(info, 3)),
            first_row,
            from: token * (index_word(info, 6) / 4),
        };
        let mut sums = Array::<f32>::new(height);
        if other {
            block_tile(second, input, &mut sums, &place, format, height);
            store_tile(&sums, second_out, token * rows, rows, first_row, height);
        } else {
            block_tile(first, input, &mut sums, &place, format, height);
            store_tile(&sums, first_out, token * rows, rows, first_row, height);
        }
    }
}

/// [`slice_blocks_pair`] for BF16 weights.
#[cube(launch_unchecked)]
fn slice_brain_float_pair(
    first: &[HalfQuad],
    second: &[HalfQuad],
    input: &[Quad],
    first_out: &mut [f32],
    second_out: &mut [f32],
    info: &[u64],
    #[comptime] height: usize,
) {
    let (other, first_row) = pair_place(info, height);
    let rows = select(other, index_word(info, 2), index_word(info, 1));
    if first_row < rows {
        let columns = index_word(info, 0);
        let token = CUBE_POS_Z as usize;
        let from = token * (index_word(info, 6) / 4);
        let at = token * rows;
        let mut sums = Array::<f32>::new(height);
        if other {
            let row_bytes = index_word(info, 4);
            brain_float_sums(
                second, input, &mut sums, from, columns, rows, row_bytes, first_row, height,
            );
            store_tile(&sums, second_out, at, rows, first_row, height);
        } else {
            let row_bytes = index_word(info, 3);
            brain_float_sums(
                first, input, &mut sums, from, columns, rows, row_bytes, first_row, height,
            );
            store_tile(&sums, first_out, at, rows, first_row, height);
        }
    }
}

entries! {
    THREADS as u32;
    FourBit = "q_gemv_q4k", slice_blocks::SliceBlocks,
        [buffer, buffer, buffer, buffer], (Blocks::Four, height(Blocks::Four));
    FiveBit = "q_gemv_q5k", slice_blocks::SliceBlocks,
        [buffer, buffer, buffer, buffer], (Blocks::Five, height(Blocks::Five));
    SixBit = "q_gemv_q6k", slice_blocks::SliceBlocks,
        [buffer, buffer, buffer, buffer], (Blocks::Six, height(Blocks::Six));
    BrainFloat = "q_gemv_bf16", slice_brain_float::SliceBrainFloat,
        [buffer, buffer, buffer, buffer], (Fmt::Bf16.nr());
    FourBitPair = "q_gemv2_q4k", slice_blocks_pair::SliceBlocksPair,
        [buffer, buffer, buffer, buffer, buffer, buffer], (Blocks::Four, height(Blocks::Four));
    FiveBitPair = "q_gemv2_q5k", slice_blocks_pair::SliceBlocksPair,
        [buffer, buffer, buffer, buffer, buffer, buffer], (Blocks::Five, height(Blocks::Five));
    SixBitPair = "q_gemv2_q6k", slice_blocks_pair::SliceBlocksPair,
        [buffer, buffer, buffer, buffer, buffer, buffer], (Blocks::Six, height(Blocks::Six));
    BrainFloatPair = "q_gemv2_bf16", slice_brain_float_pair::SliceBrainFloatPair,
        [buffer, buffer, buffer, buffer, buffer, buffer], (Fmt::Bf16.nr());
}
