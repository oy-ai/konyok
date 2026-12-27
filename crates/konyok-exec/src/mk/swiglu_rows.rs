// SPDX-License-Identifier: Apache-2.0

//! The SwiGLU of a decode call's routed experts and of its shared expert in one launch, as a `#[cube]`
//! kernel. A slice of the grid runs one routed (row, slot) pair, or one row through the shared expert,
//! or every row of the call, so the shared weights are read once. A row has the bits of its own one-row
//! launch (`q_glu2_<routed>_<shared>`, whose kernel this is too).

use super::attn_rows::{entries, index_word};
use super::gemv_rows::{Blocks, THREADS, block_tiles};
use super::tile_dot::{Quad, Tile};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::metal::fmt::{Fmt, NSG};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;
use konyok_quant::cube::kq::KqFmt;

/// Stores `silu(gate) * up` of a tile's rows from `out[at + first_row]`, those of the next of `tokens`
/// input rows `stride` further.
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_gated(
    gate: &Array<f32>,
    up: &Array<f32>,
    out: &mut [f32],
    at: usize,
    stride: usize,
    rows: usize,
    first_row: usize,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    if UNIT_POS_PLANE == 0 {
        #[unroll]
        for line in 0..height {
            if first_row + line < rows {
                #[unroll]
                for token in 0..tokens {
                    let place = line * tokens + token;
                    let value = gate[place];
                    out[at + token * stride + first_row + line] =
                        value / (1.0f32 + (-value).exp()) * up[place];
                }
            }
        }
    }
}

/// Where the gate and up tiles of one expert and its input rows are: the values of a row, the rows, the
/// first row of the tile, the first input row's first quad and the quads to the next input row's, then
/// the first half word and the bytes per row of each weight, and the values from an output row to the
/// next.
#[derive(CubeType, Clone, Copy)]
pub(crate) struct Gated {
    pub columns: usize,
    pub rows: usize,
    pub first_row: usize,
    pub from: usize,
    pub stride: usize,
    pub gate_origin: usize,
    pub gate_row_bytes: usize,
    pub up_origin: usize,
    pub up_row_bytes: usize,
    pub out_stride: usize,
}

/// The SwiGLU of one tile for `tokens` input rows, stored from `out[at + first_row]`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_tile(
    gate_weight: &[u16],
    up_weight: &[u16],
    input: &[Quad],
    out: &mut [f32],
    at: usize,
    place: &Gated,
    #[comptime] format: Blocks,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    let mut gate = Array::<f32>::new(height * tokens);
    let mut up = Array::<f32>::new(height * tokens);
    let stride = place.stride;
    let gate_tile = Tile {
        origin: place.gate_origin,
        columns: place.columns,
        rows: place.rows,
        row_bytes: place.gate_row_bytes,
        first_row: place.first_row,
        from: place.from,
    };
    block_tiles(
        gate_weight,
        input,
        &mut gate,
        &gate_tile,
        stride,
        format,
        height,
        tokens,
    );
    let up_tile = Tile {
        origin: place.up_origin,
        columns: place.columns,
        rows: place.rows,
        row_bytes: place.up_row_bytes,
        first_row: place.first_row,
        from: place.from,
    };
    block_tiles(
        up_weight, input, &mut up, &up_tile, stride, format, height, tokens,
    );
    store_gated(
        &gate,
        &up,
        out,
        at,
        place.out_stride,
        place.rows,
        place.first_row,
        height,
        tokens,
    );
}

/// The shared expert's rows of a tile for `tokens` rows of the call from `first` on, by the words of
/// [`swiglu_rows`].
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_shared(
    gate_weight: &[u16],
    up_weight: &[u16],
    input: &[Quad],
    out: &mut [f32],
    info: &[u64],
    first_row: usize,
    first: usize,
    tokens: usize,
    #[comptime] format: Blocks,
    #[comptime] height: usize,
) {
    let columns = index_word(info, 0);
    let rows = index_word(info, 1);
    for token in first..first + tokens {
        let place = Gated {
            columns,
            rows,
            first_row,
            from: token * (columns / 4),
            stride: 0usize,
            gate_origin: 0usize,
            gate_row_bytes: index_word(info, 7),
            up_origin: 0usize,
            up_row_bytes: index_word(info, 8),
            out_stride: 0usize,
        };
        let at = token * rows;
        gated_tile(
            gate_weight,
            up_weight,
            input,
            out,
            at,
            &place,
            format,
            height,
            1usize,
        );
    }
}

/// The routed (row, slot) pairs (`chosen[pair]` of row `pair / slots`) into `out[pair]`, the shared
/// expert's rows into `shared_out[token]`. The words: columns, rows, bytes per routed gate and up row,
/// bytes per expert of each, slots, bytes per shared gate and up row, routed pairs, rows of the call
/// (read only with `once`). Grid: with `once` (tiles, 1, 1 + pairs), the first slice for every row of
/// the shared expert; without (tiles, 1, pairs + rows of the call).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn swiglu_rows(
    gate_weight: &[u16],
    up_weight: &[u16],
    input: &[Quad],
    chosen: &[i32],
    out: &mut [f32],
    shared_gate: &[u16],
    shared_up: &[u16],
    shared_out: &mut [f32],
    info: &[u64],
    #[comptime] routed_format: Blocks,
    #[comptime] shared_format: Blocks,
    #[comptime] height: usize,
    #[comptime] once: bool,
) {
    let columns = index_word(info, 0);
    let rows = index_word(info, 1);
    let first_row = (CUBE_POS_X as usize * NSG + PLANE_POS as usize) * height;
    if first_row < rows {
        let slice = CUBE_POS_Z as usize;
        let pairs = index_word(info, 9);
        let mut routed = slice < pairs;
        let mut pair = slice;
        let mut token = slice - pairs;
        let mut tokens = 1usize;
        if comptime!(once) {
            routed = slice > 0;
            pair = slice - 1;
            token = 0usize;
            tokens = index_word(info, 10);
        }
        if routed {
            let expert = usize::cast_from(chosen[pair]);
            let place = Gated {
                columns,
                rows,
                first_row,
                from: pair / index_word(info, 6) * (columns / 4),
                stride: 0usize,
                gate_origin: expert * (index_word(info, 4) / 2),
                gate_row_bytes: index_word(info, 2),
                up_origin: expert * (index_word(info, 5) / 2),
                up_row_bytes: index_word(info, 3),
                out_stride: 0usize,
            };
            let at = pair * rows;
            gated_tile(
                gate_weight,
                up_weight,
                input,
                out,
                at,
                &place,
                routed_format,
                height,
                1usize,
            );
        } else {
            gated_shared(
                shared_gate,
                shared_up,
                input,
                shared_out,
                info,
                first_row,
                token,
                tokens,
                shared_format,
                height,
            );
        }
    }
}

const FOUR_BIT: &str = "swiglu_shared_rows_q4k_q8";
const FIVE_BIT: &str = "swiglu_shared_rows_q5k_q8";

/// The pipeline that reads a `shared` expert's weights once, beside `routed` experts (`None`: no such
/// kernel).
pub(crate) fn entry(routed: Fmt, shared: Fmt) -> Option<&'static str> {
    match (routed, shared) {
        (Fmt::Kq(KqFmt::Q4K), Fmt::Kq(KqFmt::Q8_0)) => Some(FOUR_BIT),
        (Fmt::Kq(KqFmt::Q5K), Fmt::Kq(KqFmt::Q8_0)) => Some(FIVE_BIT),
        _ => None,
    }
}

/// Weight rows of a tile of `routed` experts beside a Q8_0 shared one.
fn height(routed: KqFmt) -> usize {
    Fmt::Kq(routed).nr().min(Fmt::Kq(KqFmt::Q8_0).nr())
}

entries! {
    THREADS as u32;
    FourBit = FOUR_BIT, swiglu_rows::SwigluRows,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer],
        (Blocks::Four, Blocks::Eight, height(KqFmt::Q4K), true);
    FiveBit = FIVE_BIT, swiglu_rows::SwigluRows,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer],
        (Blocks::Five, Blocks::Eight, height(KqFmt::Q5K), true);
}
