// SPDX-License-Identifier: Apache-2.0

//! The prefill's elementwise steps and small reductions as `#[cube]` kernels under the names of
//! their MSL twins (`msl/q_moe_pre.rs`): copies, copies, half conversions, activations, the sum of split-K
//! partials, the rows of each expert, the expert-sorted tiles and the weighted sum of a token's experts. Buffers, words and
//! grids are the MSL kernels'.

use super::attn_rows::{entries, float_word, index_word};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use half::f16;
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Units of a cube.
const THREADS: u32 = 256;
/// Planes of a cube that sorts rows.
const BUCKET_PLANES: usize = THREADS as usize / 32;
/// Units and planes of the tile list.
const TILE_THREADS: u32 = 1024;
const TILE_PLANES: usize = 32;

/// Entry of the kernel that sorts rows by expert, `konyok_quant::cube::moe::MAP_SRC`.
pub(crate) const BUCKETS: &str = "bucket_experts";

/// The element of this unit along the grid's first axis.
#[cube]
fn element() -> usize {
    CUBE_POS_X as usize * THREADS as usize + UNIT_POS as usize
}

#[cube]
fn silu(value: f32) -> f32 {
    value / (1.0f32 + (-value).exp())
}

/// Words: values.
#[cube(launch_unchecked)]
fn copy_values(source: &[f32], target: &mut [f32], info: &[u64]) {
    let at = element();
    if at < index_word(info, 0) {
        target[at] = source[at];
    }
}

/// `values = silu(values * scale)`. Words: values, scale.
#[cube(launch_unchecked)]
fn activate(values: &mut [f32], info: &[u64]) {
    let at = element();
    if at < index_word(info, 0) {
        values[at] = silu(values[at] * float_word(info, 1));
    }
}

/// Words: values per row, rows, values from row to row of `source`.
#[cube(launch_unchecked)]
fn to_half(source: &[f32], target: &mut [f16], info: &[u64]) {
    let width = index_word(info, 0);
    let row = CUBE_POS_Y as usize;
    let at = element();
    if at < width {
        target[row * width + at] = f16::cast_from(source[row * index_word(info, 2) + at]);
    }
}

/// The rows `picks` of `source`. Words: values per row.
#[cube(launch_unchecked)]
fn gather_half(source: &[f32], picks: &[i32], target: &mut [f16], info: &[u64]) {
    let width = index_word(info, 0);
    let row = CUBE_POS_Y as usize;
    let at = element();
    if at < width {
        target[row * width + at] = f16::cast_from(source[picks[row] as usize * width + at]);
    }
}

/// `silu(gate) * up` into `halves` (word 1 is 0) or `floats`. Words: values, whether `f32`.
#[cube(launch_unchecked)]
fn gated(gate: &[f32], up: &[f32], halves: &mut [f16], floats: &mut [f32], info: &[u64]) {
    let at = element();
    if at < index_word(info, 0) {
        let value = silu(gate[at]) * up[at];
        if info[1] == 0 {
            halves[at] = f16::cast_from(value);
        } else {
            floats[at] = value;
        }
    }
}

/// [`gated`] of rows that hold the gate and then the up values. Words: values of a half row, values.
#[cube(launch_unchecked)]
fn gated_pairs(pairs: &[f32], out: &mut [f32], info: &[u64]) {
    let at = element();
    if at < index_word(info, 1) {
        let width = index_word(info, 0);
        let first = at / width * 2 * width + at % width;
        out[at] = silu(pairs[first]) * pairs[first + width];
    }
}

/// The sum of the split-K partials, activated when word 3 is set. Words: values per row, rows,
/// parts, -, scale.
#[cube(launch_unchecked)]
fn sum_parts(parts: &[f32], out: &mut [f32], info: &[u64]) {
    let width = index_word(info, 0);
    let rows = index_word(info, 1);
    let row = CUBE_POS_Y as usize;
    let at = element();
    if at < width {
        let mut total = 0.0f32;
        for part in 0..index_word(info, 2) {
            total += parts[(part * rows + row) * width + at];
        }
        if info[3] != 0 {
            total = silu(total * float_word(info, 4));
        }
        out[row * width + at] = total;
    }
}

/// `out = sum of weights * expert rows + shared gate * shared row`. Words: values per row, experts
/// per token.
#[cube(launch_unchecked)]
fn combine_experts(
    routed: &[f32],
    places: &[i32],
    weights: &[f32],
    shared: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    info: &[u64],
) {
    let width = index_word(info, 0);
    let experts = index_word(info, 1);
    let row = CUBE_POS_Y as usize;
    let at = element();
    if at < width {
        let mut total = 0.0f32;
        for expert in 0..experts {
            let pick = row * experts + expert;
            total += routed[places[pick] as usize * width + at] * weights[pick];
        }
        out[row * width + at] = total + shared[row * width + at] * shared_gate[row];
    }
}

/// The tiles of every expert's rows: `tiles[0]` how many, then from word 2 on (expert, first row)
/// pairs in expert order. One cube, a unit per expert. Words: experts, rows per tile.
#[cube(launch_unchecked)]
fn list_tiles(table: &[u32], tiles: &mut [u32], info: &[u64]) {
    let mut sums = Shared::<[u32]>::new_slice(TILE_PLANES);
    let unit = UNIT_POS as usize;
    let plane = PLANE_POS as usize;
    let height = index_word(info, 1) as u32;
    let mut rows = 0u32;
    if unit < index_word(info, 0) {
        rows = table[3 * unit + 2];
    }
    let count = rows.div_ceil(height);
    let before = plane_exclusive_sum(count);
    let whole = plane_sum(count);
    if UNIT_POS_PLANE == 0 {
        sums[plane] = whole;
    }
    sync_cube();
    let mut first = before;
    let mut total = 0u32;
    for other in 0..TILE_PLANES {
        let part = sums[other];
        if other < plane {
            first += part;
        }
        total += part;
    }
    for tile in 0..count {
        let at = 2 * (first + tile) as usize;
        tiles[at + 2] = unit as u32;
        tiles[at + 3] = tile * height;
    }
    if unit == 0 {
        tiles[0] = total;
    }
}

/// Sorts the chosen (token, choice) rows by expert: cube e counts the rows of the experts below e
/// and of e, then writes e's rows in order. `table`: expert, first bucketed row, row count.
/// `source_rows`: the token of each bucketed row; `inverse`: the bucketed row of each choice. Words:
/// rows, experts, choices per token.
#[cube(launch_unchecked)]
#[allow(clippy::needless_range_loop)]
fn bucket_experts(
    choices: &[i32],
    source_rows: &mut [i32],
    inverse: &mut [i32],
    table: &mut [u32],
    info: &[u64],
) {
    let mut below = Shared::<[u32]>::new_slice(BUCKET_PLANES);
    let mut equal = Shared::<[u32]>::new_slice(BUCKET_PLANES);
    let rows = index_word(info, 0);
    let expert = CUBE_POS_X as i32;
    let share = rows.div_ceil(THREADS as usize);
    let unit = UNIT_POS as usize;
    let first = min(unit * share, rows);
    let end = min(first + share, rows);
    let mut less = 0u32;
    let mut own = 0u32;
    for row in first..end {
        let choice = choices[row];
        less += u32::cast_from(choice < expert);
        own += u32::cast_from(choice == expert);
    }
    let ahead = plane_exclusive_sum(own);
    let plane_less = plane_sum(less);
    let plane_own = plane_sum(own);
    if UNIT_POS_PLANE == 0 {
        below[PLANE_POS as usize] = plane_less;
        equal[PLANE_POS as usize] = plane_own;
    }
    sync_cube();
    let mut start = 0u32;
    let mut count = 0u32;
    let mut before = 0u32;
    #[unroll]
    for plane in 0..BUCKET_PLANES {
        start += below[plane];
        count += equal[plane];
        before += select(plane < PLANE_POS as usize, equal[plane], 0u32);
    }
    if unit == 0 {
        let place = 3 * CUBE_POS_X as usize;
        table[place] = CUBE_POS_X;
        table[place + 1] = start;
        table[place + 2] = count;
    }
    if own != 0 {
        let mut place = (start + before + ahead) as usize;
        for row in first..end {
            if choices[row] == expert {
                source_rows[place] = (row / index_word(info, 2)) as i32;
                inverse[row] = place as i32;
                place += 1;
            }
        }
    }
}

entries! {
    THREADS;
    CopyValues = "q_copy", copy_values::CopyValues, [buffer, buffer, buffer];
    Activate = "q_act", activate::Activate, [buffer, buffer];
    ToHalf = "q_to_half", to_half::ToHalf, [buffer, buffer, buffer];
    GatherHalf = "q_gather_half", gather_half::GatherHalf, [buffer, buffer, buffer, buffer];
    Gated = "q_swiglu", gated::Gated, [buffer, buffer, buffer, buffer, buffer];
    GatedPairs = "q_swiglu_cat", gated_pairs::GatedPairs, [buffer, buffer, buffer];
    SumParts = "q_splitk_reduce", sum_parts::SumParts, [buffer, buffer, buffer];
    CombineExperts = "q_combine", combine_experts::CombineExperts,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer];
    BucketExperts = BUCKETS, bucket_experts::BucketExperts,
        [buffer, buffer, buffer, buffer, buffer];
}

entries! {
    TILE_THREADS;
    ListTiles = "q_moe_tiles", list_tiles::ListTiles, [buffer, buffer, buffer];
}
