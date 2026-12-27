// SPDX-License-Identifier: Apache-2.0

//! The routed experts of a decode call of many rows, as `#[cube]` kernels: two rows that chose the same
//! expert run over its weight tiles together, so a tile is decoded once for both. [`couple_pairs`] lists
//! the (row, slot) pairs by expert. A row has the bits of its own one-row launches
//! (`q_glu2_<routed>_<shared>`, `q_down_<routed>_<shared>`).

use super::attn_rows::{entries, index_word, kernel_on};
use super::down_rows::{Pick, split_tile};
use super::gemv_rows::{Blocks, THREADS, block_tiles};
use super::swiglu_rows::{Gated, gated_shared, gated_tile};
use super::tile_dot::{Quad, Tile};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::metal::fmt::{Fmt, NSG};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;
use konyok_quant::cube::kq::KqFmt;

/// Units of a cube of [`couple_pairs`] and [`add_experts`].
const LINE: usize = 256;

/// Lists the pairs by their expert (`chosen`), those of an expert in their own order, as `4 * pair +
/// count`: `count` is 2 for a pair that also stands for the next one, 0 for that next one, and 1 for a
/// last pair on its own. A unit places one pair. Word: the pairs. Grid: (cubes of [`LINE`] pairs, 1, 1).
#[cube(launch_unchecked)]
#[allow(clippy::needless_range_loop)]
fn couple_pairs(chosen: &[i32], couples: &mut [u32], info: &[u64]) {
    let pairs = index_word(info, 0);
    let pair = CUBE_POS_X as usize * LINE + UNIT_POS as usize;
    if pair < pairs {
        let expert = chosen[pair];
        let mut below = 0u32;
        let mut before = 0u32;
        let mut alike = 0u32;
        for other in 0..pairs {
            let choice = chosen[other];
            below += u32::cast_from(choice < expert);
            let same = u32::cast_from(choice == expert);
            alike += same;
            before += select(other < pair, same, 0u32);
        }
        let leads = 1u32 + u32::cast_from(before + 1 < alike);
        let count = select(before & 1 == 0, leads, 0u32);
        couples[(below + before) as usize] = 4 * pair as u32 + count;
    }
}

/// The SwiGLU of the `tokens` pairs of one expert from place `at` of `couples` on.
#[cube]
#[allow(clippy::too_many_arguments)]
fn gated_pairs(
    gate_weight: &[u16],
    up_weight: &[u16],
    input: &[Quad],
    chosen: &[i32],
    couples: &[u32],
    out: &mut [f32],
    info: &[u64],
    at: usize,
    first_row: usize,
    #[comptime] format: Blocks,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    let columns = index_word(info, 0);
    let rows = index_word(info, 1);
    let slots = index_word(info, 6);
    let pair = (couples[at] / 4) as usize;
    let last = (couples[at + tokens - 1] / 4) as usize;
    let expert = usize::cast_from(chosen[pair]);
    let place = Gated {
        columns,
        rows,
        first_row,
        from: pair / slots * (columns / 4),
        stride: (last / slots - pair / slots) * (columns / 4),
        gate_origin: expert * (index_word(info, 4) / 2),
        gate_row_bytes: index_word(info, 2),
        up_origin: expert * (index_word(info, 5) / 2),
        up_row_bytes: index_word(info, 3),
        out_stride: (last - pair) * rows,
    };
    let to = pair * rows;
    gated_tile(
        gate_weight,
        up_weight,
        input,
        out,
        to,
        &place,
        format,
        height,
        tokens,
    );
}

/// The gate and up products of every pair into `out[pair]` and those of the shared expert for every
/// row of the call into `shared_out[token]`. The words: those of `swiglu_rows`. Grid: (tiles, 1,
/// 1 + pairs), the first slice for the shared expert, then one per place of `couples`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_experts(
    gate_weight: &[u16],
    up_weight: &[u16],
    input: &[Quad],
    chosen: &[i32],
    couples: &[u32],
    out: &mut [f32],
    shared_gate: &[u16],
    shared_up: &[u16],
    shared_out: &mut [f32],
    info: &[u64],
    #[comptime] format: Blocks,
    #[comptime] height: usize,
) {
    let rows = index_word(info, 1);
    let first_row = (CUBE_POS_X as usize * NSG + PLANE_POS as usize) * height;
    if first_row < rows {
        if CUBE_POS_Z == 0 {
            gated_shared(
                shared_gate,
                shared_up,
                input,
                shared_out,
                info,
                first_row,
                0usize,
                index_word(info, 10),
                Blocks::Eight,
                height,
            );
        } else {
            let at = CUBE_POS_Z as usize - 1;
            let count = couples[at] % 4;
            if count == 2 {
                gated_pairs(
                    gate_weight,
                    up_weight,
                    input,
                    chosen,
                    couples,
                    out,
                    info,
                    at,
                    first_row,
                    format,
                    height,
                    2usize,
                );
            } else if count == 1 {
                gated_pairs(
                    gate_weight,
                    up_weight,
                    input,
                    chosen,
                    couples,
                    out,
                    info,
                    at,
                    first_row,
                    format,
                    height,
                    1usize,
                );
            }
        }
    }
}

/// The output products of the `tokens` pairs of one expert from place `at` of `couples` on.
#[cube]
#[allow(clippy::too_many_arguments)]
fn projected_pairs(
    weight: &[u16],
    input: &[Quad],
    chosen: &[i32],
    couples: &[u32],
    out: &mut [f32],
    info: &[u64],
    at: usize,
    first_row: usize,
    #[comptime] format: Blocks,
    #[comptime] height: usize,
    #[comptime] parts: usize,
    #[comptime] tokens: usize,
) {
    let columns = index_word(info, 0);
    let rows = index_word(info, 1);
    let pair = (couples[at] / 4) as usize;
    let next = (couples[at + tokens - 1] / 4) as usize - pair;
    let tile = Tile {
        origin: usize::cast_from(chosen[pair]) * (index_word(info, 3) / 2),
        columns,
        rows,
        row_bytes: index_word(info, 2),
        first_row,
        from: pair * (columns / 4),
    };
    let stride = next * (columns / 4);
    let mut sums = Array::<f32>::new(height * parts * tokens);
    if comptime!(parts > 1) {
        split_tile(
            weight, input, &mut sums, &tile, stride, format, height, parts, tokens,
        );
    } else {
        block_tiles(
            weight, input, &mut sums, &tile, stride, format, height, tokens,
        );
    }
    if UNIT_POS_PLANE == 0 {
        #[unroll]
        for line in 0..height * parts {
            if first_row + line < rows {
                #[unroll]
                for token in 0..tokens {
                    out[(pair + token * next) * rows + first_row + line] =
                        sums[line * tokens + token];
                }
            }
        }
    }
}

/// `out[pair] = W[expert of pair] input[pair]` for every pair. The words: columns, rows, bytes per
/// row, bytes per expert. Grid: (tiles, 1, places of `couples`); a tile has `parts * height` rows per plane.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn project_experts(
    weight: &[u16],
    input: &[Quad],
    chosen: &[i32],
    couples: &[u32],
    out: &mut [f32],
    info: &[u64],
    #[comptime] format: Blocks,
    #[comptime] height: usize,
    #[comptime] parts: usize,
) {
    let lines = comptime!(height * parts);
    let first_row = (CUBE_POS_X as usize * NSG + PLANE_POS as usize) * lines;
    if first_row < index_word(info, 1) {
        let at = CUBE_POS_Z as usize;
        let count = couples[at] % 4;
        if count == 2 {
            projected_pairs(
                weight, input, chosen, couples, out, info, at, first_row, format, height, parts,
                2usize,
            );
        } else if count == 1 {
            projected_pairs(
                weight, input, chosen, couples, out, info, at, first_row, format, height, parts,
                1usize,
            );
        }
    }
}

/// `out[token] = sum_s shares[pair] * products[pair] + shared_gate[token] * out[token]` with `pair =
/// token * slots + s`; `out` holds the shared expert's output. The words: values per row, slots.
/// Grid: (lines of [`LINE`] values, tokens, 1).
#[cube(launch_unchecked)]
fn add_experts(
    products: &[f32],
    shares: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    info: &[u64],
) {
    let rows = index_word(info, 0);
    let slots = index_word(info, 1);
    let token = CUBE_POS_Y as usize;
    let line = CUBE_POS_X as usize * LINE + UNIT_POS as usize;
    if line < rows {
        let first = token * slots;
        let mut total = products[first * rows + line] * shares[first];
        for slot in 1..slots {
            let pair = first + slot;
            total = fma(products[pair * rows + line], shares[pair], total);
        }
        let at = token * rows + line;
        out[at] = fma(out[at], shared_gate[token], total);
    }
}

/// Entry of [`couple_pairs`].
pub(crate) const COUPLE: &str = "couple_pairs";
/// Entry of [`add_experts`].
pub(crate) const ADD: &str = "add_experts";

entries! {
    LINE as u32;
    CouplePairs = COUPLE, couple_pairs::CouplePairs, [buffer, buffer, buffer];
    AddExperts = ADD, add_experts::AddExperts, [buffer, buffer, buffer, buffer, buffer];
}

const GATE_FOUR: &str = "gate_experts_q4k_q8";
const GATE_FIVE: &str = "gate_experts_q5k_q8";

/// The entry of [`gate_experts`] for `routed` experts beside a `shared` one (`None`: no such kernel).
pub(crate) fn gate_entry(routed: Fmt, shared: Fmt) -> Option<&'static str> {
    match (routed, shared) {
        (Fmt::Kq(KqFmt::Q4K), Fmt::Kq(KqFmt::Q8_0)) => Some(GATE_FOUR),
        (Fmt::Kq(KqFmt::Q5K), Fmt::Kq(KqFmt::Q8_0)) => Some(GATE_FIVE),
        _ => None,
    }
}

/// The entry of [`project_experts`] with the tiles of `pick`.
pub(crate) fn project_entry(pick: Pick) -> Option<&'static str> {
    PROJECTIONS
        .iter()
        .find(|kernel| kernel.format == pick.format && kernel.parts == pick.parts)
        .map(|kernel| kernel.entry)
}

/// Weight rows of a tile of `routed` experts beside a Q8_0 shared one.
fn height(routed: KqFmt) -> usize {
    Fmt::Kq(routed).nr().min(Fmt::Kq(KqFmt::Q8_0).nr())
}

struct Gate {
    entry: &'static str,
    format: Blocks,
    weight: KqFmt,
}

impl Plugin for Gate {
    fn id(&self) -> &'static str {
        self.entry
    }
}

impl CubeEntry for Gate {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        kernel_on!(
            gate_experts::GateExperts,
            THREADS as u32,
            target,
            [
                buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer
            ],
            self.format,
            height(self.weight)
        )
    }
}

struct Projection {
    entry: &'static str,
    format: Blocks,
    weight: KqFmt,
    parts: usize,
}

impl Plugin for Projection {
    fn id(&self) -> &'static str {
        self.entry
    }
}

impl CubeEntry for Projection {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        kernel_on!(
            project_experts::ProjectExperts,
            THREADS as u32,
            target,
            [buffer, buffer, buffer, buffer, buffer, buffer],
            self.format,
            height(self.weight),
            self.parts
        )
    }
}

const fn projection(
    entry: &'static str,
    format: Blocks,
    weight: KqFmt,
    parts: usize,
) -> Projection {
    Projection {
        entry,
        format,
        weight,
        parts,
    }
}

static GATE_FOUR_BIT: Gate = Gate {
    entry: GATE_FOUR,
    format: Blocks::Four,
    weight: KqFmt::Q4K,
};
static GATE_FIVE_BIT: Gate = Gate {
    entry: GATE_FIVE,
    format: Blocks::Five,
    weight: KqFmt::Q5K,
};
konyok_core::register!(CubeEntryRegistry, GATE_FOUR_BIT);
konyok_core::register!(CubeEntryRegistry, GATE_FIVE_BIT);

/// Registers the projections and lists them.
macro_rules! projections {
    ($($name:ident = $entry:literal, $format:ident, $weight:ident, $parts:literal;)+) => {
        $(
            static $name: Projection =
                projection($entry, Blocks::$format, KqFmt::$weight, $parts);
            konyok_core::register!(CubeEntryRegistry, $name);
        )+
        static PROJECTIONS: &[&Projection] = &[$(&$name),+];
    };
}

projections! {
    FOUR_WHOLE = "project_experts_q4k", Four, Q4K, 1;
    FOUR_HALVES = "project_experts_q4k_2", Four, Q4K, 2;
    FOUR_QUARTERS = "project_experts_q4k_4", Four, Q4K, 4;
    FIVE_WHOLE = "project_experts_q5k", Five, Q5K, 1;
    FIVE_HALVES = "project_experts_q5k_2", Five, Q5K, 2;
    FIVE_QUARTERS = "project_experts_q5k_4", Five, Q5K, 4;
    SIX_WHOLE = "project_experts_q6k", Six, Q6K, 1;
    SIX_HALVES = "project_experts_q6k_2", Six, Q6K, 2;
    SIX_QUARTERS = "project_experts_q6k_4", Six, Q6K, 4;
}
