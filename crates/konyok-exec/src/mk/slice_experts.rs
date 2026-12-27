// SPDX-License-Identifier: Apache-2.0

//! The routed experts of a call and its shared expert with one (row, slot) pair or one row per slice
//! of the grid, as `#[cube]` kernels under the names and launches of `q_glu2_<routed>_<shared>` and
//! `q_down_<routed>_<shared>`. The tiles are those of [`super::gemv_rows`].

use super::attn_rows::{index_word, kernel_on};
use super::down_rows::{add_share, routed_tile};
use super::gemv_rows::{Blocks, THREADS, block_tile};
use super::swiglu_rows::swiglu_rows;
use super::tile_dot::{Quad, Tile};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::metal::fmt::{Fmt, NSG};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;
use konyok_quant::cube::kq::KqFmt;

/// `out[token] = sum_s shares[pair] * W[chosen[pair]] input[pair] + shared_gate[token] * S
/// shared_input[token]` with `pair = token * slots + s`. The words: columns, rows, bytes per routed
/// row, bytes per expert, slots, shared columns, bytes per shared row. Grid: (tiles, 1, rows of the
/// call).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn down_slices(
    weight: &[u16],
    input: &[Quad],
    chosen: &[i32],
    shares: &[f32],
    shared_weight: &[u16],
    shared_input: &[Quad],
    shared_gate: &[f32],
    out: &mut [f32],
    info: &[u64],
    #[comptime] routed_format: Blocks,
    #[comptime] shared_format: Blocks,
    #[comptime] height: usize,
) {
    let rows = index_word(info, 1);
    let slots = index_word(info, 4);
    let first_row = (CUBE_POS_X as usize * NSG + PLANE_POS as usize) * height;
    if first_row < rows {
        let token = CUBE_POS_Z as usize;
        let mut sums = Array::<f32>::new(height);
        let mut totals = Array::<f32>::new(height);
        #[unroll]
        for line in 0..height {
            totals[line] = 0.0f32;
        }
        for slot in 0..slots {
            let pair = token * slots + slot;
            let tile = routed_tile(chosen, info, pair, first_row);
            block_tile(weight, input, &mut sums, &tile, routed_format, height);
            add_share(&sums, &mut totals, shares[pair], slot, height);
        }
        let tile = Tile {
            origin: 0usize,
            columns: index_word(info, 5),
            rows,
            row_bytes: index_word(info, 6),
            first_row,
            from: token * (index_word(info, 5) / 4),
        };
        block_tile(
            shared_weight,
            shared_input,
            &mut sums,
            &tile,
            shared_format,
            height,
        );
        if UNIT_POS_PLANE == 0 {
            let gate = shared_gate[token];
            let at = token * rows + first_row;
            #[unroll]
            for line in 0..height {
                if first_row + line < rows {
                    out[at + line] = fma(sums[line], gate, totals[line]);
                }
            }
        }
    }
}

/// Which of the two kernels.
#[derive(Clone, Copy)]
enum Part {
    Swiglu,
    Down,
}

/// A kernel of this file for the formats of the routed experts and of the shared one.
struct Experts {
    entry: &'static str,
    part: Part,
    routed: KqFmt,
    shared: KqFmt,
}

/// The tile body of `format` (one of the four the tiles are written for).
fn blocks(format: KqFmt) -> Blocks {
    match format {
        KqFmt::Q4K => Blocks::Four,
        KqFmt::Q5K => Blocks::Five,
        KqFmt::Q6K => Blocks::Six,
        _ => Blocks::Eight,
    }
}

impl Plugin for Experts {
    fn id(&self) -> &'static str {
        self.entry
    }
}

/// `$kernel` with its nine buffers.
macro_rules! nine_buffers {
    ($kernel:path, $target:ident, $($fixed:expr),+) => {
        kernel_on!(
            $kernel,
            THREADS as u32,
            $target,
            [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer],
            $($fixed),+
        )
    };
}

impl CubeEntry for Experts {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        let height = Fmt::Kq(self.routed).nr().min(Fmt::Kq(self.shared).nr());
        let (routed, shared) = (blocks(self.routed), blocks(self.shared));
        match self.part {
            Part::Swiglu => {
                nine_buffers!(
                    swiglu_rows::SwigluRows,
                    target,
                    routed,
                    shared,
                    height,
                    false
                )
            }
            Part::Down => nine_buffers!(down_slices::DownSlices, target, routed, shared, height),
        }
    }
}

/// Registers both kernels of every pair of formats: routed, shared, the entry names.
macro_rules! experts {
    ($($routed:ident $shared:ident $swiglu:literal $down:literal;)+) => {$(
        const _: () = {
            static SWIGLU: Experts = Experts {
                entry: $swiglu,
                part: Part::Swiglu,
                routed: KqFmt::$routed,
                shared: KqFmt::$shared,
            };
            static DOWN: Experts = Experts {
                entry: $down,
                part: Part::Down,
                routed: KqFmt::$routed,
                shared: KqFmt::$shared,
            };
            konyok_core::register!(CubeEntryRegistry, SWIGLU);
            konyok_core::register!(CubeEntryRegistry, DOWN);
        };
    )+};
}

experts! {
    Q8_0 Q8_0 "q_glu2_q8_q8" "q_down_q8_q8";
    Q8_0 Q4K "q_glu2_q8_q4k" "q_down_q8_q4k";
    Q8_0 Q5K "q_glu2_q8_q5k" "q_down_q8_q5k";
    Q8_0 Q6K "q_glu2_q8_q6k" "q_down_q8_q6k";
    Q4K Q8_0 "q_glu2_q4k_q8" "q_down_q4k_q8";
    Q4K Q4K "q_glu2_q4k_q4k" "q_down_q4k_q4k";
    Q4K Q5K "q_glu2_q4k_q5k" "q_down_q4k_q5k";
    Q4K Q6K "q_glu2_q4k_q6k" "q_down_q4k_q6k";
    Q5K Q8_0 "q_glu2_q5k_q8" "q_down_q5k_q8";
    Q5K Q4K "q_glu2_q5k_q4k" "q_down_q5k_q4k";
    Q5K Q5K "q_glu2_q5k_q5k" "q_down_q5k_q5k";
    Q5K Q6K "q_glu2_q5k_q6k" "q_down_q5k_q6k";
    Q6K Q8_0 "q_glu2_q6k_q8" "q_down_q6k_q8";
    Q6K Q4K "q_glu2_q6k_q4k" "q_down_q6k_q4k";
    Q6K Q5K "q_glu2_q6k_q5k" "q_down_q6k_q5k";
    Q6K Q6K "q_glu2_q6k_q6k" "q_down_q6k_q6k";
}
