// SPDX-License-Identifier: Apache-2.0

//! The output projections of a decode call's experts, weighted and summed per row, plus the shared
//! expert's output times its gate, as a `#[cube]` kernel for calls of several sequences. The shared
//! expert's output comes from a launch before it that reads the weight once for all rows. A row has the
//! bits of its own one-row launch (`q_down_<routed>_<shared>`).

use super::attn_rows::{index_word, kernel_on};
use super::gemv_rows::{Blocks, THREADS, block_tile};
use super::tile_dot::{Quad, Tile, five_bit_lane, four_bit_lane, six_bit_lane};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::metal::fmt::{Fmt, NSG};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;
use konyok_quant::cube::kq::KqFmt;

/// The parts a plane's tile splits into when a weight row of `columns` values has fewer 256-value
/// blocks than a plane takes side by side (four).
fn parts(format: Blocks, columns: usize) -> usize {
    match (format, columns / 256) {
        (Blocks::Four | Blocks::Five | Blocks::Six, blocks @ 1..=2) => 4 / blocks,
        _ => 1,
    }
}

/// The plane sums of `parts * height` weight rows from `tile.first_row` on. A lane without a block of
/// its own computes, for the rows `part * height` further down, what the lane with that block computes
/// for the first ones; its sums then move to that lane, so each plane sum adds the same values at the
/// same lanes as [`block_tile`]'s. `tokens` input rows `stride` quads apart share the decoded weights:
/// the sum of row `line` and `token` goes to `sums[line * tokens + token]`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_tile(
    weight: &[u16],
    input: &[Quad],
    sums: &mut Array<f32>,
    tile: &Tile,
    stride: usize,
    #[comptime] format: Blocks,
    #[comptime] height: usize,
    #[comptime] parts: usize,
    #[comptime] tokens: usize,
) {
    let lane = UNIT_POS_PLANE as usize;
    let near = comptime!(if matches!(format, Blocks::Four) {
        8usize
    } else {
        1usize
    });
    let blocks = comptime!(4usize / parts);
    let slot = (lane / near) % 4;
    let part = slot / blocks;
    let acting = lane - part * blocks * near;
    let own = Tile {
        origin: tile.origin,
        columns: tile.columns,
        rows: tile.rows,
        row_bytes: tile.row_bytes,
        first_row: tile.first_row + part * height,
        from: tile.from,
    };
    let mut values = Array::<f32>::new(height * tokens);
    #[unroll]
    for place in 0..height * tokens {
        values[place] = 0.0f32;
    }
    match format {
        Blocks::Four => {
            four_bit_lane(
                weight,
                input,
                &mut values,
                &own,
                stride,
                acting,
                height,
                tokens,
            );
        }
        Blocks::Five => {
            five_bit_lane(
                weight,
                input,
                &mut values,
                &own,
                stride,
                acting,
                height,
                tokens,
            );
        }
        Blocks::Six => six_bit_lane(
            weight,
            input,
            &mut values,
            &own,
            stride,
            acting,
            height,
            tokens,
        ),
        Blocks::Eight => {}
    }
    #[unroll]
    for from in 0..parts {
        let source = (acting + from * blocks * near) as u32;
        #[unroll]
        for place in 0..height * tokens {
            let moved = plane_shuffle(values[place], source);
            sums[from * height * tokens + place] = plane_sum(select(part == 0, moved, 0.0f32));
        }
    }
}

/// The tile from `first_row` on of the expert of `pair` and its input row. The words: columns, rows,
/// bytes per row, bytes per expert.
#[cube]
pub(crate) fn routed_tile(chosen: &[i32], info: &[u64], pair: usize, first_row: usize) -> Tile {
    let columns = index_word(info, 0);
    Tile {
        origin: usize::cast_from(chosen[pair]) * (index_word(info, 3) / 2),
        columns,
        rows: index_word(info, 1),
        row_bytes: index_word(info, 2),
        first_row,
        from: pair * (columns / 4),
    }
}

/// Adds the sums of the expert in `slot` times its share to `totals`.
#[cube]
pub(crate) fn add_share(
    sums: &Array<f32>,
    totals: &mut Array<f32>,
    share: f32,
    slot: usize,
    #[comptime] lines: usize,
) {
    #[unroll]
    for line in 0..lines {
        let added = fma(sums[line], share, totals[line]);
        totals[line] = select(slot == 0, sums[line] * share, added);
    }
}

/// `out[token] = sum_s shares[pair] * W[chosen[pair]] input[pair] + shared_gate[token] * out[token]` with
/// `pair = token * slots + s`; `out` holds the shared expert's output. The words: columns, rows, bytes
/// per row, bytes per expert, slots. Grid: (tiles, 1, tokens); a tile has `parts * height` rows per plane.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn down_rows(
    weight: &[u16],
    input: &[Quad],
    chosen: &[i32],
    shares: &[f32],
    shared_gate: &[f32],
    out: &mut [f32],
    info: &[u64],
    #[comptime] format: Blocks,
    #[comptime] height: usize,
    #[comptime] parts: usize,
) {
    let rows = index_word(info, 1);
    let slots = index_word(info, 4);
    let token = CUBE_POS_Z as usize;
    let lines = comptime!(height * parts);
    let first_row = (CUBE_POS_X as usize * NSG + PLANE_POS as usize) * lines;
    if first_row < rows {
        let mut sums = Array::<f32>::new(lines);
        let mut totals = Array::<f32>::new(lines);
        #[unroll]
        for line in 0..lines {
            totals[line] = 0.0f32;
        }
        for slot in 0..slots {
            let pair = token * slots + slot;
            let tile = routed_tile(chosen, info, pair, first_row);
            if comptime!(parts > 1) {
                split_tile(
                    weight, input, &mut sums, &tile, 0usize, format, height, parts, 1usize,
                );
            } else {
                block_tile(weight, input, &mut sums, &tile, format, height);
            }
            add_share(&sums, &mut totals, shares[pair], slot, lines);
        }
        let at = token * rows + first_row;
        let gate = shared_gate[token];
        if UNIT_POS_PLANE == 0 {
            #[unroll]
            for line in 0..lines {
                if first_row + line < rows {
                    out[at + line] = fma(out[at + line], gate, totals[line]);
                }
            }
        }
    }
}

/// A pipeline of [`down_rows`] and the weight rows of one of its planes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pick {
    pub entry: &'static str,
    pub lines: usize,
    pub format: Blocks,
    pub parts: usize,
}

/// The pipeline for `routed` experts of `columns` values per row beside a `shared` one (`None`: no
/// such kernel).
pub(crate) fn pick(routed: Fmt, shared: Fmt, columns: usize) -> Option<Pick> {
    if shared != Fmt::Kq(KqFmt::Q8_0) {
        return None;
    }
    let of_format = |kernel: &&&Down| routed == Fmt::Kq(kernel.weight);
    let format = KERNELS.iter().find(of_format)?.format;
    let wanted = parts(format, columns);
    KERNELS
        .iter()
        .find(|kernel| kernel.format == format && kernel.parts == wanted)
        .map(|kernel| Pick {
            entry: kernel.entry,
            lines: kernel.height() * kernel.parts,
            format,
            parts: wanted,
        })
}

/// [`down_rows`] for one format of the routed experts, beside a Q8_0 shared expert.
struct Down {
    entry: &'static str,
    format: Blocks,
    weight: KqFmt,
    parts: usize,
}

impl Down {
    fn height(&self) -> usize {
        Fmt::Kq(self.weight).nr().min(Fmt::Kq(KqFmt::Q8_0).nr())
    }
}

impl Plugin for Down {
    fn id(&self) -> &'static str {
        self.entry
    }
}

impl CubeEntry for Down {
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
        kernel_on!(
            down_rows::DownRows,
            THREADS as u32,
            target,
            [buffer, buffer, buffer, buffer, buffer, buffer, buffer],
            self.format,
            self.height(),
            self.parts
        )
    }
}

const fn down(entry: &'static str, format: Blocks, weight: KqFmt, parts: usize) -> Down {
    Down {
        entry,
        format,
        weight,
        parts,
    }
}

static FOUR_WHOLE: Down = down("down_rows_q4k_q8", Blocks::Four, KqFmt::Q4K, 1);
static FOUR_HALVES: Down = down("down_rows_q4k_q8_2", Blocks::Four, KqFmt::Q4K, 2);
static FOUR_QUARTERS: Down = down("down_rows_q4k_q8_4", Blocks::Four, KqFmt::Q4K, 4);
static FIVE_WHOLE: Down = down("down_rows_q5k_q8", Blocks::Five, KqFmt::Q5K, 1);
static FIVE_HALVES: Down = down("down_rows_q5k_q8_2", Blocks::Five, KqFmt::Q5K, 2);
static FIVE_QUARTERS: Down = down("down_rows_q5k_q8_4", Blocks::Five, KqFmt::Q5K, 4);
static SIX_WHOLE: Down = down("down_rows_q6k_q8", Blocks::Six, KqFmt::Q6K, 1);
static SIX_HALVES: Down = down("down_rows_q6k_q8_2", Blocks::Six, KqFmt::Q6K, 2);
static SIX_QUARTERS: Down = down("down_rows_q6k_q8_4", Blocks::Six, KqFmt::Q6K, 4);
static KERNELS: [&Down; 9] = [
    &FOUR_WHOLE,
    &FOUR_HALVES,
    &FOUR_QUARTERS,
    &FIVE_WHOLE,
    &FIVE_HALVES,
    &FIVE_QUARTERS,
    &SIX_WHOLE,
    &SIX_HALVES,
    &SIX_QUARTERS,
];
konyok_core::register!(CubeEntryRegistry, FOUR_WHOLE);
konyok_core::register!(CubeEntryRegistry, FOUR_HALVES);
konyok_core::register!(CubeEntryRegistry, FOUR_QUARTERS);
konyok_core::register!(CubeEntryRegistry, FIVE_WHOLE);
konyok_core::register!(CubeEntryRegistry, FIVE_HALVES);
konyok_core::register!(CubeEntryRegistry, FIVE_QUARTERS);
konyok_core::register!(CubeEntryRegistry, SIX_WHOLE);
konyok_core::register!(CubeEntryRegistry, SIX_HALVES);
konyok_core::register!(CubeEntryRegistry, SIX_QUARTERS);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_has_a_metal_text() {
        for kernel in KERNELS {
            let source = crate::metal::cube::source(kernel.entry).unwrap();
            assert!(source.is_some(), "{}", kernel.entry);
        }
    }

    #[test]
    fn only_rows_shorter_than_a_plane_split() {
        let wanted = [(256, 4), (512, 2), (768, 1), (1024, 1), (2048, 1)];
        for (columns, count) in wanted {
            assert_eq!(parts(Blocks::Four, columns), count, "{columns}");
            assert_eq!(parts(Blocks::Five, columns), count, "{columns}");
            assert_eq!(parts(Blocks::Six, columns), count, "{columns}");
            assert_eq!(parts(Blocks::Eight, columns), 1);
        }
    }

    /// Each lane's block, side and step under a split are those of one lane of the plain tile, and
    /// every part has every lane of the plain tile that owns a block.
    #[test]
    fn the_parts_cover_the_lanes_with_a_block() {
        for (near, blocks) in [(1usize, 1usize), (1, 2), (8, 1), (8, 2)] {
            let busy: Vec<usize> = (0..32).filter(|lane| lane / near % 4 < blocks).collect();
            for part in 0..4 / blocks {
                let acting: Vec<usize> = (0..32)
                    .filter(|lane| lane / near % 4 / blocks == part)
                    .map(|lane| lane - part * blocks * near)
                    .collect();
                assert_eq!(acting, busy, "{near} {blocks} {part}");
            }
        }
    }
}
