// SPDX-License-Identifier: Apache-2.0

//! The Q8_0 GEMV of a decode call of many rows with the weight read once, for one weight or two that
//! share their input: `konyok_quant::sk::gemv_rounds` under the launch of `q_gemvt_q8`, with the bits
//! of that kernel. The words of a launch: columns, weight rows of each weight, bytes per weight row of
//! each, values per activation row, activation rows, whether it activates, the scale (`f32` bits).

use super::attn_rows::{entries, float_word, index_word};
use super::q::{GEMV_T, Q8_0, QEnc, fb, tmulti};
use super::tile_dot::Quad;
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::plan::cx::{B, Wt};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::{Plugin, Result};
use konyok_quant::sk::ByteCodes;
use konyok_quant::sk::gemv_rounds::{Extent, ROUND, SPLITS, UNITS, gemv_rounds, gemv_tokens};

/// Columns per weight row from which one launch is faster than a launch per eight activation rows.
const LONG: usize = 16;

/// One cube per weight row: those of `first`, then those of `second`.
#[cube(launch_unchecked)]
fn eight_bit_rows(
    first: &[i32],
    second: &[i32],
    input: &[Quad],
    first_out: &mut [f32],
    second_out: &mut [f32],
    info: &[u64],
) {
    let cube = CUBE_POS_X as usize;
    let first_rows = index_word(info, 1);
    let second_rows = index_word(info, 2);
    let mut extent = Extent {
        columns: index_word(info, 0),
        row_bytes: index_word(info, 3),
        tokens: index_word(info, 6),
        stride: index_word(info, 5) / 4,
        width: first_rows,
        activate: info[7] != 0,
        scale: float_word(info, 8),
    };
    let mut partials = Shared::<[f32]>::new_slice(comptime![ROUND * SPLITS]);
    if cube < first_rows {
        let row = cube * extent.row_bytes;
        gemv_rounds::<ByteCodes>(
            first,
            first,
            input,
            first_out,
            &mut partials,
            row,
            cube,
            &extent,
        );
    } else {
        extent.row_bytes = index_word(info, 4);
        extent.width = second_rows;
        let place = cube - first_rows;
        let row = place * extent.row_bytes;
        gemv_rounds::<ByteCodes>(
            second,
            second,
            input,
            second_out,
            &mut partials,
            row,
            place,
            &extent,
        );
    }
}

/// [`eight_bit_rows`] for `tokens` activation rows: the launch of `q_gemvt_q8_<tokens>_1`.
#[cube(launch_unchecked)]
fn eight_bit_tokens(
    first: &[i32],
    second: &[i32],
    input: &[Quad],
    first_out: &mut [f32],
    second_out: &mut [f32],
    info: &[u64],
    #[comptime] tokens: usize,
) {
    let cube = CUBE_POS_X as usize;
    let first_rows = index_word(info, 1);
    let other = cube >= first_rows;
    let extent = Extent {
        columns: index_word(info, 0),
        row_bytes: select(other, index_word(info, 4), index_word(info, 3)),
        tokens,
        stride: index_word(info, 5) / 4,
        width: select(other, index_word(info, 2), first_rows),
        activate: info[7] != 0,
        scale: float_word(info, 8),
    };
    let place = select(other, cube - first_rows, cube);
    let mut partials = Shared::<[f32]>::new_slice(comptime![tokens * SPLITS]);
    if other {
        gemv_tokens::<ByteCodes>(
            second,
            second,
            input,
            second_out,
            &mut partials,
            place,
            &extent,
            tokens,
        );
    } else {
        gemv_tokens::<ByteCodes>(
            first,
            first,
            input,
            first_out,
            &mut partials,
            place,
            &extent,
            tokens,
        );
    }
}

/// A weight and the buffer its output rows go to.
pub(crate) struct Product<'a> {
    pub weight: &'a Wt,
    pub out: &'a B,
}

/// Whether one launch takes the `tokens` rows of a decode call of several sequences through `weights`:
/// more rows than `q_gemvt_q8` takes, Q8_0 weights of one width with [`LONG`] rows. Other weights: groups
/// of eight rows, a launch each.
pub(crate) fn takes(shared: bool, weights: &[&Wt], stride: usize, tokens: usize) -> bool {
    shared
        && tokens > GEMV_T
        && tmulti(GEMV_T)
        && stride.is_multiple_of(4)
        && weights.iter().all(|w| {
            w.ty == Q8_0 && w.k == weights[0].k && w.k.is_multiple_of(32) && w.rb.is_multiple_of(2)
        })
        && weights[0].k >= LONG * weights.iter().map(|w| w.rows * w.n_expert).sum::<usize>()
}

/// `out = w · x` for `first` and, if given, `second`, over `tokens` rows of `x`, `stride` values apart
/// ([`takes`]); `activation.0` 1: `silu(value * activation.1)`.
pub(crate) fn launch(
    e: &mut QEnc<'_>,
    first: &Product<'_>,
    second: Option<&Product<'_>>,
    x: &B,
    stride: usize,
    tokens: usize,
    activation: (u64, f32),
) -> Result<()> {
    let pipeline = e.pso(EightBitRows.id())?;
    let height = |product: &Product<'_>| product.weight.rows * product.weight.n_expert;
    let (rows, more) = (height(first), second.map_or(0, height));
    let other = second.unwrap_or(first);
    let label = match second {
        Some(_) => format!("gemv2_rounds_q8_{rows}+{more}x{}", first.weight.k),
        None => format!("gemv_rounds_q8_{rows}x{}", first.weight.k),
    };
    e.dispatch(
        &label,
        &pipeline,
        &[
            &first.weight.buf,
            &other.weight.buf,
            x,
            first.out,
            other.out,
        ],
        &[
            first.weight.k as u64,
            rows as u64,
            more as u64,
            first.weight.rb as u64,
            other.weight.rb as u64,
            stride as u64,
            tokens as u64,
            activation.0,
            fb(activation.1),
        ],
        (rows + more, 1, 1),
        UNITS,
    );
    Ok(())
}

entries! {
    UNITS as u32;
    EightBitRows = "gemv_rounds_q8", eight_bit_rows::EightBitRows,
        [buffer, buffer, buffer, buffer, buffer, buffer];
}

/// Registers [`eight_bit_tokens`] for each number of rows.
macro_rules! tokens {
    ($($kernel:ident $name:literal $tokens:literal;)+) => {
        entries! {
            UNITS as u32;
            $($kernel = $name, eight_bit_tokens::EightBitTokens,
                [buffer, buffer, buffer, buffer, buffer, buffer], ($tokens);)+
        }
    };
}

tokens! {
    OneRow "q_gemvt_q8_1_1" 1;
    TwoRows "q_gemvt_q8_2_1" 2;
    ThreeRows "q_gemvt_q8_3_1" 3;
    FourRows "q_gemvt_q8_4_1" 4;
    FiveRows "q_gemvt_q8_5_1" 5;
    SixRows "q_gemvt_q8_6_1" 6;
    SevenRows "q_gemvt_q8_7_1" 7;
    EightRows "q_gemvt_q8_8_1" 8;
}
