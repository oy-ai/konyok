// SPDX-License-Identifier: Apache-2.0

//! The prefill's matrix products (`konyok_kq_gemm_*`, `konyok_moe_gemm_*`) as `#[cube]` kernels for
//! the decode calls that may round ([`super::q::St::products`]), under names of their own
//! ([`twin`]): weights decoded to half, activations in half, sums in
//! `f32` on the matrix units (`cmma`, fragments of 16 or 32 tokens x 32 weight rows x 32 columns).
//! Buffers, words and grids are the MSL kernels'. A cube owns a [`Shape`] of tokens x weight rows;
//! its first planes hold the fragments, all units decode the weights.

use super::attn_rows::{Quad, entries, index_word};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use half::f16;
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::cmma::{MatrixIdent, MatrixLayout};
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;
use konyok_quant::cube::kq_cube::unset_factor;

type Sum = cmma::Matrix<f32>;
type Factor = cmma::Matrix<f16>;

/// Units of a cube.
const THREADS: u32 = 128;
const UNITS: usize = THREADS as usize;
const PLANES: usize = UNITS / 32;
/// Weight rows and columns of a fragment.
const FRAGMENT: usize = 32;
/// Activation rows a tile may read past the last one.
pub(crate) const SPARE_ROWS: usize = 63;
/// Values decoded at once.
const RUN: usize = 16;

/// How a weight row is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Weights {
    Four,
    Five,
    Six,
    Eight,
    BrainFloat,
    Float,
}

/// What a cube computes: tokens, weight rows, and the columns decoded per step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Shape {
    tokens: usize,
    rows: usize,
    step: usize,
}

impl Shape {
    const fn new(tokens: usize, rows: usize, step: usize) -> Shape {
        Shape { tokens, rows, step }
    }

    /// Tokens of a fragment: 32, or 16 where 32 would leave planes without work.
    const fn height(self) -> usize {
        if self.tokens * self.rows / (FRAGMENT * FRAGMENT) < PLANES {
            16
        } else {
            FRAGMENT
        }
    }

    /// Planes along the tokens, planes along the weight rows, fragments of a plane along the rows.
    const fn down(self) -> usize {
        self.tokens / self.height()
    }

    const fn across(self) -> usize {
        let tiles = self.rows / FRAGMENT;
        let planes = PLANES / self.down();
        if tiles < planes { tiles } else { planes }
    }

    const fn fragments(self) -> usize {
        self.rows / FRAGMENT / self.across()
    }

    const fn planes(self) -> usize {
        self.down() * self.across()
    }
}

/// Where a cube's operands lie: values of the activations, 16-bit words of the weight.
#[derive(CubeType, Clone, Copy)]
struct Place {
    input_first: usize,
    input_stride: usize,
    weight_first: usize,
    row_words: usize,
    weight_rows: usize,
    columns: usize,
    out_first: usize,
    /// Tokens of the product, and the cube's first token and weight row.
    count: usize,
    token: usize,
    row: usize,
}

/// Words `at` and `at + 1` as one.
#[cube]
fn pair_at(words: &[u16], at: usize) -> u32 {
    u32::cast_from(words[at]) | (u32::cast_from(words[at + 1]) << 16u32)
}

#[cube]
fn half_at(words: &[u16], at: usize) -> f32 {
    f32::cast_from(f16::reinterpret(words[at]))
}

/// Byte `index` of the words from `first`.
#[cube]
fn byte_at(words: &[u16], first: usize, index: usize) -> u32 {
    (u32::cast_from(words[first + index / 2]) >> (8 * (index % 2)) as u32) & 0xFFu32
}

#[cube]
fn bytes_of(word: u32) -> Quad {
    Quad::cast_from(Vector::<u8, Const<4>>::reinterpret(word))
}

#[cube]
fn stage_quad(staged: &mut Shared<[f16]>, at: usize, values: Quad) {
    #[unroll]
    for lane in 0..4usize {
        staged[at + lane] = f16::cast_from(values.extract(lane));
    }
}

/// Decodes the [`RUN`] weights from `column` of the row at word `row` to half, into `staged` from
/// `target`.
#[cube]
fn decode_run(
    words: &[u16],
    staged: &mut Shared<[f16]>,
    row: usize,
    column: usize,
    target: usize,
    #[comptime] weights: Weights,
) {
    if comptime![matches!(weights, Weights::Four | Weights::Five)] {
        let five = comptime![matches!(weights, Weights::Five)];
        let block = row + column / 256 * comptime![if five { 88usize } else { 72usize }];
        let inside = column % 256;
        let part = inside / 32;
        let low = byte_at(words, block + 2, part % 4);
        let middle = byte_at(words, block + 2, 4 + part % 4);
        let mut scale = low & 63u32;
        let mut least = middle & 63u32;
        if part >= 4 {
            let high = byte_at(words, block + 2, 8 + part % 4);
            scale = (high & 15u32) | ((low >> 6u32) << 4u32);
            least = (high >> 4u32) | ((middle >> 6u32) << 4u32);
        }
        let scale = Quad::new(half_at(words, block) * f32::cast_from(scale));
        let least = Quad::new(half_at(words, block + 1) * f32::cast_from(least));
        let codes = block
            + comptime![if five { 24usize } else { 8usize }]
            + 16 * (inside / 64)
            + (inside % 32) / 2;
        let shift = (4 * (part % 2)) as u32;
        #[unroll]
        for quad in 0..4usize {
            let mut code = (pair_at(words, codes + 2 * quad) >> shift) & 0x0F0F_0F0Fu32;
            if comptime![five] {
                let top = pair_at(words, block + 8 + (inside % 32) / 2 + 2 * quad);
                code |= ((top >> part as u32) & 0x0101_0101u32) << 4u32;
            }
            stage_quad(staged, target + 4 * quad, scale * bytes_of(code) - least);
        }
    } else if comptime![matches!(weights, Weights::Six)] {
        let block = row + column / 256 * 105;
        let inside = column % 256;
        let half = inside / 128;
        let part = (inside % 128) / 32;
        let offset = inside % 32;
        let low = block + (64 * half + offset + (part % 2) * 32) / 2;
        let high = block + (128 + 32 * half + offset) / 2;
        let scale = byte_at(words, block + 96, 8 * half + offset / 16 + 2 * part);
        let signed = f32::cast_from(scale) - select(scale > 127u32, 256.0f32, 0.0f32);
        let scale = Quad::new(half_at(words, block + 104) * signed);
        let low_shift = (4 * (part / 2)) as u32;
        let high_shift = (2 * part) as u32;
        #[unroll]
        for quad in 0..4usize {
            let code = ((pair_at(words, low + 2 * quad) >> low_shift) & 0x0F0F_0F0Fu32)
                | (((pair_at(words, high + 2 * quad) >> high_shift) & 0x0303_0303u32) << 4u32);
            stage_quad(
                staged,
                target + 4 * quad,
                scale * (bytes_of(code) - Quad::new(32.0f32)),
            );
        }
    } else if comptime![matches!(weights, Weights::Eight)] {
        let block = row + column / 32 * 17;
        let scale = Quad::new(half_at(words, block));
        #[unroll]
        for quad in 0..4usize {
            let codes = pair_at(words, block + 1 + (column % 32) / 2 + 2 * quad);
            let values = Quad::cast_from(Vector::<i8, Const<4>>::reinterpret(codes));
            stage_quad(staged, target + 4 * quad, values * scale);
        }
    } else {
        #[unroll]
        for lane in 0..RUN {
            let bits = if comptime![matches!(weights, Weights::Float)] {
                pair_at(words, row + 2 * (column + lane))
            } else {
                u32::cast_from(words[row + column + lane]) << 16u32
            };
            let value = f32::reinterpret(bits);
            staged[target + lane] = f16::cast_from(value);
        }
    }
}

/// A sum of `height` tokens x [`FRAGMENT`] values, zero.
#[cube]
fn no_sum(#[comptime] height: usize) -> Sum {
    Sum::from_value(
        MatrixIdent::Accumulator,
        height,
        FRAGMENT,
        FRAGMENT,
        MatrixLayout::Undefined,
        0.0f32,
    )
}

/// The right factor of products with left factors of `height` rows, from `first` of `values`:
/// [`FRAGMENT`] x [`FRAGMENT`], stored by columns `stride` apart when `turned`, else by rows.
#[cube]
fn right_factor(
    values: &[f16],
    first: usize,
    stride: usize,
    #[comptime] height: usize,
    #[comptime] turned: bool,
) -> Factor {
    let mut factor = unset_factor(
        MatrixIdent::B,
        height,
        FRAGMENT,
        FRAGMENT,
        comptime![if turned {
            MatrixLayout::ColMajor
        } else {
            MatrixLayout::RowMajor
        }],
    );
    cmma::load(
        &mut factor,
        values.slice(first, first + (FRAGMENT - 1) * stride + FRAGMENT),
        stride as u32,
    );
    factor
}

/// The products of the cube's tokens with its weight rows (`other`: of the second weight, where a
/// launch has a `pair`): the plane's fragments, along the weight rows. A tile reads its activation
/// rows whole, also those past [`Place::count`], which [`store_products`] drops: the buffers of
/// activations have [`SPARE_ROWS`] at their end.
#[cube]
#[allow(clippy::too_many_arguments)]
fn products(
    weight: &[u16],
    second_weight: &[u16],
    other: bool,
    input: &[f16],
    place: &Place,
    #[comptime] weights: Weights,
    #[comptime] shape: Shape,
    #[comptime] pair: bool,
) -> Sequence<Sum> {
    let height = comptime![shape.height()];
    let step = comptime![shape.step];
    let mut staged = Shared::<[f16]>::new_slice(comptime![shape.rows * shape.step]);
    let unit = UNIT_POS as usize;
    let plane = PLANE_POS as usize;
    let first_token = plane / comptime![shape.across()] * height;
    let first_row = plane % comptime![shape.across()] * comptime![shape.fragments() * FRAGMENT];
    let input_first = place.input_first + place.token * place.input_stride;
    let mut sums = Sequence::<Sum>::new();
    #[unroll]
    for _fragment in 0..comptime![shape.fragments()] {
        sums.push(no_sum(height));
    }
    let mut column = 0usize;
    while column < place.columns {
        let mut run = unit;
        while run < comptime![shape.rows * shape.step / RUN] {
            let line = run / comptime![shape.step / RUN];
            let from = column + run % comptime![shape.step / RUN] * RUN;
            let target = run * RUN;
            if place.row + line < place.weight_rows {
                let row = place.weight_first + (place.row + line) * place.row_words;
                if comptime![pair] {
                    if other {
                        decode_run(second_weight, &mut staged, row, from, target, weights);
                    } else {
                        decode_run(weight, &mut staged, row, from, target, weights);
                    }
                } else {
                    decode_run(weight, &mut staged, row, from, target, weights);
                }
            } else {
                #[unroll]
                for lane in 0..RUN {
                    staged[target + lane] = f16::cast_from(0.0f32);
                }
            }
            run += UNITS;
        }
        sync_cube();
        if plane < comptime![shape.planes()] {
            #[unroll]
            for part in 0..comptime![shape.step / FRAGMENT] {
                let mut tokens = unset_factor(
                    MatrixIdent::A,
                    height,
                    FRAGMENT,
                    FRAGMENT,
                    MatrixLayout::RowMajor,
                );
                let first =
                    input_first + first_token * place.input_stride + column + part * FRAGMENT;
                cmma::load(
                    &mut tokens,
                    input.slice(first, first + (height - 1) * place.input_stride + FRAGMENT),
                    place.input_stride as u32,
                );
                #[unroll]
                for fragment in 0..comptime![shape.fragments()] {
                    let rows = right_factor(
                        &staged,
                        (first_row + fragment * FRAGMENT) * step + part * FRAGMENT,
                        step,
                        height,
                        true,
                    );
                    let sum = sums.index(fragment);
                    cmma::execute::<f16, f16, f32, f32, cmma::Plane>(&tokens, &rows, sum, sum);
                }
            }
        }
        sync_cube();
        column += step;
    }
    sums
}

/// Stores the cube's products in the rows of `out` ([`Place::weight_rows`] values each) that exist.
#[cube]
fn store_products(sums: &Sequence<Sum>, out: &mut [f32], place: &Place, #[comptime] shape: Shape) {
    let height = comptime![shape.height()];
    let across = comptime![shape.across()];
    let plane = PLANE_POS as usize;
    let stride = place.weight_rows;
    let first = place.out_first + place.token * stride + place.row;
    if place.token + comptime![shape.tokens] <= place.count
        && place.row + comptime![shape.rows] <= place.weight_rows
    {
        if plane < comptime![shape.planes()] {
            #[unroll]
            for fragment in 0..comptime![shape.fragments()] {
                let at = first
                    + plane / across * height * stride
                    + (plane % across * comptime![shape.fragments()] + fragment) * FRAGMENT;
                cmma::store(
                    out.slice_mut(at, at + (height - 1) * stride + FRAGMENT),
                    sums.index(fragment),
                    stride as u32,
                    MatrixLayout::RowMajor,
                );
            }
        }
    } else {
        let width = comptime![shape.across() * FRAGMENT];
        let mut scratch =
            Shared::<[f32]>::new_slice(comptime![shape.tokens * shape.across() * FRAGMENT]);
        #[unroll]
        for fragment in 0..comptime![shape.fragments()] {
            if plane < comptime![shape.planes()] {
                let at = plane / across * height * width + plane % across * FRAGMENT;
                cmma::store(
                    scratch.slice_mut(at, at + (height - 1) * width + FRAGMENT),
                    sums.index(fragment),
                    width as u32,
                    MatrixLayout::RowMajor,
                );
            }
            sync_cube();
            let mut at = UNIT_POS as usize;
            while at < comptime![shape.tokens * shape.across() * FRAGMENT] {
                let token = at / width;
                let row = (at % width / FRAGMENT * comptime![shape.fragments()] + fragment)
                    * FRAGMENT
                    + at % FRAGMENT;
                if place.token + token < place.count && place.row + row < place.weight_rows {
                    out[first + token * stride + row] = scratch[at];
                }
                at += UNITS;
            }
            sync_cube();
        }
    }
}

/// `out = input * weight`. A cube per (token tile, weight row tile, split of the columns). Words:
/// columns, tokens, weight rows, bytes per weight row, row tiles; with `split` also values per
/// input row and weight bytes per split: split z adds up its own `columns` into plane z of `out`.
#[cube(launch_unchecked)]
fn multiply(
    weight: &[u16],
    input: &[f16],
    _factors: &[f32],
    out: &mut [f32],
    info: &[u64],
    #[comptime] weights: Weights,
    #[comptime] shape: Shape,
    #[comptime] split: bool,
) {
    let columns = index_word(info, 0);
    let count = index_word(info, 1);
    let weight_rows = index_word(info, 2);
    let mut place = Place {
        input_first: 0usize,
        input_stride: columns,
        weight_first: 0usize,
        row_words: index_word(info, 3) / 2,
        weight_rows,
        columns,
        out_first: 0usize,
        count,
        token: CUBE_POS_X as usize * comptime![shape.tokens],
        row: CUBE_POS_Y as usize * comptime![shape.rows],
    };
    if comptime![split] {
        let part = CUBE_POS_Z as usize;
        place.input_first = part * columns;
        place.input_stride = index_word(info, 5);
        place.weight_first = part * (index_word(info, 6) / 2);
        place.out_first = part * count * weight_rows;
    }
    let sums = products(weight, weight, false, input, &place, weights, shape, false);
    store_products(&sums, out, &place, shape);
}

/// The products of the experts' own tokens, over the token tiles that `tiles` lists (their number,
/// a word unused here, then expert and first token of each). `table`: expert, first row and row
/// count of each bucket. A cube per (listed tile, weight row tile, weight of a `pair`). Words:
/// columns, bucketed rows, weight rows, bytes per weight row, bytes per expert.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn multiply_experts(
    weight: &[u16],
    input: &[f16],
    tiles: &[u32],
    out: &mut [f32],
    table: &[u32],
    second_weight: &[u16],
    second_out: &mut [f32],
    info: &[u64],
    #[comptime] weights: Weights,
    #[comptime] shape: Shape,
    #[comptime] pair: bool,
) {
    let tile = CUBE_POS_X as usize;
    if tile < tiles[0] as usize {
        let bucket = 3 * tiles[2 + 2 * tile] as usize;
        let columns = index_word(info, 0);
        let weight_rows = index_word(info, 2);
        let start = table[bucket + 1] as usize;
        let place = Place {
            input_first: start * columns,
            input_stride: columns,
            weight_first: table[bucket] as usize * (index_word(info, 4) / 2),
            row_words: index_word(info, 3) / 2,
            weight_rows,
            columns,
            out_first: start * weight_rows,
            count: table[bucket + 2] as usize,
            token: tiles[3 + 2 * tile] as usize,
            row: CUBE_POS_Y as usize * comptime![shape.rows],
        };
        let other = CUBE_POS_Z != 0;
        let sums = products(
            weight,
            second_weight,
            other,
            input,
            &place,
            weights,
            shape,
            pair,
        );
        if comptime![pair] {
            if other {
                store_products(&sums, second_out, &place, shape);
            } else {
                store_products(&sums, out, &place, shape);
            }
        } else {
            store_products(&sums, out, &place, shape);
        }
    }
}

/// The kernel here that computes the MSL product `entry`, if there is one.
pub(crate) fn twin(entry: &str) -> Option<&'static str> {
    let name = format!("half_{}", entry.strip_prefix("konyok_")?);
    CubeEntryRegistry::get(&name).map(|cube| cube.id())
}

/// The products of dense weights: weights and whether the columns are split, then the entry of 64
/// tokens, the entry of 32, weight rows and the rest of the name of each.
macro_rules! dense_products {
    ($($weights:ident $split:literal: $($wide:ident $narrow:ident $rows:literal $name:literal),+;)+) => {
        entries! {
            THREADS;
            $($(
                $wide = concat!("half_kq_gemm_", $rows, "x64s4k32", $name), multiply::Multiply,
                    [buffer, buffer, buffer, buffer, buffer],
                    (Weights::$weights, Shape::new(64, $rows, 32), $split);
                $narrow = concat!("half_kq_gemm_", $rows, "x32s4k32", $name), multiply::Multiply,
                    [buffer, buffer, buffer, buffer, buffer],
                    (Weights::$weights, Shape::new(32, $rows, 32), $split);
            )+)+
        }
    };
}

dense_products! {
    Eight false: EightLow NarrowEightLow 32 "_q8_half_s4", EightMiddle NarrowEightMiddle 64 "d_q8_half_s4", EightHigh NarrowEightHigh 128 "d_q8_half_s4";
    Four false: FourLow NarrowFourLow 32 "_q4k_half_s4", FourMiddle NarrowFourMiddle 64 "d_q4k_half_s4", FourHigh NarrowFourHigh 128 "d_q4k_half_s4";
    Five false: FiveLow NarrowFiveLow 32 "_q5k_half_s4", FiveMiddle NarrowFiveMiddle 64 "d_q5k_half_s4", FiveHigh NarrowFiveHigh 128 "d_q5k_half_s4";
    Six false: SixLow NarrowSixLow 32 "_q6k_half_s4", SixMiddle NarrowSixMiddle 64 "d_q6k_half_s4", SixHigh NarrowSixHigh 128 "d_q6k_half_s4";
    BrainFloat false: BrainFloatLow NarrowBrainFloatLow 32 "_f32_half_s4_bf16", BrainFloatMiddle NarrowBrainFloatMiddle 64 "_f32_half_s4_bf16",
        BrainFloatHigh NarrowBrainFloatHigh 128 "_f32_half_s4_bf16";
    Float false: FloatLow NarrowFloatLow 32 "_f32_half_s4", FloatMiddle NarrowFloatMiddle 64 "_f32_half_s4", FloatHigh NarrowFloatHigh 128 "_f32_half_s4";
    Eight true: SplitLow NarrowSplitLow 32 "_q8_half_s4_sk", SplitMiddle NarrowSplitMiddle 64 "d_q8_half_s4_sk", SplitHigh NarrowSplitHigh 128 "d_q8_half_s4_sk";
}

/// The products of the experts: weights, their name and the end of the entry names, then the entry
/// with one weight, the entry with a pair of them, and the tokens of each size.
macro_rules! expert_products {
    ($($weights:ident $format:literal $end:literal: $($single:ident $double:ident $tokens:literal),+;)+) => {
        entries! {
            THREADS;
            $($(
                $single = concat!("half_moe_gemm_32x", $tokens, "s4k64_", $format, "_half", $end),
                    multiply_experts::MultiplyExperts,
                    [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer],
                    (Weights::$weights, Shape::new($tokens, 32, 64), false);
                $double = concat!("half_moe_gemm_32x", $tokens, "s4k64_", $format, "_half_pair", $end),
                    multiply_experts::MultiplyExperts,
                    [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer],
                    (Weights::$weights, Shape::new($tokens, 32, 64), true);
            )+)+
        }
    };
}

expert_products! {
    Eight "q8" "_tl": ExpertsEightFew PairEightFew 16, ExpertsEightSome PairEightSome 32, ExpertsEightMany PairEightMany 64;
    Four "q4k" "_vst_tl": ExpertsFourFew PairFourFew 16, ExpertsFourSome PairFourSome 32, ExpertsFourMany PairFourMany 64;
    Five "q5k" "_vst_tl": ExpertsFiveFew PairFiveFew 16, ExpertsFiveSome PairFiveSome 32, ExpertsFiveMany PairFiveMany 64;
    Six "q6k" "_tl": ExpertsSixFew PairSixFew 16, ExpertsSixSome PairSixSome 32, ExpertsSixMany PairSixMany 64;
}
