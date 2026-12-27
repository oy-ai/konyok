// SPDX-License-Identifier: Apache-2.0

//! One weight tile times the activations of one or several rows, as `#[cube]` functions: the sums of
//! the MSL GEMV bodies (`mv_<format>`), in their order, so a row has the same bits from both. A
//! plane (one simdgroup) owns a tile of `height` weight rows and its lanes split the columns; the
//! plane sums are the caller's ([`plane_totals`]).
//!
//! Weights are read as 16-bit words: every block format here has an even size, and none is a
//! multiple of four at every block.
//!
//! Every product of a sum of several terms is fused explicitly ([`fma`]), in the order the Metal
//! compiler gives the MSL bodies under its default math mode, which may regroup a plain sum. So the
//! rounding does not depend on where a value is loaded.

use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;

/// Four activations.
pub(crate) type Quad = Vector<f32, Const<4>>;

/// The 32-bit little-endian word at 16-bit word `at`.
#[cube]
pub(crate) fn wide_word(weight: &[u16], at: usize) -> u32 {
    u32::cast_from(weight[at]) | (u32::cast_from(weight[at + 1]) << 16)
}

/// The half float at 16-bit word `at`.
#[cube]
pub(crate) fn half_word(weight: &[u16], at: usize) -> f32 {
    f32::cast_from(half::f16::reinterpret(weight[at]))
}

/// The signed byte `at`.
#[cube]
pub(crate) fn signed_byte(weight: &[u16], at: usize) -> f32 {
    let word = u32::cast_from(weight[at / 2]) >> (8 * (at as u32 % 2));
    f32::cast_from(i32::cast_from((word & 0xff) ^ 0x80) - 128)
}

/// The four six-bit codes of `packed` (one per byte), less their bias.
#[cube]
fn six_bit_codes(packed: u32) -> Quad {
    Quad::cast_from(Vector::<i8, Const<4>>::reinterpret(packed) - Vector::new(32i8))
}

/// The 16-bit word where weight row `row` starts, at most the last one's.
#[cube]
pub(crate) fn row_word(row: usize, rows: usize, row_bytes: usize) -> usize {
    clamp_max(row, rows - 1) * (row_bytes / 2)
}

/// Where a plane's tile lies: the matrix starts at 16-bit word `origin` and has `rows` rows of
/// `columns` values in `row_bytes` bytes, the tile starts at row `first_row`, and the activations at
/// quad `from`.
#[derive(CubeType, Clone, Copy)]
pub(crate) struct Tile {
    pub origin: usize,
    pub columns: usize,
    pub rows: usize,
    pub row_bytes: usize,
    pub first_row: usize,
    pub from: usize,
}

#[cube]
impl Tile {
    /// The 16-bit word where line `line` of the tile starts.
    fn line_word(&self, line: usize) -> usize {
        self.origin + row_word(self.first_row + line, self.rows, self.row_bytes)
    }
}

/// The plane sums of the lanes' `height * tokens` `sums`.
#[cube]
pub(crate) fn plane_totals(
    sums: &mut Array<f32>,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    #[unroll]
    for place in 0..height * tokens {
        sums[place] = plane_sum(sums[place]);
    }
}

/// Q6_K (`mv_q6k`): `sums[line * tokens + token]` is the lane's part of weight row `first_row +
/// line` times activation row `token` (`stride` quads apart in `input`). A block's weights are loaded
/// once for every token.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn six_bit_tile(
    weight: &[u16],
    input: &[Quad],
    sums: &mut Array<f32>,
    columns: usize,
    rows: usize,
    row_bytes: usize,
    first_row: usize,
    stride: usize,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    let tile = Tile {
        origin: 0usize,
        columns,
        rows,
        row_bytes,
        first_row,
        from: 0usize,
    };
    six_bit_lane(
        weight,
        input,
        sums,
        &tile,
        stride,
        UNIT_POS_PLANE as usize,
        height,
        tokens,
    );
}

/// What lane `lane` adds in [`six_bit_tile`].
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn six_bit_lane(
    weight: &[u16],
    input: &[Quad],
    sums: &mut Array<f32>,
    tile: &Tile,
    stride: usize,
    lane: usize,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    let part = lane / 16;
    let step = (lane / 4) % 4;
    let scales = 192 + 8 * part + step / 2;
    let quad = 32 * part + 2 * step;
    let low = 32 * part + 4 * step;
    let high = 64 + 16 * part + 4 * step;
    let blocks = tile.columns / 256;
    #[unroll]
    for place in 0..height * tokens {
        sums[place] = 0.0f32;
    }
    let mut block = lane % 4;
    while block < blocks {
        #[unroll]
        for line in 0..height {
            let base = tile.line_word(line) + block * 105;
            let low_first = wide_word(weight, base + low);
            let low_second = wide_word(weight, base + low + 2);
            let low_third = wide_word(weight, base + low + 16);
            let low_fourth = wide_word(weight, base + low + 18);
            let high_first = wide_word(weight, base + high);
            let high_second = wide_word(weight, base + high + 2);
            let scale_first = signed_byte(weight, base * 2 + scales);
            let scale_second = signed_byte(weight, base * 2 + scales + 2);
            let scale_third = signed_byte(weight, base * 2 + scales + 4);
            let scale_fourth = signed_byte(weight, base * 2 + scales + 6);
            let scale = half_word(weight, base + 104);
            let nibble = 0x0f0f_0f0fu32;
            let first_low = six_bit_codes((low_first & nibble) | ((high_first & 0x0303_0303) << 4));
            let first_high =
                six_bit_codes((low_second & nibble) | ((high_second & 0x0303_0303) << 4));
            let second_low =
                six_bit_codes((low_third & nibble) | ((high_first & 0x0c0c_0c0c) << 2));
            let second_high =
                six_bit_codes((low_fourth & nibble) | ((high_second & 0x0c0c_0c0c) << 2));
            let third_low = six_bit_codes(((low_first >> 4) & nibble) | (high_first & 0x3030_3030));
            let third_high =
                six_bit_codes(((low_second >> 4) & nibble) | (high_second & 0x3030_3030));
            let fourth_low =
                six_bit_codes(((low_third >> 4) & nibble) | ((high_first & 0xc0c0_c0c0) >> 2));
            let fourth_high =
                six_bit_codes(((low_fourth >> 4) & nibble) | ((high_second & 0xc0c0_c0c0) >> 2));
            #[unroll]
            for token in 0..tokens {
                let from = tile.from + token * stride + block * 64 + quad;
                let first = input[from].dot(first_low) + input[from + 1].dot(first_high);
                let second = input[from + 8].dot(second_low) + input[from + 9].dot(second_high);
                let third = input[from + 16].dot(third_low) + input[from + 17].dot(third_high);
                let fourth = input[from + 24].dot(fourth_low) + input[from + 25].dot(fourth_high);
                let place = line * tokens + token;
                let total = fma(first, scale_first, third * scale_third);
                let total = fma(second, scale_second, total);
                let total = fma(fourth, scale_fourth, total);
                sums[place] = fma(scale, total, sums[place]);
            }
        }
        block += 4;
    }
}

/// The byte `at`.
#[cube]
pub(crate) fn plain_byte(weight: &[u16], at: usize) -> u32 {
    (u32::cast_from(weight[at / 2]) >> (8 * (at as u32 % 2))) & 0xff
}

/// The byte `at` of the four in `word`, as f32.
#[cube]
fn byte_of(word: u32, at: u32) -> f32 {
    f32::cast_from((word >> (8 * at)) & 0xff)
}

/// A lane's sixteen activations at quads `from`, `from + 1`, `from + 8`, `from + 9`, to `values` from
/// `first` on.
#[cube]
fn load_pairs(input: &[Quad], from: usize, values: &mut Array<f32>, #[comptime] first: usize) {
    #[unroll]
    for pair in 0..2usize {
        #[unroll]
        for near in 0..2usize {
            let quad = input[from + 8 * pair + near];
            #[unroll]
            for part in 0..4usize {
                values[first + 8 * pair + 4 * near + part] = quad.extract(part);
            }
        }
    }
}

/// The activations of a lane in both halves of a block (32 quads apart) and the sums of their four
/// eights, as those of input row `token`.
#[cube]
fn load_halves(
    input: &[Quad],
    from: usize,
    near: &mut Array<f32>,
    far: &mut Array<f32>,
    totals: &mut Array<f32>,
    #[comptime] token: usize,
) {
    let values = comptime!(16 * token);
    let sums = comptime!(4 * token);
    load_pairs(input, from, near, values);
    load_pairs(input, from + 32, far, values);
    #[unroll]
    for part in 0..4usize {
        totals[sums + part] = 0.0f32;
    }
    #[unroll]
    for place in 0..8usize {
        totals[sums] += near[values + place];
        totals[sums + 1] += near[values + place + 8];
        totals[sums + 2] += far[values + place];
        totals[sums + 3] += far[values + place + 8];
    }
}

/// The activations of a lane in both halves of a block, 16 of each per input row, and their sums, 4
/// per row.
#[derive(CubeType)]
struct Halves {
    near: Array<f32>,
    far: Array<f32>,
    totals: Array<f32>,
}

/// [`load_halves`] of each of `tokens` input rows, `stride` quads apart.
#[cube]
fn load_rows(input: &[Quad], from: usize, stride: usize, #[comptime] tokens: usize) -> Halves {
    let mut near = Array::<f32>::new(16 * tokens);
    let mut far = Array::<f32>::new(16 * tokens);
    let mut totals = Array::<f32>::new(4 * tokens);
    #[unroll]
    for token in 0..tokens {
        load_halves(
            input,
            from + token * stride,
            &mut near,
            &mut far,
            &mut totals,
            token,
        );
    }
    Halves { near, far, totals }
}

/// The six-bit scales and minimums of half `side` of a 256-value block (its header's words from
/// `at`): four of each, one per byte.
#[cube]
fn header_words(weight: &[u16], at: usize) -> (u32, u32) {
    let first = u32::cast_from(weight[at]);
    let second = u32::cast_from(weight[at + 2]);
    let high = u32::cast_from(weight[at + 4]);
    let scales = (first & 0x3f3f) | (((high & 0x0f0f) | ((first & 0xc0c0) >> 2)) << 16);
    let minimums = (second & 0x3f3f) | ((((high >> 4) & 0x0f0f) | ((second & 0xc0c0) >> 2)) << 16);
    (scales, minimums)
}

/// The sum of the four `parts` from `first` on, each times its byte of `factors`, in that order.
#[cube]
fn weighted(parts: &Array<f32>, factors: u32, #[comptime] first: usize) -> f32 {
    let total = parts[first] * byte_of(factors, 0u32);
    let total = fma(parts[first + 1], byte_of(factors, 1u32), total);
    let total = fma(parts[first + 2], byte_of(factors, 2u32), total);
    fma(parts[first + 3], byte_of(factors, 3u32), total)
}

/// `sum + scale * codes - minimum * activations`, the minimum first.
#[cube]
fn add_scaled(sum: f32, scale: f32, codes: f32, minimum: f32, activations: f32) -> f32 {
    fma(scale, codes, fma(-minimum, activations, sum))
}

/// Q4_K (`mv_q4k`): adds what lane `lane` has of `height` weight rows times each of `tokens` input rows
/// (`stride` quads apart from quad `tile.from` on) to `sums[line * tokens + token]`. A block's weights
/// are decoded once for all of them.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn four_bit_lane(
    weight: &[u16],
    input: &[Quad],
    sums: &mut Array<f32>,
    tile: &Tile,
    stride: usize,
    lane: usize,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    let side = (lane % 8) / 4;
    let step = lane % 4;
    let blocks = tile.columns / 256;
    let mut block = lane / 8;
    while block < blocks {
        let quad = tile.from + block * 64 + 16 * side + 2 * step;
        let halves = load_rows(input, quad, stride, tokens);
        #[unroll]
        for line in 0..height {
            let base = tile.line_word(line) + block * 72;
            let (scales, minimums) = header_words(weight, base + 2 + side);
            let codes = base + 8 + 16 * side + 4 * step;
            let mut first = Array::<f32>::new(4 * tokens);
            let mut second = Array::<f32>::new(4 * tokens);
            #[unroll]
            for part in 0..4 * tokens {
                first[part] = 0.0f32;
                second[part] = 0.0f32;
            }
            #[unroll]
            for place in 0..4usize {
                let low = u32::cast_from(weight[codes + place]);
                let high = u32::cast_from(weight[codes + 32 + place]);
                let masks = comptime!([0x000fu32, 0x0f00, 0x00f0, 0xf000]);
                #[unroll]
                for part in 0..4usize {
                    let low = f32::cast_from(low & comptime!(masks[part]));
                    let high = f32::cast_from(high & comptime!(masks[part]));
                    let own = comptime!(2 * place + part % 2 + 8 * (part / 2));
                    #[unroll]
                    for token in 0..tokens {
                        first[4 * token + part] += halves.near[16 * token + own] * low;
                        second[4 * token + part] += halves.far[16 * token + own] * high;
                    }
                }
            }
            let fine = 1.0f32 / 256.0f32;
            let scale = half_word(weight, base);
            let minimum = half_word(weight, base + 1);
            #[unroll]
            for token in 0..tokens {
                let at = comptime!(4 * token);
                let low = fma(first[at + 1], fine, first[at]) * byte_of(scales, 0u32);
                let low = fma(
                    fma(second[at + 1], fine, second[at]),
                    byte_of(scales, 2u32),
                    low,
                );
                let high = fma(first[at + 3], fine, first[at + 2]) * byte_of(scales, 1u32);
                let high = fma(
                    fma(second[at + 3], fine, second[at + 2]),
                    byte_of(scales, 3u32),
                    high,
                );
                sums[line * tokens + token] = add_scaled(
                    sums[line * tokens + token],
                    scale,
                    fma(high, 1.0f32 / 16.0f32, low),
                    minimum,
                    weighted(&halves.totals, minimums, at),
                );
            }
        }
        block += 4;
    }
}

/// `value` when a bit of `mask` is set in `bits`, else 0.
#[cube]
fn kept(bits: u32, mask: u32, value: f32) -> f32 {
    select(bits & mask != 0, value, 0.0f32)
}

/// Q5_K (`mv_q5k`), as [`four_bit_lane`].
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn five_bit_lane(
    weight: &[u16],
    input: &[Quad],
    sums: &mut Array<f32>,
    tile: &Tile,
    stride: usize,
    lane: usize,
    #[comptime] height: usize,
    #[comptime] tokens: usize,
) {
    let side = lane / 16;
    let step = (lane / 4) % 4;
    let blocks = tile.columns / 256;
    let mask = 1u32 << (2 * side as u32);
    let mut block = lane % 4;
    while block < blocks {
        let quad = tile.from + block * 64 + 16 * side + 2 * step;
        let halves = load_rows(input, quad, stride, tokens);
        #[unroll]
        for line in 0..height {
            let base = tile.line_word(line) + block * 88;
            let (scales, minimums) = header_words(weight, base + 2 + side);
            let codes = base + 24 + 16 * side + 4 * step;
            let tops = base + 8 + 4 * step;
            let mut first = Array::<f32>::new(4 * tokens);
            let mut second = Array::<f32>::new(4 * tokens);
            #[unroll]
            for part in 0..4 * tokens {
                first[part] = 0.0f32;
                second[part] = 0.0f32;
            }
            #[unroll]
            for word in 0..4usize {
                let low = u32::cast_from(weight[codes + word]);
                let high = u32::cast_from(weight[codes + 32 + word]);
                let top = u32::cast_from(weight[tops + word]);
                #[unroll]
                for part in 0..2usize {
                    let place = 2 * word + part;
                    let shift = comptime!(8 * part as u32);
                    let low = low >> shift;
                    let high = high >> shift;
                    let top = top >> shift;
                    let low_near = f32::cast_from(low & 0x0f);
                    let low_far = f32::cast_from(low & 0xf0);
                    let high_near = f32::cast_from(high & 0x0f);
                    let high_far = f32::cast_from(high & 0xf0);
                    #[unroll]
                    for token in 0..tokens {
                        let at = comptime!(4 * token);
                        let own = 16 * token + place;
                        first[at] += halves.near[own] * low_near;
                        first[at + 1] += halves.near[own + 8] * low_far;
                        first[at + 2] += halves.far[own] * high_near;
                        first[at + 3] += halves.far[own + 8] * high_far;
                        second[at] += kept(top, mask, halves.near[own]);
                        second[at + 1] += kept(top, mask << 1, halves.near[own + 8]);
                        second[at + 2] += kept(top, mask << 4, halves.far[own]);
                        second[at + 3] += kept(top, mask << 5, halves.far[own + 8]);
                    }
                }
            }
            let sixteenth = 1.0f32 / 16.0f32;
            let scale = half_word(weight, base);
            let minimum = half_word(weight, base + 1);
            #[unroll]
            for token in 0..tokens {
                let at = comptime!(4 * token);
                first[at] = fma(second[at], 16.0f32, first[at]);
                first[at + 1] = fma(second[at + 1], 16.0f32, first[at + 1] * sixteenth);
                first[at + 2] = fma(second[at + 2], 16.0f32, first[at + 2]);
                first[at + 3] = fma(second[at + 3], 16.0f32, first[at + 3] * sixteenth);
                sums[line * tokens + token] = add_scaled(
                    sums[line * tokens + token],
                    scale,
                    weighted(&first, scales, at),
                    minimum,
                    weighted(&halves.totals, minimums, at),
                );
            }
        }
        block += 4;
    }
}

/// Q8_0 (`mv_q8`): adds the lane's part of `height` weight rows times one input row to `sums`.
#[cube]
pub(crate) fn eight_bit_tile(
    weight: &[u16],
    input: &[Quad],
    sums: &mut Array<f32>,
    tile: &Tile,
    #[comptime] height: usize,
) {
    let lane = UNIT_POS_PLANE as usize;
    let part = lane % 4;
    let blocks = tile.columns / 32;
    let mut block = lane / 4;
    while block < blocks {
        let near = input[tile.from + block * 8 + 2 * part];
        let far = input[tile.from + block * 8 + 2 * part + 1];
        #[unroll]
        for line in 0..height {
            let base = tile.line_word(line) + block * 17;
            let codes = base + 1 + 4 * part;
            let low = Vector::<i8, Const<4>>::reinterpret(wide_word(weight, codes));
            let high = Vector::<i8, Const<4>>::reinterpret(wide_word(weight, codes + 2));
            let mut total = 0.0f32;
            #[unroll]
            for place in 0..4usize {
                total += f32::cast_from(low.extract(place)) * near.extract(place);
            }
            #[unroll]
            for place in 0..4usize {
                total += f32::cast_from(high.extract(place)) * far.extract(place);
            }
            sums[line] = fma(total, half_word(weight, base), sums[line]);
        }
        block += 8;
    }
}

/// BF16 (`mv_bf16`), as [`eight_bit_tile`].
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn brain_float_tile(
    weight: &[Vector<u16, Const<4>>],
    input: &[Quad],
    from: usize,
    sums: &mut Array<f32>,
    columns: usize,
    rows: usize,
    row_bytes: usize,
    first_row: usize,
    #[comptime] height: usize,
) {
    let quads = columns / 4;
    let mut quad = UNIT_POS_PLANE as usize;
    while quad < quads {
        let values = input[from + quad];
        #[unroll]
        for line in 0..height {
            let base = clamp_max(first_row + line, rows - 1) * (row_bytes / 8);
            let words =
                Vector::<u32, Const<4>>::cast_from(weight[base + quad]) << Vector::new(16u32);
            sums[line] += Quad::reinterpret(words).dot(values);
        }
        quad += 32;
    }
}
