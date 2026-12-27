// SPDX-License-Identifier: Apache-2.0

//! What the [`Fmt::dot_unit`](super::Fmt::dot_unit) overrides of `dq/<fmt>.rs` share: reads of the
//! packed words at a byte offset, and the four-wide dots of signed bytes and of grid entries.

use super::fmt::{Grid, U2};
use crate::cube::kernels::F4;
use cubecl::prelude::{ComptimeOption, *};
use half::f16;
use konyok_backend::cubecl;

/// The little-endian 32 bits at byte `at` (any alignment): two aligned words, funnel-shifted
/// (the second word is read always: the upload pads two words).
#[cube]
pub(crate) fn word_at(w: &Tensor<i32>, at: usize) -> u32 {
    let first = at / 4;
    let shift = ((at % 4) * 8) as u32;
    let low = u32::reinterpret(w[first]);
    let high = u32::reinterpret(w[first + 1]);
    (low >> shift) | ((high << 1) << (31 - shift))
}

/// `count` little-endian words from byte `at` (any alignment): `count + 1` aligned loads,
/// funnel-shifted pairwise (not two loads per word as [`word_at`]).
#[cube]
pub(crate) fn words_at(
    w: &Tensor<i32>,
    at: usize,
    out: &mut Array<u32>,
    #[comptime] count: usize,
) {
    let first = at / 4;
    let shift = ((at % 4) * 8) as u32;
    let mut low = u32::reinterpret(w[first]);
    #[unroll]
    for i in 0..count {
        let high = u32::reinterpret(w[first + i + 1]);
        out[i] = (low >> shift) | ((high << 1) << (31 - shift));
        low = high;
    }
}

/// The two code words of 32-value part `part` of the i-quant block at byte `b`, after its `d`.
#[cube]
pub(crate) fn part_codes(w: &Tensor<i32>, b: usize, part: usize) -> (u32, u32) {
    let mut codes = Array::<u32>::new(2usize);
    words_at(w, b + 2 + 8 * part, &mut codes, 2usize);
    (codes[0], codes[1])
}

/// The byte at `at`.
#[cube]
pub(crate) fn byte_at(w: &Tensor<i32>, at: usize) -> u32 {
    (u32::reinterpret(w[at / 4]) >> (((at % 4) * 8) as u32)) & 0xFF
}

/// The f16 at byte `at` (even), as f32.
#[cube]
pub(crate) fn half_at(w: &Tensor<i32>, at: usize) -> f32 {
    let word = u32::reinterpret(w[at / 4]);
    let bits = (word >> (((at % 4) * 8) as u32)) & 0xFFFF;
    f32::cast_from(Vector::<f16, Const<2>>::reinterpret(bits).extract(0usize))
}

/// Four signed bytes (a little-endian word) as f32.
#[cube]
pub(crate) fn signed_bytes(word: u32) -> F4 {
    F4::cast_from(Vector::<i8, Const<4>>::reinterpret(word))
}

/// The horizontal sum of `a * b`: an fma chain, as MSL's `dot` (a vector product and three adds
/// measured slower on IQ2).
#[cube]
pub(crate) fn dot(a: F4, b: F4) -> f32 {
    let sum = a.extract(0usize) * b.extract(0usize);
    let sum = fma(a.extract(1usize), b.extract(1usize), sum);
    let sum = fma(a.extract(2usize), b.extract(2usize), sum);
    fma(a.extract(3usize), b.extract(3usize), sum)
}

/// The seven stored sign bits of an i-quant grid entry with their parity as the eighth
/// (`ksigns_iq2xs`).
#[cube]
pub(crate) fn with_parity(signs: u32) -> u32 {
    signs | ((signs.count_ones() & 1u32) << 7)
}

/// Four grid bytes (non-zero, < 128) with four sign bits as signed values: per byte
/// `(g ^ 0xFF) + 1 = -g` where the bit is set (no carries: the bytes are non-zero).
#[cube]
fn with_signs(entry: u32, signs: u32) -> F4 {
    let ones = (signs * 0x0020_4081u32) & 0x0101_0101u32;
    signed_bytes((entry ^ (ones * 0xFFu32)) + ones)
}

/// Two-word grid entry `index`: from the cube's staged copy or the global table.
#[cube]
#[allow(unused_assignments)]
fn pair_entry(grid: &Grid<'_>, index: usize) -> U2 {
    let mut entry = U2::new(0u32);
    #[comptime]
    match &grid.staged_pairs {
        ComptimeOption::Some(staged) => {
            entry = staged[index];
        }
        ComptimeOption::None => {
            #[comptime]
            match &grid.pairs {
                ComptimeOption::Some(pairs) => {
                    entry = pairs[index];
                }
                ComptimeOption::None => {
                    entry = U2::new(u32::reinterpret(grid.words[2 * index]));
                    entry.insert(1usize, u32::reinterpret(grid.words[2 * index + 1]));
                }
            }
        }
    }
    entry
}

/// One-word grid entry `index`: from the cube's staged copy or the global table.
#[cube]
#[allow(unused_assignments)]
fn word_entry(grid: &Grid<'_>, index: usize) -> u32 {
    let mut entry = 0u32;
    #[comptime]
    match &grid.staged_words {
        ComptimeOption::Some(staged) => {
            entry = staged[index];
        }
        ComptimeOption::None => {
            entry = u32::reinterpret(grid.words[index]);
        }
    }
    entry
}

/// One 8-value grid entry with the sign bits `signs` (0..8), dotted with `low` and `high`.
#[cube]
pub(crate) fn dot_pair(grid: &Grid<'_>, index: u32, signs: u32, low: F4, high: F4) -> f32 {
    let entry = pair_entry(grid, index as usize);
    dot(with_signs(entry.extract(0usize), signs & 0xF), low)
        + dot(with_signs(entry.extract(1usize), (signs >> 4) & 0xF), high)
}

/// Two 4-value grid entries with the sign bits `signs` (0..8), dotted with `low` and `high`.
#[cube]
pub(crate) fn dot_words(
    grid: &Grid<'_>,
    first: u32,
    second: u32,
    signs: u32,
    low: F4,
    high: F4,
) -> f32 {
    let first = word_entry(grid, first as usize);
    let second = word_entry(grid, second as usize);
    dot(with_signs(first, signs & 0xF), low) + dot(with_signs(second, (signs >> 4) & 0xF), high)
}

/// The dots of the two halves of an IQ2 step, each times its 4-bit scale `0.5 + s` of `scales`.
#[cube]
pub(crate) fn scale_halves(scales: u32, first: f32, second: f32) -> f32 {
    (0.5f32 + f32::cast_from(scales & 0xF)) * first + (0.5f32 + f32::cast_from(scales >> 4)) * second
}
