// SPDX-License-Identifier: Apache-2.0

//! The indexer's caches over the rows of several sequences in one launch, as `#[cube]` kernels:
//! the raw index keys of every row, and the pooled key of every block of positions the call
//! completes. A row's and a block's arithmetic is that of the single-sequence kernels
//! (`q_idx_store`, `q_idx_pool`), operation for operation.
//!
//! The launch's words: constants in `0..TABLE`, then per row [`STORE_WORDS`] words (its position,
//! the offset of its sequence's raw keys) or per block [`POOL_WORDS`] words (the block, the offset
//! of its sequence's raw keys, the offset of its pooled keys); offsets in values.

use super::attn_rows::{TABLE, entries, float_word, index_word};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Words per row of the store's table.
pub(crate) const STORE_WORDS: usize = 2;
/// Words per block of the pool's table.
pub(crate) const POOL_WORDS: usize = 3;
/// The index key size the kernels are written for (a unit per value).
pub(crate) const INDEX_DIM: usize = 128;
/// Units of a cube.
pub(crate) const THREADS: u32 = INDEX_DIM as u32;

const PLANES: usize = 4;

/// `raw[position] = rows[row]` in the row's own cache. A cube per row.
#[cube(launch_unchecked)]
fn store_keys(rows: &[f32], raw: &mut [f32], info: &[u64]) {
    let row = CUBE_POS_X as usize;
    let unit = UNIT_POS as usize;
    let position = index_word(info, TABLE + row * STORE_WORDS);
    let base = index_word(info, TABLE + row * STORE_WORDS + 1);
    raw[base + position * INDEX_DIM + unit] = rows[row * INDEX_DIM + unit];
}

/// The pooled key of a block: the mean of its raw keys, normed and rotated to the block's first
/// position. A cube per block. Words: keys per block, norm epsilon, rotated values, rotary base.
#[cube(launch_unchecked)]
fn pool_keys(raw: &[f32], key_norm: &[f32], pooled: &mut [f32], info: &[u64]) {
    let mut normed = Shared::<[f32]>::new_slice(INDEX_DIM);
    let mut squares = Shared::<[f32]>::new_slice(PLANES);
    let table = TABLE + CUBE_POS_X as usize * POOL_WORDS;
    let block = index_word(info, table);
    let raw_base = index_word(info, table + 1);
    let pooled_base = index_word(info, table + 2);
    let pool = index_word(info, 0);
    let eps = float_word(info, 1);
    let rotated = index_word(info, 2);
    let base = float_word(info, 3);
    let unit = UNIT_POS as usize;
    let first = raw_base + block * pool * INDEX_DIM + unit;
    let mut value = raw[first];
    for key in 1..pool {
        value += raw[first + key * INDEX_DIM];
    }
    value *= 1.0f32 / f32::cast_from(pool);
    let square = plane_sum(value * value);
    if UNIT_POS_PLANE == 0 {
        squares[PLANE_POS as usize] = square;
    }
    sync_cube();
    let mut total = 0.0f32;
    for plane in 0..PLANES {
        total += squares[plane];
    }
    let scale = 1.0f32 / (total / f32::cast_from(INDEX_DIM as u32) + eps).sqrt();
    normed[unit] = (value * scale) * key_norm[unit];
    sync_cube();
    pooled[pooled_base + block * INDEX_DIM + unit] =
        rotated_value(&normed, unit, block * pool, rotated, base);
}

/// Value `unit` of the vector in shared memory, its first `rotated` values rotated to `position`.
/// The second half's fused product is spelled out: the compiler fuses the other one here than in the
/// single-sequence kernels, a last-bit difference.
#[cube]
pub(crate) fn rotated_value(
    values: &Shared<[f32]>,
    unit: usize,
    position: usize,
    rotated: usize,
    base: f32,
) -> f32 {
    let half_turn = rotated / 2;
    let mut value = values[unit];
    if unit < rotated {
        let pair = if unit < half_turn {
            unit
        } else {
            unit - half_turn
        };
        let exponent = -2.0f32 * f32::cast_from(pair) / f32::cast_from(rotated);
        let angle = f32::cast_from(position) * base.powf(exponent);
        let cosine = angle.cos();
        let sine = angle.sin();
        let first = values[pair];
        let second = values[pair + half_turn];
        value = select(
            unit < half_turn,
            first * cosine - second * sine,
            fma(second, cosine, first * sine),
        );
    }
    value
}

entries! {
    THREADS;
    StoreKeys = "index_store_rows", store_keys::StoreKeys, [buffer, buffer, buffer];
    PoolKeys = "index_pool_rows", pool_keys::PoolKeys, [buffer, buffer, buffer, buffer];
}
