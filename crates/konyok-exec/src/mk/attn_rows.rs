// SPDX-License-Identifier: Apache-2.0

//! Attention over the rows of several sequences in one launch, as `#[cube]` kernels: the row
//! preparation (norm, rotary position, cache append), the attention of a row whole or in key
//! splits, and the splits' combination. A row's arithmetic is that of the single-sequence kernels
//! (`q_attn_prep`, `q_attn`, `q_attn_split`, `q_attn_comb`), operation for operation; only where a
//! row finds its position and its caches differs.
//!
//! The launch's words: constants in `0..TABLE`, then [`ROW_WORDS`] words per row: its position,
//! the offset of its sequence's K cache (in values), its key splits (1: whole, by `attn_rows`), the
//! offset of its V cache. The table rides in the launch's own constant bytes, so two launches of
//! one command buffer never share one.

use super::index_rows::rotated_value;
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use crate::plan::cx::B;
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;
use konyok_ir::kernel::Encoder;

/// The first word of a launch's table.
pub(crate) const TABLE: usize = 16;
/// Words per row of the attention kernels' table.
pub(crate) const ROW_WORDS: usize = 4;
/// The head size the attention kernels are written for (a unit per value of a head).
pub(crate) const HEAD_DIM: usize = 256;
/// Values of a split's partial: the peak score, the weight, the unnormalised output.
pub(crate) const PARTIAL: usize = HEAD_DIM + 2;
/// Units of a cube.
pub(crate) const THREADS: u32 = 256;

const POSITION: usize = 0;
const KEY_OFFSET: usize = 1;
const SPLITS: usize = 2;
const VALUE_OFFSET: usize = 3;
const PLANES: usize = 8;
/// Four-value vectors per head, and per unit of a plane.
const HEAD_QUADS: usize = HEAD_DIM / 4;
const UNIT_QUADS: usize = 2;

pub(crate) type Quad = Vector<f32, Const<4>>;
type HalfQuad = Vector<half::f16, Const<4>>;

/// Where state `part` of the focused sequence lies, in values of `size` bytes from where a launch
/// over every row binds it ([`Encoder::state_delta`]). `None`: the encoder does not know, or the
/// kernels' four-value vectors and 32-bit indices do not reach it; the caller runs per sequence.
pub(crate) fn state_offset(e: &mut dyn Encoder, part: &B, size: usize) -> Option<u64> {
    let (bytes, size) = (e.state_delta(part.0)?, size as u64);
    let last = bytes.checked_add(part.0.len)? / size;
    (bytes.is_multiple_of(4 * size) && last <= u64::from(u32::MAX)).then_some(bytes / size)
}

/// Word `word` of the launch as an index.
#[cube]
pub(crate) fn index_word(info: &[u64], word: usize) -> usize {
    usize::cast_from(info[word])
}

/// Word `word` of the launch as the float whose bits it holds.
#[cube]
pub(crate) fn float_word(info: &[u64], word: usize) -> f32 {
    f32::reinterpret(u32::cast_from(info[word]))
}

/// Word `word` of `row`'s table entry.
#[cube]
fn row_word(info: &[u64], row: usize, word: usize) -> usize {
    index_word(info, TABLE + row * ROW_WORDS + word)
}

#[cube]
pub(crate) fn sigmoid(value: f32) -> f32 {
    1.0f32 / (1.0f32 + (-value).exp())
}

/// The weight of a partial result with peak score `part` under the overall `peak`.
#[cube]
fn share_of(part: f32, peak: f32) -> f32 {
    select(
        part == f32::new(f32::NEG_INFINITY),
        0.0f32,
        (part - peak).exp(),
    )
}

/// Norm, rotary position and store of every row's heads: queries as `f32` (`queries`) and `half`
/// (`half_queries`), keys and values into the row's own caches at its own position. A cube per
/// (query heads then K/V heads, row), a unit per value of the head. Words: heads, K/V heads, head
/// size, rotated values, rotary base, norm epsilon.
#[cube(launch_unchecked)]
fn prepare_rows(
    query_gates: &[f32],
    key_rows: &[f32],
    value_rows: &[f32],
    query_norm: &[f32],
    key_norm: &[f32],
    queries: &mut [f32],
    keys: &mut [half::f16],
    values: &mut [half::f16],
    half_queries: &mut [half::f16],
    info: &[u64],
) {
    let mut sums = Shared::<[f32]>::new_slice(PLANES);
    let mut normed = Shared::<[f32]>::new_slice(HEAD_DIM);
    let heads = index_word(info, 0);
    let kv_heads = index_word(info, 1);
    let head_dim = index_word(info, 2);
    let rotated = index_word(info, 3);
    let base = float_word(info, 4);
    let eps = float_word(info, 5);
    let row = CUBE_POS_Y as usize;
    let unit = UNIT_POS as usize;
    let cube = CUBE_POS_X as usize;
    let is_query = cube < heads;
    let position = row_word(info, row, POSITION);
    let head = if is_query { cube } else { cube - heads };
    let value = if is_query {
        query_gates[(row * heads + head) * 2 * head_dim + unit]
    } else {
        key_rows[(row * kv_heads + head) * head_dim + unit]
    };
    let gain = if is_query {
        query_norm[unit]
    } else {
        key_norm[unit]
    };
    let square = plane_sum(value * value);
    if UNIT_POS_PLANE == 0 {
        sums[PLANE_POS as usize] = square;
    }
    sync_cube();
    let mut total = 0.0f32;
    for plane in 0..PLANES {
        total += sums[plane];
    }
    let scale = 1.0f32 / (total / f32::cast_from(head_dim) + eps).sqrt();
    normed[unit] = (value * scale) * gain;
    sync_cube();
    let value = rotated_value(&normed, unit, position, rotated, base);
    if is_query {
        let place = (row * heads + head) * head_dim + unit;
        queries[place] = value;
        half_queries[place] = half::f16::cast_from(value);
    } else {
        let place = (position * kv_heads + head) * head_dim + unit;
        let source = (row * kv_heads + head) * head_dim + unit;
        keys[row_word(info, row, KEY_OFFSET) + place] = half::f16::cast_from(value);
        values[row_word(info, row, VALUE_OFFSET) + place] =
            half::f16::cast_from(value_rows[source]);
    }
}

/// Attention of one (query head, row) over the keys `first_key..end_key` of the row's sequence:
/// eight planes, each an online softmax over every eighth key, merged by plane 0. Every unit gets
/// (peak score, weight); plane 0's units also leave their eight unnormalised output values in
/// `merged`. `choice` is the mask of the row's pools; when `listed`, it is the row's list
/// ([`super::attn_lists`]) and the range counts its keys.
#[cube]
#[allow(clippy::too_many_arguments)]
fn attend_keys<Choice: Numeric>(
    queries: &[Quad],
    keys: &[HalfQuad],
    values: &[HalfQuad],
    choice: &[Choice],
    info: &[u64],
    first_key: usize,
    end_key: usize,
    merged: &mut Array<f32>,
    #[comptime] listed: bool,
) -> (f32, f32) {
    let mut peaks = Shared::<[f32]>::new_slice(PLANES);
    let mut weights = Shared::<[f32]>::new_slice(PLANES);
    let mut sums = Shared::<[Quad]>::new_slice(PLANES * HEAD_QUADS);
    let heads = index_word(info, 0);
    let kv_heads = index_word(info, 1);
    let scale = Quad::new(float_word(info, 3));
    let selects = info[4] != 0;
    let pool = index_word(info, 5);
    let head = CUBE_POS_X as usize;
    let row = CUBE_POS_Y as usize;
    let plane = PLANE_POS as usize;
    let quad = UNIT_POS_PLANE as usize * UNIT_QUADS;
    let kv_head = head / (heads / kv_heads);
    let key_base = row_word(info, row, KEY_OFFSET) / 4;
    let value_base = row_word(info, row, VALUE_OFFSET) / 4;
    let known = row_word(info, row, POSITION) + 1;
    let pooled = if selects { known / pool * pool } else { 0usize };
    let first_pool = row * index_word(info, 6);
    let query = (row * heads + head) * HEAD_QUADS + quad;
    let query_low = queries[query] * scale;
    let query_high = queries[query + 1] * scale;
    let mut peak = f32::new(f32::NEG_INFINITY);
    let mut weight = 0.0f32;
    let mut sum_low = Quad::new(0.0f32);
    let mut sum_high = Quad::new(0.0f32);
    let mut slot = first_key + plane;
    while slot < end_key {
        let mut key = slot;
        let mut used = true;
        if comptime![listed] {
            key = usize::cast_from(choice[first_pool + 1 + slot / pool]) * pool + slot % pool;
            used = key < known;
        } else if key < pooled {
            used = choice[first_pool + key / pool] != Choice::from_int(0);
        }
        if used {
            let place = (key * kv_heads + kv_head) * HEAD_QUADS + quad;
            let key_low = Quad::cast_from(keys[key_base + place]);
            let key_high = Quad::cast_from(keys[key_base + place + 1]);
            let score = plane_sum(query_low.dot(key_low) + query_high.dot(key_high));
            let highest = max(peak, score);
            let decay = (peak - highest).exp();
            let part = (score - highest).exp();
            let value_low = Quad::cast_from(values[value_base + place]);
            let value_high = Quad::cast_from(values[value_base + place + 1]);
            sum_low = sum_low * Quad::new(decay) + value_low * Quad::new(part);
            sum_high = sum_high * Quad::new(decay) + value_high * Quad::new(part);
            weight = weight * decay + part;
            peak = highest;
        }
        slot += PLANES;
    }
    if UNIT_POS_PLANE == 0 {
        peaks[plane] = peak;
        weights[plane] = weight;
    }
    sums[plane * HEAD_QUADS + quad] = sum_low;
    sums[plane * HEAD_QUADS + quad + 1] = sum_high;
    sync_cube();
    let mut total_peak = peaks[0];
    let mut total_weight = 0.0f32;
    if PLANE_POS == 0 {
        for other in 1..PLANES {
            total_peak = max(total_peak, peaks[other]);
        }
        #[unroll]
        for lane in 0..8usize {
            merged[lane] = 0.0f32;
        }
        for other in 0..PLANES {
            let share = share_of(peaks[other], total_peak);
            total_weight += weights[other] * share;
            let low = sums[other * HEAD_QUADS + quad];
            let high = sums[other * HEAD_QUADS + quad + 1];
            #[unroll]
            for lane in 0..4usize {
                merged[lane] += low.extract(lane) * share;
                merged[lane + 4] += high.extract(lane) * share;
            }
        }
    }
    (total_peak, total_weight)
}

/// The attention of every row with one split: `out[row][head] = softmax(q k) v * sigmoid(gate)`.
/// A cube per (query head, row). Words: heads, K/V heads, -, scale, whether `keep` selects pools of
/// keys, keys per pool, pools per row of `keep`.
#[cube(launch_unchecked)]
fn attend_rows(
    queries: &[Quad],
    keys: &[HalfQuad],
    values: &[HalfQuad],
    gates: &[f32],
    out: &mut [f32],
    keep: &[u8],
    info: &[u64],
) {
    let row = CUBE_POS_Y as usize;
    if row_word(info, row, SPLITS) < 2 {
        let known = row_word(info, row, POSITION) + 1;
        let mut merged = Array::<f32>::new(8usize);
        let (_, weight) = attend_keys(
            queries,
            keys,
            values,
            keep,
            info,
            0usize,
            known,
            &mut merged,
            false,
        );
        if PLANE_POS == 0 {
            let place = row * index_word(info, 0) + CUBE_POS_X as usize;
            let first = UNIT_POS_PLANE as usize * 8;
            let gate = place * 2 * HEAD_DIM + HEAD_DIM + first;
            #[unroll]
            for lane in 0..8usize {
                out[place * HEAD_DIM + first + lane] =
                    merged[lane] / weight * sigmoid(gates[gate + lane]);
            }
        }
    }
}

/// One split of the keys of every row with several: the unnormalised [`PARTIAL`] of a cube per
/// (query head, row, split). Words: [`attend_rows`]' and keys per split, splits per row of
/// `partials`. When `listed`, `choice` holds a list per row, and its words per row are the list's.
#[cube(launch_unchecked)]
fn attend_splits<Choice: Numeric>(
    queries: &[Quad],
    keys: &[HalfQuad],
    values: &[HalfQuad],
    partials: &mut [f32],
    choice: &[Choice],
    info: &[u64],
    #[comptime] listed: bool,
) {
    let row = CUBE_POS_Y as usize;
    let split = CUBE_POS_Z as usize;
    let splits = row_word(info, row, SPLITS);
    if splits >= 2 && split < splits {
        let known = row_word(info, row, POSITION) + 1;
        let chunk = index_word(info, 7);
        let first_key = split * chunk;
        let mut keys_seen = known;
        if comptime![listed] {
            let list = row * index_word(info, 6);
            keys_seen = usize::cast_from(choice[list]) * index_word(info, 5);
        }
        let end_key = min(keys_seen, first_key + chunk);
        let mut merged = Array::<f32>::new(8usize);
        let (peak, weight) = attend_keys(
            queries,
            keys,
            values,
            choice,
            info,
            first_key,
            end_key,
            &mut merged,
            listed,
        );
        if PLANE_POS == 0 {
            let place = row * index_word(info, 0) + CUBE_POS_X as usize;
            let part = (place * index_word(info, 8) + split) * PARTIAL;
            if UNIT_POS_PLANE == 0 {
                partials[part] = peak;
                partials[part + 1] = weight;
            }
            let first = part + 2 + UNIT_POS_PLANE as usize * 8;
            #[unroll]
            for lane in 0..8usize {
                partials[first + lane] = merged[lane];
            }
        }
    }
}

/// The partials of every row with several splits as its output. A cube per (query head, row).
/// Words: heads, splits per row of `partials`.
#[cube(launch_unchecked)]
fn combine_splits(partials: &[f32], gates: &[f32], out: &mut [f32], info: &[u64]) {
    let row = CUBE_POS_Y as usize;
    let unit = UNIT_POS as usize;
    let splits = row_word(info, row, SPLITS);
    if splits >= 2 {
        let place = row * index_word(info, 0) + CUBE_POS_X as usize;
        let first = place * index_word(info, 1) * PARTIAL;
        let mut peak = f32::new(f32::NEG_INFINITY);
        for split in 0..splits {
            peak = max(peak, partials[first + split * PARTIAL]);
        }
        let mut weight = 0.0f32;
        let mut sum = 0.0f32;
        for split in 0..splits {
            let part = first + split * PARTIAL;
            let share = share_of(partials[part], peak);
            weight += partials[part + 1] * share;
            sum += partials[part + 2 + unit] * share;
        }
        out[place * HEAD_DIM + unit] =
            sum / weight * sigmoid(gates[place * 2 * HEAD_DIM + HEAD_DIM + unit]);
    }
}

/// `$kernel` on `$target` in cubes of `$threads` units: a buffer per `$buffer`, then the values fixed
/// at compile time.
macro_rules! kernel_on {
    ($kernel:path, $threads:expr, $target:ident, [$($buffer:ident),+] $(, $fixed:expr)*) => {
        Box::new(<$kernel>::new(
            Target::settings($threads),
            $target.device,
            $target.runtime,
            $($buffer(),)+
            $($fixed),*
        ))
    };
}
pub(crate) use kernel_on;

/// Registers `#[cube]` kernels: units of a cube, then entry name, kernel, its buffers.
macro_rules! entries {
    (
        $threads:expr;
        $($entry:ident = $name:expr, $kernel:path, [$($buffer:ident),+] $(, ($($fixed:expr),+))?;)+
    ) => {$(
        struct $entry;

        impl Plugin for $entry {
            fn id(&self) -> &'static str {
                $name
            }
        }

        impl CubeEntry for $entry {
            fn kernel(&self, target: Target) -> Box<dyn CubeKernel> {
                $crate::mk::attn_rows::kernel_on!($kernel, $threads, target, [$($buffer),+] $($(, $fixed)+)?)
            }
        }

        konyok_core::register!(CubeEntryRegistry, $entry);
    )+};
}
pub(crate) use entries;

entries! {
    THREADS;
    PrepareRows = "attn_prep_rows", prepare_rows::PrepareRows,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer];
    AttendRows = "attn_rows", attend_rows::AttendRows,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer];
    AttendSplits = "attn_split_rows", attend_splits::AttendSplits<u8>,
        [buffer, buffer, buffer, buffer, buffer, buffer], (false);
    AttendListed = "attn_split_lists", attend_splits::AttendSplits<u32>,
        [buffer, buffer, buffer, buffer, buffer, buffer], (true);
    CombineSplits = "attn_combine_rows", combine_splits::CombineSplits,
        [buffer, buffer, buffer, buffer];
}
