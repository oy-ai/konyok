// SPDX-License-Identifier: Apache-2.0

//! The hyper-connection streams as `#[cube]` kernels under the names and launches of `q_hc_pre` (the
//! previous block's combine, a stream's norm, the partial dots of the inject rows) and
//! `q_hc_upmix_s*` (the low-rank up projection fused with the gated mix of the streams).

use super::attn_rows::{entries, float_word, index_word, sigmoid};
use super::tile_dot::Quad;
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Units of a cube of the norm.
pub(crate) const NORM_THREADS: usize = 256;
/// Planes of such a cube.
pub(crate) const PLANES: usize = 8;
/// The most streams, and the inject rows of one.
const STREAMS: usize = 4;
/// Values per unit of the longest stream one cube norms and writes in one go.
const WHOLE: usize = 24;
/// Values whose loads are issued before they are summed.
const AHEAD: usize = 4;
/// Cubes of a stream whose every load [`norm_part`] issues at once, and the most partials it sums.
const SPLIT: usize = 8;
const PARTIALS: usize = 32;
/// Loads of a unit that stages the rows of the up projection, issued before the first is stored.
const STAGE_AHEAD: usize = 5;
/// Units of a cube of the up projection.
const UP_THREADS: usize = 128;
/// Activation rows a cube of the up projection works on at a time.
const UP_TOKENS: usize = 8;
/// The most blocks of a row of the up projection, their 32-bit words, and the words one spans.
const UP_BLOCKS: usize = 16;
const BLOCK_WORDS: usize = 9;

/// The sum of `value` over the 256 units of the cube, the planes' parts in order.
#[cube]
pub(crate) fn cube_total(value: f32, parts: &mut Shared<[f32]>) -> f32 {
    let part = plane_sum(value);
    sync_cube();
    if UNIT_POS_PLANE == 0 {
        parts[PLANE_POS as usize] = part;
    }
    sync_cube();
    let mut total = 0.0f32;
    #[unroll]
    for plane in 0..PLANES {
        total += parts[plane];
    }
    total
}

/// `1 / rms` of a row of `width` values with the sum of squares `squares`.
#[cube]
pub(crate) fn norm_scale(squares: f32, width: usize, eps: f32) -> f32 {
    1.0f32 / (squares / f32::cast_from(width as i32) + eps).sqrt()
}

/// A stream of a row: its first value, its first value in the weights, the first of the block
/// output's row, whether that is added, and by which weight.
#[derive(CubeType, Clone, Copy)]
struct Stream {
    first: usize,
    own: usize,
    block: usize,
    combine: bool,
    weight: f32,
}

/// Value `at` of the stream after the combine.
#[cube]
fn combined(streams: &[f32], block: &[f32], stream: &Stream, at: usize) -> f32 {
    let mut value = streams[stream.first + at];
    if stream.combine {
        value += block[stream.block + at] * stream.weight;
    }
    value
}

/// The weight of the block output in a stream: the sum of `partials` values of `scatter`, `count` apart
/// from `first` on.
#[cube]
fn combine_weight(scatter: &[f32], first: usize, partials: usize, count: usize) -> f32 {
    let mut total = 0.0f32;
    let mut part = 0usize;
    while part + PLANES <= partials {
        let mut values = Array::<f32>::new(PLANES);
        #[unroll]
        for ahead in 0..PLANES {
            values[ahead] = scatter[first + (part + ahead) * count];
        }
        #[unroll]
        for ahead in 0..PLANES {
            total += values[ahead];
        }
        part += PLANES;
    }
    while part < partials {
        total += scatter[first + part * count];
        part += 1;
    }
    scatter_weight(total, count)
}

/// The weight of the block output for the sum `total` of a stream's partials.
#[cube]
fn scatter_weight(total: f32, count: usize) -> f32 {
    2.0f32 * sigmoid(total * (1.0f32 / f32::cast_from(count as i32)))
}

/// Adds `value` times its weight of each inject row to `dots`.
#[cube]
fn add_inject(
    weight: &[f32],
    dots: &mut Array<f32>,
    value: f32,
    at: usize,
    row_values: usize,
    count: usize,
) {
    #[unroll]
    for row in 0..STREAMS {
        if row < count {
            dots[row] += value * weight[row * row_values + at];
        }
    }
}

/// Sums `dots` over the cube into `out`, one value per inject row from `first` on.
#[cube]
fn store_inject(
    dots: &Array<f32>,
    parts: &mut Shared<[f32]>,
    out: &mut [f32],
    first: usize,
    count: usize,
) {
    #[unroll]
    for row in 0..STREAMS {
        let part = plane_sum(dots[row]);
        if UNIT_POS_PLANE == 0 {
            parts[row * PLANES + PLANE_POS as usize] = part;
        }
    }
    sync_cube();
    let row = UNIT_POS as usize;
    if row < count {
        let mut total = 0.0f32;
        #[unroll]
        for plane in 0..PLANES {
            total += parts[row * PLANES + plane];
        }
        out[first + row] = total;
    }
}

/// Norms, and stores, a stream that one cube holds whole; the partial dots of its inject rows go to
/// `dots`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn norm_whole(
    streams: &[f32],
    block: &[f32],
    norm: &[f32],
    inject: &[f32],
    normed: &mut [f32],
    streams_out: &mut [f32],
    half_normed: &mut [half::f16],
    dots: &mut Array<f32>,
    parts: &mut Shared<[f32]>,
    stream: &Stream,
    width: usize,
    count: usize,
    eps: f32,
    forms: u32,
    with_inject: bool,
) {
    let unit = UNIT_POS as usize;
    let row_values = count * width;
    let mut values = Array::<f32>::new(WHOLE);
    let mut squares = 0.0f32;
    #[unroll]
    for step in 0..WHOLE {
        let at = unit + step * NORM_THREADS;
        let mut value = 0.0f32;
        if at < width {
            value = combined(streams, block, stream, at);
        }
        values[step] = value;
        squares += value * value;
    }
    let scale = norm_scale(cube_total(squares, parts), width, eps);
    #[unroll]
    for step in 0..WHOLE {
        let at = unit + step * NORM_THREADS;
        if at < width {
            if stream.combine {
                streams_out[stream.first + at] = values[step];
            }
            let value = (values[step] * scale) * norm[stream.own + at];
            if forms & 2 == 0 {
                normed[stream.first + at] = value;
            }
            if forms & 1 != 0 {
                half_normed[stream.first + at] = half::f16::cast_from(value);
            }
            if with_inject {
                add_inject(inject, dots, value, stream.own + at, row_values, count);
            }
        }
    }
}

/// This unit's part of the sum of squares of a stream that several cubes write, a product rounded by
/// adding `nothing`.
#[cube]
fn split_squares(
    streams: &[f32],
    block: &[f32],
    stream: &Stream,
    width: usize,
    nothing: f32,
) -> f32 {
    let mut squares = 0.0f32;
    let mut at = UNIT_POS as usize;
    while at + (AHEAD - 1) * NORM_THREADS < width {
        let mut values = Array::<f32>::new(AHEAD);
        let mut added = Array::<f32>::new(AHEAD);
        #[unroll]
        for ahead in 0..AHEAD {
            let place = at + ahead * NORM_THREADS;
            values[ahead] = streams[stream.first + place];
            added[ahead] = 0.0f32;
            if stream.combine {
                added[ahead] = block[stream.block + place];
            }
        }
        #[unroll]
        for ahead in 0..AHEAD {
            let mut value = values[ahead];
            if stream.combine {
                value += fma(added[ahead], stream.weight, nothing);
            }
            squares += value * value;
        }
        at += AHEAD * NORM_THREADS;
    }
    while at < width {
        let value = combined(streams, block, stream, at);
        squares += value * value;
        at += NORM_THREADS;
    }
    squares
}

/// One of [`SPLIT`] cubes of a stream of `SPLIT * NORM_THREADS` values: the arithmetic of the general
/// path, with every load issued before the first result is used, so the cube waits for memory once.
/// `nothing` is a zero the compiler does not know: it fixes the order of the last product, which fast
/// math otherwise picks by the order of the loads.
#[cube]
#[allow(clippy::too_many_arguments)]
fn norm_part(
    streams: &[f32],
    block: &[f32],
    scatter: &[f32],
    norm: &[f32],
    inject: &[f32],
    normed: &mut [f32],
    streams_out: &mut [f32],
    dots: &mut Array<f32>,
    parts: &mut Shared<[f32]>,
    stream: &Stream,
    first_partial: usize,
    partials: usize,
    part: usize,
    width: usize,
    count: usize,
    eps: f32,
    with_inject: bool,
    nothing: f32,
) {
    let unit = UNIT_POS as usize;
    let at = part * NORM_THREADS + unit;
    let own = stream.own + at;
    let mut shares = Array::<f32>::new(PARTIALS);
    let mut values = Array::<f32>::new(SPLIT);
    let mut added = Array::<f32>::new(SPLIT);
    let mut rows = Array::<f32>::new(STREAMS);
    #[unroll]
    for step in 0..SPLIT {
        values[step] = streams[stream.first + step * NORM_THREADS + unit];
        added[step] = 0.0f32;
        if stream.combine {
            added[step] = block[stream.block + step * NORM_THREADS + unit];
        }
    }
    #[unroll]
    for place in 0..PARTIALS {
        shares[place] = 0.0f32;
        if stream.combine && place < partials {
            shares[place] = scatter[first_partial + place * count];
        }
    }
    let own_norm = norm[own];
    #[unroll]
    for row in 0..STREAMS {
        rows[row] = 0.0f32;
        if with_inject && row < count {
            rows[row] = inject[row * count * width + own];
        }
    }
    let mut weight = 0.0f32;
    if stream.combine {
        let mut total = 0.0f32;
        #[unroll]
        for place in 0..PARTIALS {
            total += shares[place];
        }
        weight = scatter_weight(total, count);
    }
    let mut squares = 0.0f32;
    let mut whole = 0.0f32;
    #[unroll]
    for step in 0..SPLIT {
        let mut value = values[step];
        if step == part {
            whole = value;
            if stream.combine {
                whole += added[step] * weight;
            }
        }
        if stream.combine {
            value += fma(added[step], weight, nothing);
        }
        squares = fma(value, value, squares);
    }
    let scale = norm_scale(cube_total(squares, parts), width, eps);
    if stream.combine {
        streams_out[stream.first + at] = whole;
    }
    let value = fma(whole, scale, nothing) * own_norm;
    normed[stream.first + at] = value;
    #[unroll]
    for row in 0..STREAMS {
        dots[row] += value * rows[row];
    }
}

/// `q_hc_pre`. The words: values of a stream, streams, epsilon, whether to combine, to norm, to
/// inject, cubes per stream, partials per row of `scatter`, and for `half_normed` 1 (written too) or
/// 3 (written alone). Grid: (streams * cubes per stream, rows, 1).
///
/// The sum of squares of a split stream rounds the combine's product before it adds it, as the MSL
/// kernel does there and nowhere else: `nothing` is a zero the compiler does not know, so it cannot
/// fuse the two.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stream_norm(
    streams: &[f32],
    block: &[f32],
    scatter: &[f32],
    norm: &[f32],
    inject: &[f32],
    normed: &mut [f32],
    inject_out: &mut [f32],
    streams_out: &mut [f32],
    half_normed: &mut [half::f16],
    info: &[u64],
) {
    let mut parts = Shared::<[f32]>::new_slice(PLANES);
    let mut inject_parts = Shared::<[f32]>::new_slice(STREAMS * PLANES);
    let width = index_word(info, 0);
    let count = index_word(info, 1);
    let eps = float_word(info, 2);
    let combine = info[3] != 0;
    let with_norm = info[4] != 0;
    let with_inject = info[5] != 0;
    let split = index_word(info, 6);
    let partials = index_word(info, 7);
    let forms = u32::cast_from(info[8]);
    let cube = CUBE_POS_X as usize;
    let own_stream = cube / split;
    let part = cube % split;
    let row = CUBE_POS_Y as usize;
    let unit = UNIT_POS as usize;
    let mut stream = Stream {
        first: (row * count + own_stream) * width,
        own: own_stream * width,
        block: row * width,
        combine,
        weight: 0.0f32,
    };
    let first_partial = row * partials * count + own_stream;
    let at_once =
        with_norm && split == SPLIT && width == SPLIT * NORM_THREADS && partials <= PARTIALS;
    if combine && !at_once {
        stream.weight = combine_weight(scatter, first_partial, partials, count);
    }
    let row_values = count * width;
    let mut dots = Array::<f32>::new(STREAMS);
    #[unroll]
    for place in 0..STREAMS {
        dots[place] = 0.0f32;
    }
    if at_once {
        let nothing = f32::reinterpret(u32::cast_from(info[0] >> 32));
        norm_part(
            streams,
            block,
            scatter,
            norm,
            inject,
            normed,
            streams_out,
            &mut dots,
            &mut parts,
            &stream,
            first_partial,
            partials,
            part,
            width,
            count,
            eps,
            with_inject,
            nothing,
        );
        if with_inject {
            let first = ((row * count + own_stream) * split + part) * count;
            store_inject(&dots, &mut inject_parts, inject_out, first, count);
        }
    } else if split == 1 && width <= WHOLE * NORM_THREADS && with_norm {
        norm_whole(
            streams,
            block,
            norm,
            inject,
            normed,
            streams_out,
            half_normed,
            &mut dots,
            &mut parts,
            &stream,
            width,
            count,
            eps,
            forms,
            with_inject,
        );
        if with_inject {
            let first = (row * count + own_stream) * count;
            store_inject(&dots, &mut inject_parts, inject_out, first, count);
        }
    } else {
        let per_cube = width / split;
        let end = (part + 1) * per_cube;
        if with_norm {
            let nothing = f32::reinterpret(u32::cast_from(info[0] >> 32));
            let squares = split_squares(streams, block, &stream, width, nothing);
            let scale = norm_scale(cube_total(squares, &mut parts), width, eps);
            let mut at = part * per_cube + unit;
            while at < end {
                let whole = combined(streams, block, &stream, at);
                if combine {
                    streams_out[stream.first + at] = whole;
                }
                let value = (whole * scale) * norm[stream.own + at];
                normed[stream.first + at] = value;
                if with_inject {
                    add_inject(inject, &mut dots, value, stream.own + at, row_values, count);
                }
                at += NORM_THREADS;
            }
            if with_inject {
                let first = ((row * count + own_stream) * split + part) * count;
                store_inject(&dots, &mut inject_parts, inject_out, first, count);
            }
        } else if combine {
            let mut at = part * per_cube + unit;
            while at < end {
                streams_out[stream.first + at] = combined(streams, block, &stream, at);
                at += NORM_THREADS;
            }
        }
    }
}

/// The four signed bytes of `packed`.
#[cube]
fn four_bytes(packed: u32) -> Quad {
    Quad::cast_from(Vector::<i8, Const<4>>::reinterpret(packed))
}

/// Block `block` of the staged row at half word `row` times the low-rank rows of `tokens` rows, the first
/// at quad `first_low`, added to `sums`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn add_block(
    staged: &Shared<[u32]>,
    low: &[Quad],
    sums: &mut Array<f32>,
    row: usize,
    block: usize,
    first_low: usize,
    rank: usize,
    tokens: usize,
) {
    let half = row + block * 17;
    let first = half / 2;
    let odd = half % 2 == 1;
    let mut words = Array::<u32>::new(BLOCK_WORDS);
    #[unroll]
    for word in 0..BLOCK_WORDS {
        words[word] = staged[first + word];
    }
    let scale_bits = select(odd, words[0] >> 16, words[0] & 0xffff);
    let scale = f32::cast_from(half::f16::reinterpret(u16::cast_from(scale_bits)));
    let mut codes = Array::<Quad>::new(8usize);
    #[unroll]
    for quad in 0..8usize {
        let shifted = (words[quad] >> 16) | (words[quad + 1] << 16);
        codes[quad] = four_bytes(select(odd, words[quad + 1], shifted));
    }
    #[unroll]
    for token in 0..UP_TOKENS {
        if token < tokens {
            let from = first_low + (token * rank + block * 32) / 4;
            let mut total = 0.0f32;
            #[unroll]
            for quad in 0..8usize {
                total += low[from + quad].dot(codes[quad]);
            }
            sums[token] += total * scale;
        }
    }
}

/// Copies the rows of the `columns` values from `first` on of every stream into cube memory.
#[cube]
fn stage_rows(
    weight: &[Vector<u32, Const<4>>],
    staged: &mut Shared<[u32]>,
    first: usize,
    width: usize,
    count: usize,
    row_bytes: usize,
    #[comptime] columns: usize,
) {
    let per_stream = columns * row_bytes / 16;
    let end = count * per_stream;
    let mut at = UNIT_POS as usize;
    while at < end {
        let mut words = Array::<Vector<u32, Const<4>>>::new(STAGE_AHEAD);
        #[unroll]
        for ahead in 0..STAGE_AHEAD {
            let place = at + ahead * UP_THREADS;
            words[ahead] = Vector::empty();
            if place < end {
                let start = (place / per_stream * width + first) * row_bytes / 16;
                words[ahead] = weight[start + place % per_stream];
            }
        }
        #[unroll]
        for ahead in 0..STAGE_AHEAD {
            let place = at + ahead * UP_THREADS;
            if place < end {
                #[unroll]
                for word in 0..4usize {
                    staged[place * 4 + word] = words[ahead].extract(word);
                }
            }
        }
        at += STAGE_AHEAD * UP_THREADS;
    }
}

/// `q_hc_upmix_s` (`columns` 8) and `q_hc_upmix_s4` (4): the Q8_0 rows of `columns` values of every
/// stream are staged in cube memory once and dotted with the low-rank rows of the call, [`UP_TOKENS`] at
/// a time; then `out = mean over the streams of normed * sigmoid(gate)`. The words: values of a stream,
/// streams, rank, bytes per weight row, rows. Grid: (values / `columns`, 1, 1).
#[cube(launch_unchecked)]
fn gated_mix(
    weight: &[Vector<u32, Const<4>>],
    low: &[Quad],
    normed: &[f32],
    out: &mut [f32],
    info: &[u64],
    #[comptime] columns: usize,
) {
    let mut staged =
        Shared::<[u32]>::new_slice(comptime![STREAMS * columns * UP_BLOCKS * 34 / 4 + 1]);
    let mut gates = Shared::<[f32]>::new_slice(comptime![UP_TOKENS * STREAMS * columns]);
    let width = index_word(info, 0);
    let count = index_word(info, 1);
    let rank = index_word(info, 2);
    let row_bytes = index_word(info, 3);
    let all_tokens = index_word(info, 4);
    let first = CUBE_POS_X as usize * columns;
    let unit = UNIT_POS as usize;
    let blocks = rank / 32;
    stage_rows(weight, &mut staged, first, width, count, row_bytes, columns);
    sync_cube();
    let units = comptime![UP_THREADS / (STREAMS * columns)];
    let line = unit / units;
    let share = unit % units;
    let stream = line / columns;
    let mut done = 0usize;
    while done < all_tokens {
        let tokens = min(all_tokens - done, UP_TOKENS);
        let own_token = unit / columns;
        let value = first + unit % columns;
        let mixes = own_token < tokens && value < width;
        let base = (done + own_token) * count * width + value;
        let mut mixed = Array::<f32>::new(STREAMS);
        #[unroll]
        for stream in 0..STREAMS {
            mixed[stream] = 0.0f32;
            if mixes && stream < count {
                mixed[stream] = normed[base + stream * width];
            }
        }
        let mut sums = Array::<f32>::new(UP_TOKENS);
        #[unroll]
        for token in 0..UP_TOKENS {
            sums[token] = 0.0f32;
        }
        if stream < count {
            let mut block = share;
            while block < blocks {
                add_block(
                    &staged,
                    low,
                    &mut sums,
                    line * (row_bytes / 2),
                    block,
                    done * rank / 4,
                    rank,
                    tokens,
                );
                block += units;
            }
        }
        #[unroll]
        for token in 0..UP_TOKENS {
            if token < tokens {
                let mut total = sums[token];
                total += plane_shuffle_xor(total, 1);
                total += plane_shuffle_xor(total, 2);
                if comptime![columns == 4] {
                    total += plane_shuffle_xor(total, 4);
                }
                if share == 0 && stream < count {
                    gates[token * STREAMS * columns + line] = total;
                }
            }
        }
        sync_cube();
        if mixes {
            let gate = own_token * STREAMS * columns + unit % columns;
            let mut total = mixed[0] * sigmoid(gates[gate]);
            #[unroll]
            for stream in 1..STREAMS {
                if stream < count {
                    total += mixed[stream] * sigmoid(gates[gate + stream * columns]);
                }
            }
            out[(done + own_token) * width + value] =
                total * (1.0f32 / f32::cast_from(count as i32));
        }
        done += UP_TOKENS;
        if done < all_tokens {
            sync_cube();
        }
    }
}

/// `q_hc_mixed`: `out = mean over the streams of normed * sigmoid(gate)` from stored gates. The words:
/// values of a stream, streams. Grid: (tiles of values, rows, 1).
#[cube(launch_unchecked)]
fn stored_mix(normed: &[f32], gates: &[f32], out: &mut [f32], info: &[u64]) {
    let width = index_word(info, 0);
    let count = index_word(info, 1);
    let row = CUBE_POS_Y as usize;
    let value = CUBE_POS_X as usize * NORM_THREADS + UNIT_POS as usize;
    if value < width {
        let base = row * count * width + value;
        let mut total = normed[base] * sigmoid(gates[base]);
        for stream in 1..count {
            let at = base + stream * width;
            total += normed[at] * sigmoid(gates[at]);
        }
        out[row * width + value] = total * (1.0f32 / f32::cast_from(count as i32));
    }
}

entries! {
    NORM_THREADS as u32;
    StreamNorm = "q_hc_pre", stream_norm::StreamNorm,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer];
    StoredMix = "q_hc_mixed", stored_mix::StoredMix, [buffer, buffer, buffer, buffer];
}

entries! {
    UP_THREADS as u32;
    WideMix = "q_hc_upmix_s", gated_mix::GatedMix, [buffer, buffer, buffer, buffer, buffer], (8usize);
    NarrowMix = "q_hc_upmix_s4", gated_mix::GatedMix,
        [buffer, buffer, buffer, buffer, buffer], (4usize);
}
