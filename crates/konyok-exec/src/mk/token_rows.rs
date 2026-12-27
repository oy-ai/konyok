// SPDX-License-Identifier: Apache-2.0

//! The rows a token brings in, as `#[cube]` kernels under the names and launches of `q_embed` (its
//! table row in every stream) and `q_ple_gate` (its n-gram row, gated by each stream).

use super::attn_rows::{entries, float_word, index_word, sigmoid};
use super::stream_mix::{NORM_THREADS, PLANES, cube_total, norm_scale};
use super::tile_dot::{half_word, signed_byte};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Values of a block of the table.
const BLOCK: usize = 32;
/// 16-bit words of a block of bytes: its scale, then a byte per value. A block of codes has fewer:
/// half a byte per value.
const BYTE_BLOCK_WORDS: usize = 1 + BLOCK / 2;

/// The value of a code of half a byte: a byte of the two words of `info` from `first` on.
#[cube]
fn code_value(info: &[u64], first: usize, code: u32) -> f32 {
    let values = info[first + (code / 8) as usize] >> u64::cast_from(8 * (code % 8));
    f32::cast_from(i32::cast_from((u32::cast_from(values & 0xff)) ^ 0x80) - 128)
}

/// `q_embed`: the row of each token in every stream; a token past the table reads row 0. A block of
/// the table is a half-float scale and 32 values: signed bytes, or codes of half a byte, those of
/// the first 16 values in the low halves. The words: columns, bytes per table row, streams, table
/// rows, and for codes the 16 bytes they stand for. Grid: (tiles of columns, tokens, 1).
#[cube(launch_unchecked)]
fn embed_rows(table: &[u16], tokens: &[i32], out: &mut [f32], info: &[u64]) {
    let columns = index_word(info, 0);
    let streams = index_word(info, 2);
    let row = CUBE_POS_Y as usize;
    let column = CUBE_POS_X as usize * NORM_THREADS + UNIT_POS as usize;
    if column < columns {
        let asked = u32::cast_from(tokens[row]);
        let token = select(asked < u32::cast_from(info[3]), asked, 0u32) as usize;
        let row_words = index_word(info, 1) / 2;
        let block_words = row_words / (columns / BLOCK);
        let block = token * row_words + column / BLOCK * block_words;
        let place = column % BLOCK;
        let level = if block_words == BYTE_BLOCK_WORDS {
            signed_byte(table, (block + 1) * 2 + place)
        } else {
            let at = place % (BLOCK / 2);
            let pair = u32::cast_from(table[block + 1 + at / 2]) >> (8 * (at as u32 % 2));
            let code = (pair >> (4 * (place / (BLOCK / 2)) as u32)) & 0xf;
            code_value(info, 4, code)
        };
        let value = level * half_word(table, block);
        for stream in 0..streams {
            out[(row * streams + stream) * columns + column] = value;
        }
    }
}

/// The first three words of a launch (width, streams, epsilon), and the stream and row of this cube.
#[cube]
fn stream_place(info: &[u64]) -> (usize, usize, f32, usize, usize) {
    let width = index_word(info, 0);
    let count = index_word(info, 1);
    let eps = float_word(info, 2);
    (width, count, eps, CUBE_POS_X as usize, CUBE_POS_Y as usize)
}

/// `q_ple_gate`: per stream and row `score = normed key * normed stream / sqrt(width)`, `gate =
/// sigmoid(sign(score) sqrt(max(|score|, 1e-6)))`, the gated value and its norm. The words: width,
/// streams, epsilon. Grid: (streams, rows, 1).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gate_rows(
    key: &[f32],
    value: &[f32],
    streams: &[f32],
    key_norm: &[f32],
    stream_norm: &[f32],
    value_norm: &[f32],
    gated: &mut [f32],
    normed: &mut [f32],
    gates: &mut [f32],
    info: &[u64],
) {
    let mut parts = Shared::<[f32]>::new_slice(PLANES);
    let (width, count, eps, stream, row) = stream_place(info);
    let first = (row * count + stream) * width;
    let own = stream * width;
    let values = row * width;
    let unit = UNIT_POS as usize;
    let mut key_squares = 0.0f32;
    let mut stream_squares = 0.0f32;
    let mut at = unit;
    while at < width {
        key_squares += key[first + at] * key[first + at];
        stream_squares += streams[first + at] * streams[first + at];
        at += NORM_THREADS;
    }
    let key_scale = norm_scale(cube_total(key_squares, &mut parts), width, eps);
    let stream_scale = norm_scale(cube_total(stream_squares, &mut parts), width, eps);
    let mut product = 0.0f32;
    let mut at = unit;
    while at < width {
        let part = ((key[first + at] * key_scale) * key_norm[own + at])
            * (streams[first + at] * stream_scale);
        product = fma(part, stream_norm[own + at], product);
        at += NORM_THREADS;
    }
    let score = cube_total(product, &mut parts) * (1.0f32 / f32::cast_from(width as i32).sqrt());
    let sign = select(
        score > 0.0f32,
        1.0f32,
        select(score < 0.0f32, -1.0f32, 0.0f32),
    );
    let gate = sigmoid(sign * max(score.abs(), 1e-6f32).sqrt());
    let mut squares = 0.0f32;
    let mut at = unit;
    while at < width {
        let part = value[values + at] * gate;
        squares += part * part;
        at += NORM_THREADS;
    }
    let scale = norm_scale(cube_total(squares, &mut parts), width, eps);
    let mut at = unit;
    while at < width {
        let part = value[values + at] * gate;
        gated[first + at] = part;
        normed[first + at] = (part * scale) * value_norm[own + at];
        at += NORM_THREADS;
    }
    if unit == 0 {
        gates[row * count + stream] = gate;
    }
}

/// `q_mtp_stage`: per stream and row the normed token row, then the normed stream. The words: width,
/// streams, epsilon. Grid: (streams, rows, 1).
#[cube(launch_unchecked)]
fn draft_rows(
    tokens: &[f32],
    streams: &[f32],
    token_norm: &[f32],
    stream_norm: &[f32],
    out: &mut [f32],
    info: &[u64],
) {
    let mut parts = Shared::<[f32]>::new_slice(PLANES);
    let (width, count, eps, stream, row) = stream_place(info);
    let token_first = row * width;
    let first = (row * count + stream) * width;
    let unit = UNIT_POS as usize;
    let mut token_squares = 0.0f32;
    let mut stream_squares = 0.0f32;
    let mut at = unit;
    while at < width {
        token_squares += tokens[token_first + at] * tokens[token_first + at];
        stream_squares += streams[first + at] * streams[first + at];
        at += NORM_THREADS;
    }
    let token_scale = norm_scale(cube_total(token_squares, &mut parts), width, eps);
    let stream_scale = norm_scale(cube_total(stream_squares, &mut parts), width, eps);
    let mut at = unit;
    while at < width {
        out[2 * first + at] = (tokens[token_first + at] * token_scale) * token_norm[at];
        out[2 * first + width + at] =
            (streams[first + at] * stream_scale) * stream_norm[stream * width + at];
        at += NORM_THREADS;
    }
}

entries! {
    NORM_THREADS as u32;
    EmbedRows = "q_embed", embed_rows::EmbedRows, [buffer, buffer, buffer, buffer];
    GateRows = "q_ple_gate", gate_rows::GateRows,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer];
    DraftRows = "q_mtp_stage", draft_rows::DraftRows,
        [buffer, buffer, buffer, buffer, buffer, buffer];
}
