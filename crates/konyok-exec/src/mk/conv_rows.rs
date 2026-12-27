// SPDX-License-Identifier: Apache-2.0

//! The causal dilated depthwise convolution of the n-gram layer over the rows of several sequences in
//! one launch, as a `#[cube]` kernel: a table names each sequence's rows and where its slot's history
//! starts. A sequence has the bits of its own launch (`q_ple_conv`).

use super::attn_rows::entries;
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// The pipeline's name.
pub(crate) const ENTRY: &str = "conv_rows";
/// Threads of a cube, one channel each.
pub(crate) const THREADS: usize = 256;
/// The longest history (rows) a launch moves.
pub(crate) const MAX_HISTORY: usize = 16;
/// The launch's words before the table, and the words of one sequence in it: its first row, its rows,
/// the first value of its history, and of the histories after each of its rows, plus one (0: it keeps
/// none).
pub(crate) const HEAD_WORDS: usize = 4;
pub(crate) const SEQUENCE_WORDS: usize = 4;

/// The normalised row `reach` rows after the start of `[history | rows]`.
#[cube]
fn past_row(
    normed: &[f32],
    history: &mut [f32],
    normed_first: usize,
    history_first: usize,
    reach: usize,
    kept: usize,
    channels: usize,
) -> f32 {
    if reach >= kept {
        normed[normed_first + (reach - kept) * channels]
    } else {
        history[history_first + reach * channels]
    }
}

/// One channel of one sequence: `x[row] += gated[row] + silu(sum of taps over the row and the ones
/// before it)`, then the last history rows. `first` and `history_first`: the channel's first values.
#[cube]
#[allow(clippy::too_many_arguments)]
fn convolve(
    normed: &[f32],
    gated: &[f32],
    history: &mut [f32],
    weight: &[f32],
    streams: &mut [f32],
    first: usize,
    history_first: usize,
    rows: usize,
    channel: usize,
    channels: usize,
    taps: usize,
    dilation: usize,
) {
    let kept = (taps - 1) * dilation;
    for row in 0..rows {
        let mut total = 0.0f32;
        for tap in 0..taps {
            let value = past_row(
                normed,
                history,
                first,
                history_first,
                row + tap * dilation,
                kept,
                channels,
            );
            total += value * weight[channel * taps + tap];
        }
        let place = first + row * channels;
        streams[place] += gated[place] + total / (1.0f32 + (-total).exp());
    }
    let mut next = Array::<f32>::new(MAX_HISTORY);
    for row in 0..kept {
        next[row] = past_row(
            normed,
            history,
            first,
            history_first,
            rows + row,
            kept,
            channels,
        );
    }
    for row in 0..kept {
        history[history_first + row * channels] = next[row];
    }
}

/// The history of `channel` after each of a sequence's rows, from `kept_first` on in `snapshots`.
/// `first` and `history_first`: the channel's first values.
#[cube]
#[allow(clippy::too_many_arguments)]
fn keep_rows(
    normed: &[f32],
    history: &mut [f32],
    snapshots: &mut [f32],
    first: usize,
    history_first: usize,
    kept_first: usize,
    rows: usize,
    channel: usize,
    channels: usize,
    kept: usize,
) {
    for row in 0..rows {
        for place in 0..kept {
            let reach = row + 1 + place;
            snapshots[kept_first + (row * kept + place) * channels + channel] =
                past_row(normed, history, first, history_first, reach, kept, channels);
        }
    }
}

/// [`convolve`] for every sequence of the call. Grid: (tiles of channels, sequences, 1). `info`:
/// channels, taps, dilation, 0, the sequence table.
#[cube(launch_unchecked)]
fn conv_rows(
    normed: &[f32],
    gated: &[f32],
    history: &mut [f32],
    weight: &[f32],
    streams: &mut [f32],
    snapshots: &mut [f32],
    info: &[u64],
) {
    let channels = usize::cast_from(info[0]);
    let channel = CUBE_POS_X as usize * THREADS + UNIT_POS as usize;
    if channel < channels {
        let entry = HEAD_WORDS + CUBE_POS_Y as usize * SEQUENCE_WORDS;
        if info[entry + 3] != 0 {
            keep_rows(
                normed,
                history,
                snapshots,
                usize::cast_from(info[entry]) * channels + channel,
                usize::cast_from(info[entry + 2]) + channel,
                usize::cast_from(info[entry + 3]) - 1,
                usize::cast_from(info[entry + 1]),
                channel,
                channels,
                (usize::cast_from(info[1]) - 1) * usize::cast_from(info[2]),
            );
        }
        convolve(
            normed,
            gated,
            history,
            weight,
            streams,
            usize::cast_from(info[entry]) * channels + channel,
            usize::cast_from(info[entry + 2]) + channel,
            usize::cast_from(info[entry + 1]),
            channel,
            channels,
            usize::cast_from(info[1]),
            usize::cast_from(info[2]),
        );
    }
}

/// [`convolve`] for one sequence, keeping the history after each row if asked. Grid: (tiles of
/// channels, 1, 1). `info`: channels, rows, taps, dilation, whether to keep.
#[cube(launch_unchecked)]
fn conv_one(
    normed: &[f32],
    gated: &[f32],
    history: &mut [f32],
    weight: &[f32],
    streams: &mut [f32],
    snapshots: &mut [f32],
    info: &[u64],
) {
    let channels = usize::cast_from(info[0]);
    let channel = CUBE_POS_X as usize * THREADS + UNIT_POS as usize;
    if channel < channels {
        let rows = usize::cast_from(info[1]);
        let taps = usize::cast_from(info[2]);
        let dilation = usize::cast_from(info[3]);
        let kept = (taps - 1) * dilation;
        if info[4] != 0 {
            keep_rows(
                normed, history, snapshots, channel, channel, 0usize, rows, channel, channels, kept,
            );
        }
        convolve(
            normed, gated, history, weight, streams, channel, channel, rows, channel, channels,
            taps, dilation,
        );
    }
}

entries! {
    THREADS as u32;
    ConvRows = ENTRY, conv_rows::ConvRows,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer];
    ConvOne = "q_ple_conv", conv_one::ConvOne,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer];
}
