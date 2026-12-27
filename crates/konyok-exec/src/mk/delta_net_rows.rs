// SPDX-License-Identifier: Apache-2.0

//! The gated delta net's decode over several sequences in one launch, as a `#[cube]` kernel:
//! short convolution, recurrence and gated norm of every row, a cube per (value head, sequence).
//! A sequence's arithmetic is that of the single-sequence kernel (`q_gdn_fused` with its own beta
//! and alpha products), operation for operation; only where it finds its rows, its convolution
//! history, its state and its rollback snapshots differs.
//!
//! The launch's words: constants in `0..TABLE`, then [`SEQUENCE_WORDS`] words per sequence
//! ([`Sequence`]).

use super::attn_rows::{Quad, TABLE, entries, float_word, index_word, sigmoid};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// Words per sequence of the table.
pub(crate) const SEQUENCE_WORDS: usize = 7;
/// Flags beside a sequence's rows in the table: its second history part is the current one, and it
/// keeps rollback snapshots. Above them the snapshot it starts from ([`Sequence::kept`]).
const FLIPPED: u64 = 1 << 8;
const KEEPS_ROWS: u64 = 1 << 9;
const KEPT: u64 = 1 << 10;
/// The state size the kernel is written for.
pub(crate) const STATE: usize = 128;
/// Units of a cube: a plane per four rows of a head's state.
pub(crate) const THREADS: u32 = 1024;
/// Sequences whose words fit into the 512 a launch carries.
pub(crate) const MAX_SEQUENCES: usize = (512 - TABLE) / SEQUENCE_WORDS;
/// Rows of one sequence a launch takes.
pub(crate) const MAX_ROWS: usize = 8;

/// A sequence of a launch: its first row, its rows, and where its parts start (in values): the two
/// history parts, the state, and for one that `keeps_rows` the channels of each row and the state
/// after each row but the last. After a rollback to the first `kept` rows of its last call (0: none)
/// the sequence starts from the state after them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Sequence {
    pub first_row: usize,
    pub rows: usize,
    /// The second history part is the current one.
    pub flipped: bool,
    pub keeps_rows: bool,
    pub kept: usize,
    pub first_history: u64,
    pub second_history: u64,
    pub state: u64,
    pub channel_rows: u64,
    pub state_rows: u64,
}

impl Sequence {
    /// Its words in the launch's table.
    pub(crate) fn words(&self) -> [u64; SEQUENCE_WORDS] {
        let flipped = if self.flipped { FLIPPED } else { 0 };
        let keeps_rows = if self.keeps_rows { KEEPS_ROWS } else { 0 };
        [
            self.first_row as u64,
            self.rows as u64 | flipped | keeps_rows | (self.kept as u64 * KEPT),
            self.first_history,
            self.state,
            self.second_history,
            self.channel_rows,
            self.state_rows,
        ]
    }
}

const UNITS: usize = THREADS as usize;
const PLANES: usize = 32;
const STATE_QUADS: usize = STATE / 4;
const KERNEL: usize = 4;

/// Convolution input `channel` of the sequence's row `row + 3 - HISTORY`: a row of the call, or of
/// the sequence's history before it.
#[cube]
#[allow(clippy::too_many_arguments)]
fn past_channel(
    channels: &[f32],
    history_first: &[f32],
    history_second: &[f32],
    row: usize,
    channel: usize,
    width: usize,
    stride: usize,
    first_channel: usize,
    first_base: usize,
    second_base: usize,
    flipped: bool,
) -> f32 {
    if row >= 3 {
        channels[first_channel + (row - 3) * stride + channel]
    } else if flipped {
        history_second[second_base + row * width + channel]
    } else {
        history_first[first_base + row * width + channel]
    }
}

/// The last three convolution inputs of `channel` become the sequence's other history part.
#[cube]
#[allow(clippy::too_many_arguments)]
fn keep_history(
    channels: &[f32],
    history_first: &mut [f32],
    history_second: &mut [f32],
    rows: usize,
    channel: usize,
    width: usize,
    stride: usize,
    first_channel: usize,
    first_base: usize,
    second_base: usize,
    flipped: bool,
) {
    let mut last = Array::<f32>::new(3usize);
    #[unroll]
    for past in 0..3usize {
        last[past] = past_channel(
            channels,
            &*history_first,
            &*history_second,
            rows + past,
            channel,
            width,
            stride,
            first_channel,
            first_base,
            second_base,
            flipped,
        );
    }
    #[unroll]
    for past in 0..3usize {
        let target = past * width + channel;
        if flipped {
            history_first[first_base + target] = last[past];
        } else {
            history_second[second_base + target] = last[past];
        }
    }
}

/// The beta and alpha of `head` for every row of the sequence: its weight row times the hidden row.
#[cube]
#[allow(clippy::too_many_arguments)]
fn products(
    hidden: &[Quad],
    beta_weight: &[Quad],
    alpha_weight: &[Quad],
    betas: &mut Shared<[f32]>,
    alphas: &mut Shared<[f32]>,
    first_row: usize,
    rows: usize,
    head: usize,
    hidden_quads: usize,
) {
    let mut beta_parts = Shared::<[f32]>::new_slice(PLANES);
    let mut alpha_parts = Shared::<[f32]>::new_slice(PLANES);
    let unit = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane = PLANE_POS as usize;
    for row in 0..rows {
        let source = (first_row + row) * hidden_quads;
        let mut beta_sum = 0.0f32;
        let mut alpha_sum = 0.0f32;
        let mut at = unit;
        while at < hidden_quads {
            let input = hidden[source + at];
            beta_sum += beta_weight[head * hidden_quads + at].dot(input);
            alpha_sum += alpha_weight[head * hidden_quads + at].dot(input);
            at += UNITS;
        }
        beta_sum = plane_sum(beta_sum);
        alpha_sum = plane_sum(alpha_sum);
        if lane == 0 {
            beta_parts[plane] = beta_sum;
            alpha_parts[plane] = alpha_sum;
        }
        sync_cube();
        if unit == 0 {
            let mut beta_total = 0.0f32;
            let mut alpha_total = 0.0f32;
            for part in 0..PLANES {
                beta_total += beta_parts[part];
                alpha_total += alpha_parts[part];
            }
            betas[row] = beta_total;
            alphas[row] = alpha_total;
        }
        sync_cube();
    }
}

/// Four values of shared memory from `first`.
#[cube]
fn shared_quad(values: &Shared<[f32]>, first: usize) -> Quad {
    let mut quad = Quad::new(0.0f32);
    #[unroll]
    for lane in 0..4usize {
        quad.insert(lane, values[first + lane]);
    }
    quad
}

/// The four lines of a unit's part of the state from `first` on.
#[cube]
fn load_state(source: &[Quad], first: usize, state: &mut Array<Quad>) {
    #[unroll]
    for line in 0..4usize {
        state[line] = source[first + line * STATE_QUADS];
    }
}

/// The four lines of a unit's part of the state to `target` from `first` on.
#[cube]
fn store_state(target: &mut [Quad], first: usize, state: &Array<Quad>) {
    #[unroll]
    for line in 0..4usize {
        target[first + line * STATE_QUADS] = state[line];
    }
}

/// One convolution input of every row, `stride` apart from `first`, to the sequence's snapshots,
/// `width` apart from `kept`.
#[cube]
fn keep_channel(
    channels: &[f32],
    channel_rows: &mut [f32],
    rows: usize,
    first: usize,
    stride: usize,
    kept: usize,
    width: usize,
) {
    for row in 0..rows {
        channel_rows[kept + row * width] = channels[first + row * stride];
    }
}

/// Words: -, key heads, value heads, channels, norm epsilon, values per row of `channels`, values
/// per row of `gates`, 1 (beta and alpha are computed here), values per row of `hidden`, -, values per
/// row of `state_rows`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn delta_net(
    channels: &[f32],
    gates: &[f32],
    channel_rows: &mut [f32],
    state_rows: &mut [Quad],
    convolution: &[f32],
    history_first: &mut [f32],
    history_second: &mut [f32],
    bias: &[f32],
    slope: &[f32],
    states: &mut [Quad],
    norm: &[f32],
    out: &mut [f32],
    beta_weight: &[Quad],
    alpha_weight: &[Quad],
    hidden: &[Quad],
    info: &[u64],
) {
    let mut queries = Shared::<[f32]>::new_slice(STATE);
    let mut keys = Shared::<[f32]>::new_slice(STATE);
    let mut values = Shared::<[f32]>::new_slice(STATE);
    let mut results = Shared::<[f32]>::new_slice(STATE);
    let mut squares = Shared::<[f32]>::new_slice(4usize);
    let mut betas = Shared::<[f32]>::new_slice(MAX_ROWS);
    let mut alphas = Shared::<[f32]>::new_slice(MAX_ROWS);

    let table = TABLE + CUBE_POS_Y as usize * SEQUENCE_WORDS;
    let first_row = index_word(info, table);
    let rows = index_word(info, table + 1) % 256;
    let first_base = index_word(info, table + 2);
    let state_base = index_word(info, table + 3) / 4;
    let flipped = info[table + 1] & FLIPPED != 0;
    let keeps_rows = info[table + 1] & KEEPS_ROWS != 0;
    let second_base = index_word(info, table + 4);

    let key_heads = index_word(info, 1);
    let value_heads = index_word(info, 2);
    let width = index_word(info, 3);
    let eps = float_word(info, 4);
    let stride = index_word(info, 5);
    let gate_stride = index_word(info, 6);
    let hidden_quads = index_word(info, 8) / 4;
    let first_channel = first_row * stride;
    let unit = UNIT_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane = PLANE_POS as usize;
    let head = CUBE_POS_X as usize;
    let key_head = head % key_heads;

    let which = unit / STATE;
    let place = unit % STATE;
    let mut channel = 2 * key_heads * STATE + head * STATE + place;
    if which == 0 {
        channel = key_head * STATE + place;
    } else if which == 1 {
        channel = key_heads * STATE + key_head * STATE + place;
    }
    let mut taps = Array::<f32>::new(KERNEL);
    if unit < 3 * STATE {
        #[unroll]
        for tap in 0..KERNEL {
            taps[tap] = convolution[channel * KERNEL + tap];
        }
    }
    let own_first = (head * STATE + 4 * plane) * STATE_QUADS + lane;
    let state_first = state_base + own_first;
    let kept_base = index_word(info, table + 6) / 4 + own_first;
    let kept_stride = index_word(info, 10) / 4;
    let kept = usize::cast_from(info[table + 1] / KEPT);
    let mut state = Array::<Quad>::new(4usize);
    if kept > 0 {
        load_state(&*state_rows, kept_base + (kept - 1) * kept_stride, &mut state);
    } else {
        load_state(&*states, state_first, &mut state);
    }
    let scale = 1.0f32 / f32::cast_from(STATE as u32).sqrt();
    let head_bias = bias[head];
    let head_slope = slope[head];

    products(
        hidden,
        beta_weight,
        alpha_weight,
        &mut betas,
        &mut alphas,
        first_row,
        rows,
        head,
        hidden_quads,
    );

    for row in 0..rows {
        if unit < 3 * STATE {
            let mut total = 0.0f32;
            #[unroll]
            for tap in 0..KERNEL {
                let past = past_channel(
                    channels,
                    &*history_first,
                    &*history_second,
                    row + tap,
                    channel,
                    width,
                    stride,
                    first_channel,
                    first_base,
                    second_base,
                    flipped,
                );
                total += past * taps[tap];
            }
            let value = total / (1.0f32 + (-total).exp());
            if which == 0 {
                queries[place] = value;
            } else if which == 1 {
                keys[place] = value;
            } else {
                values[place] = value;
            }
        }
        sync_cube();
        if plane < 2 {
            let quad = if plane == 0 {
                shared_quad(&queries, lane * 4)
            } else {
                shared_quad(&keys, lane * 4)
            };
            let square = plane_sum(quad.dot(quad));
            if lane == 0 {
                squares[plane] = square;
            }
        }
        sync_cube();
        let query = shared_quad(&queries, lane * 4) * Quad::new(1.0f32 / (squares[0] + eps).sqrt());
        let key = shared_quad(&keys, lane * 4) * Quad::new(1.0f32 / (squares[1] + eps).sqrt());
        let raw = alphas[row] + head_bias;
        let soft = select(raw > 20.0f32, raw, (1.0f32 + raw.exp()).ln());
        let decay = (soft * head_slope).exp();
        let rate = sigmoid(betas[row]);
        #[unroll]
        for line in 0..4usize {
            let place = 4 * plane + line;
            state[line] *= Quad::new(decay);
            let known = plane_sum(state[line].dot(key));
            let change = (values[place] - known) * rate;
            state[line] += key * Quad::new(change);
            let result = plane_sum(state[line].dot(query));
            if lane == 0 {
                results[place] = result * scale;
            }
        }
        sync_cube();
        if plane == 0 {
            let quad = shared_quad(&results, lane * 4);
            let square = plane_sum(quad.dot(quad));
            if lane == 0 {
                squares[2] = square;
            }
        }
        sync_cube();
        if keeps_rows && row + 1 < rows {
            store_state(state_rows, kept_base + row * kept_stride, &state);
        }
        if unit < STATE {
            let gain = 1.0f32 / (squares[2] / f32::cast_from(STATE as u32) + eps).sqrt();
            let target = ((first_row + row) * value_heads + head) * STATE + unit;
            let gate = gates[(first_row + row) * gate_stride + head * STATE + unit];
            out[target] = ((results[unit] * gain) * norm[unit]) * sigmoid(gate);
        }
    }

    store_state(states, state_first, &state);
    if unit < 3 * STATE && (which == 2 || head < key_heads) {
        if keeps_rows {
            let kept = index_word(info, table + 5) + channel;
            keep_channel(channels, channel_rows, rows, first_channel + channel, stride, kept, width);
        }
        keep_history(
            channels,
            history_first,
            history_second,
            rows,
            channel,
            width,
            stride,
            first_channel,
            first_base,
            second_base,
            flipped,
        );
    }
}

entries! {
    THREADS;
    DeltaNet = "delta_net_rows", delta_net::DeltaNet,
        [buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer,
         buffer, buffer, buffer, buffer, buffer];
}

#[cfg(test)]
mod tests {
    use super::{SEQUENCE_WORDS, Sequence, TABLE};
    use crate::mk::{attn_rows, conv_rows, gather_rows, history_rows, index_rows};
    use crate::plan::opts::CALL_ROWS;

    /// The words of the widest call fit into the 512 a launch carries, or into the launches of
    /// [`super::MAX_SEQUENCES`] each.
    #[test]
    fn the_words_of_the_widest_call_fit() {
        const {
            assert!(TABLE + super::MAX_SEQUENCES * SEQUENCE_WORDS <= 512);
            assert!(TABLE + CALL_ROWS * attn_rows::ROW_WORDS <= 512);
            assert!(TABLE + CALL_ROWS * index_rows::STORE_WORDS <= 512);
            assert!(TABLE + CALL_ROWS * index_rows::POOL_WORDS <= 512);
            assert!(conv_rows::HEAD_WORDS + CALL_ROWS * conv_rows::SEQUENCE_WORDS <= 512);
            assert!(history_rows::HEAD_WORDS + CALL_ROWS * history_rows::SEQUENCE_WORDS <= 512);
            assert!(CALL_ROWS <= gather_rows::MAX_ROWS);
        };
    }

    /// The flags do not touch the rows.
    #[test]
    fn a_sequence_keeps_its_rows_beside_its_flags() {
        for (flipped, keeps_rows, kept) in [
            (false, false, 0),
            (false, true, 1),
            (true, false, super::MAX_ROWS),
            (true, true, 7),
        ] {
            let words = Sequence {
                rows: super::MAX_ROWS,
                flipped,
                keeps_rows,
                kept,
                ..Sequence::default()
            }
            .words();
            assert_eq!(words[1] % 256, super::MAX_ROWS as u64);
            assert_eq!(words[1] & super::FLIPPED != 0, flipped);
            assert_eq!(words[1] & super::KEEPS_ROWS != 0, keeps_rows);
            assert_eq!(words[1] / super::KEPT, kept as u64);
        }
    }
}
