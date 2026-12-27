// SPDX-License-Identifier: Apache-2.0

//! The rollback of the convolution histories of several sequences in one launch, as a `#[cube]`
//! kernel. A sequence gets the bits of its own launch (`q_gdn_conv_rb`).

use super::attn_rows::{entries, index_word};
use crate::metal::cube::{CubeEntry, CubeEntryRegistry, Target, buffer};
use konyok_backend::cubecl;
use konyok_backend::cubecl::prelude::*;
use konyok_core::Plugin;

/// The pipeline's name.
pub(crate) const ENTRY: &str = "history_rows";
/// Threads of a cube, one channel each.
pub(crate) const THREADS: usize = 256;
/// The launch's words before the table, and the words of one sequence in it ([`Sequence`]).
pub(crate) const HEAD_WORDS: usize = 4;
pub(crate) const SEQUENCE_WORDS: usize = 4;
/// Rows of a history.
const HISTORY: usize = 3;
/// Beside the rows to keep: the second history part becomes the current one.
const FLIPPED: u64 = 1 << 8;

/// A sequence of a launch: the rows of its last call to keep, and where (in values) its two history
/// parts and that call's rows start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Sequence {
    pub keep: usize,
    /// The second history part becomes the current one, from the first.
    pub flipped: bool,
    pub first_history: u64,
    pub second_history: u64,
    pub channel_rows: u64,
}

impl Sequence {
    /// Its words in the launch's table.
    pub(crate) fn words(&self) -> [u64; SEQUENCE_WORDS] {
        let flipped = if self.flipped { FLIPPED } else { 0 };
        [
            self.keep as u64 | flipped,
            self.first_history,
            self.second_history,
            self.channel_rows,
        ]
    }
}

/// The last rows of `[old history | kept rows]` become the current history. Grid: (tiles of channels,
/// sequences, 1). `info`: channels, 0, 0, 0, the sequence table.
#[cube(launch_unchecked)]
fn history_rows(
    history_first: &mut [f32],
    history_second: &mut [f32],
    channel_rows: &[f32],
    info: &[u64],
) {
    let channels = index_word(info, 0);
    let channel = CUBE_POS_X as usize * THREADS + UNIT_POS as usize;
    if channel < channels {
        let entry = HEAD_WORDS + CUBE_POS_Y as usize * SEQUENCE_WORDS;
        let keep = index_word(info, entry) % 256;
        let flipped = info[entry] & FLIPPED != 0;
        let first = index_word(info, entry + 1) + channel;
        let second = index_word(info, entry + 2) + channel;
        let rows = index_word(info, entry + 3) + channel;
        #[unroll]
        for place in 0..HISTORY {
            let reach = place + keep;
            let value = if reach >= HISTORY {
                channel_rows[rows + (reach - HISTORY) * channels]
            } else if flipped {
                history_first[first + reach * channels]
            } else {
                history_second[second + reach * channels]
            };
            if flipped {
                history_second[second + place * channels] = value;
            } else {
                history_first[first + place * channels] = value;
            }
        }
    }
}

entries! {
    THREADS as u32;
    HistoryRows = ENTRY, history_rows::HistoryRows, [buffer, buffer, buffer, buffer];
}
