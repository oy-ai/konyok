// SPDX-License-Identifier: Apache-2.0

//! Slots: the concurrent sequences of one loaded model.

use serde::{Deserialize, Serialize};

/// Slot identifier, stable for the life of the loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SlotId(pub u32);

/// Lifecycle of a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotState {
    Idle,
    /// Prompt being processed; `done` of `total` tokens.
    Prefill {
        done: usize,
        total: usize,
    },
    Decode,
    /// Waiting off the device: the slots' pool is full.
    Paused,
    /// Finished, results not yet collected.
    Finished,
}

/// Slot configuration of a model entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotConfig {
    /// Concurrent sequences (llama-server `--parallel`).
    pub n_slots: usize,
    /// Max prompt tokens per step across all slots (llama-server `-ub`/`-b`).
    pub step_tokens: usize,
    /// Max prefill tokens one slot contributes per step (chunked prefill).
    pub prefill_chunk: usize,
}

impl Default for SlotConfig {
    fn default() -> Self {
        SlotConfig {
            n_slots: 2,
            step_tokens: 512,
            prefill_chunk: 512,
        }
    }
}
