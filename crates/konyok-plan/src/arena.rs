// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O): buffer slots of the plan's values. `live.rs` (W2-01) and `colour.rs` (W2-02)
//! are H files.

mod colour;
mod live;

pub use colour::{colour, colour_tied};
pub use live::live;

/// Slots of the hinted values.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Arena {
    /// Per value, per part: its slot; `u32::MAX` = none.
    pub slot: Vec<[u32; 2]>,
    /// Per slot: bytes at `max_t`.
    pub bytes: Vec<u64>,
}
