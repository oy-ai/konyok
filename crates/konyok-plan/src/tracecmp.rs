// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O): planned launches against a recorded `KONYOK_DISPATCH_TRACE`, alias-insensitive.
//! `parse.rs` (W2-05), `same.rs` (W2-06), `within.rs` (W2-07) are H files.

mod parse;
mod same;
mod within;

pub use parse::parse;
pub use same::same;
pub use within::within;

/// One recorded dispatch; `bufs` are the recorded ids (`b<n>`, by first use).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rec {
    pub name: String,
    pub grid: [u32; 3],
    pub threads: u32,
    pub params: Vec<u64>,
    pub bufs: Vec<u32>,
}
