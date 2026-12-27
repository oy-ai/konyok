// SPDX-License-Identifier: Apache-2.0

//! Patches (2.1 `Patch`, 2.3 layers 3–6). Module root (contract: declarations only).

mod apply;
mod set;

pub use apply::apply;
pub use set::parse_set;
