// SPDX-License-Identifier: Apache-2.0

//! Prism ML checkpoint plugin (bonsai-2-27b is a Prism checkpoint).
//!
//! * [`pq2_0`]: the PQ2_0 block format (ggml type 142): the Q2_0 2-bit affine codec with one f16
//!   scale per 128 values. Declares `codec() = Affine2Bit { group: 128 }`, so every quantised-matmul
//!   kernel that handles Q2_0 handles it too, with no kernel edit.
//! * [`hadamard`]: the `prism_hadamard` weight transform (folded Walsh-Hadamard weights).
//!
//! Both used to live in core crates (konyok-quant, konyok-loader); review 11-04 (P1-10) moved them here so
//! that "a new checkpoint vendor = one plugin crate" holds for formats and transforms as it does for
//! architectures.

konyok_core::plugin_anchor!();

pub mod hadamard;
pub mod pq2_0;

pub use hadamard::PrismHadamard;
pub use pq2_0::{PQ2_0, PQ2_0_GGML_TYPE};
