// SPDX-License-Identifier: Apache-2.0

//! What the keep-or-kill rows of this crate (`src/kk/<pair>.rs`, template T-KK) import:
//! `use crate::sk::kk_prelude::*;` (`konyok_kernel::kk::prelude` plus this crate's imports), and the
//! helpers several rows share.

pub(crate) use crate::sk::gemv::SkArgs;
pub(crate) use crate::sk::{self, bb_of, qk_of, tab_of};
pub(crate) use crate::{QuantFormat, QuantRegistry};
pub(crate) use half::f16;
pub(crate) use konyok_kernel::kk::prelude::SplitMix as Rng;
pub(crate) use konyok_kernel::kk::prelude::*;

/// The bench shapes of the gemm rows: the largest weight of each format in
/// `fixtures/kk/shapes.json` (M4-C7), as (format, rows, cols); ties go to the larger rows. Each
/// runs at T 1, 4 and 512.
pub(crate) const WEIGHTS: [(&str, u32, u32); 4] = [
    ("q8_0", 120832, 6144),
    ("q4_k", 17408, 5120),
    ("q5_k", 17408, 5120),
    ("q6_k", 248320, 5120),
];
