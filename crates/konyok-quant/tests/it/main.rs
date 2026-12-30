// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-quant: the former tests/<name>.rs files, one module each.

mod gemv_rounds;
mod input_grad;
mod ir_pins;
mod knobs;
mod mmq_metal_i8;
mod plain_priority;
mod product_table;

konyok_backend::with_cube! {
    /// The shared helpers of the skeleton tests, loaded once for the merged program (the
    /// modules name it as `crate::sk_common`); empty without a CubeCL runtime.
    #[path = "sk_common/mod.rs"]
    mod sk_common;
}
