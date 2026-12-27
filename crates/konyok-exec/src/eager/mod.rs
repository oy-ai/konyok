// SPDX-License-Identifier: Apache-2.0

//! The eager executor's parts. Contract (O): `cx.rs`, `vals.rs`. Tasks: `lightops.rs` (E01),
//! `load.rs` (E02), `batch.rs` (E03), `head.rs` (E04), `run.rs` (E05). `launch.rs`: the shared
//! device launchers for `src/k` kernels; `liveness.rs` frees a value after its last reader.

pub mod batch;
pub mod cx;
pub mod head;
pub(crate) mod launch;
pub mod lightops;
pub mod liveness;
pub mod load;
pub mod run;
pub mod vals;

/// What a single-brick kernel (`src/k/<stem>.rs`, tasks K01–K15) imports: `use crate::eager::prelude::*;`.
pub(crate) mod prelude {
    pub(crate) use crate::eager::cx::{float, int, loader, node, parts, single, text, weight};
    pub(crate) use crate::eager::vals::Dyn;
    pub(crate) use burn::tensor::{Tensor, TensorData};
    pub(crate) use konyok_core::{Error, Result};
    pub(crate) use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
    pub(crate) use konyok_ir::ty::Attrs;
    pub(crate) use konyok_ir::{Match, SelectCx};
    pub(crate) use konyok_mdf::resolved::{AttrVal, Val};
}
