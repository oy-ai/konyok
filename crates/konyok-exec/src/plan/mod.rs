// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O): the plan executor ( §3.2). A Metal tiling of an MDF graph is
//! prepared once ([`cx::PlanLoad`]) and emitted per call into an [`konyok_ir::kernel::Encoder`]:
//! [`enc_trace::TraceEnc`] on the CPU, [`crate::metal::enc_dev::DevEnc`] on the device. The
//! kernels (`src/mk`) and MSL parts (`src/msl`) are private modules reached through
//! [`konyok_ir::KernelRegistry`] and [`cx::MslRegistry`]. `cx.rs` and `frag.rs` are contract
//! files; every other file is the `out` file of one task.

pub mod attach;
pub mod cx;
pub mod device;
mod drafts;
pub mod enc_trace;
pub mod frag;
pub mod lib;
pub mod load;
pub mod mem;
pub mod opts;
pub mod pipeline;
pub mod run;
pub mod state;
pub mod vision;

pub use cx::{B, LibFmts, MslPart, MslRegistry, PlanLoad, Pso, Wt};
pub use frag::Frag;
pub use run::{CallKind, PlanLm, PlanModel};
