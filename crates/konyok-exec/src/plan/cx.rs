// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O): the engines' types by reference, so moved code compiles as it stands:
//! [`B`] for `Buf`, [`Pso`], [`Wt`] (`ds:metal/mod.rs:38–57`); the load context
//! [`PlanLoad`] (methods in `load.rs`, W2-12); the MSL parts' registry.

use crate::metal::fmt::Fmt;
use konyok_core::{Error, Plugin, Result};
use konyok_ir::kernel::{BufRef, PickRun, PsoId};

/// A buffer range of the plan (the engines' `Buf`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct B(pub BufRef);

#[allow(clippy::len_without_is_empty)]
impl B {
    /// The sub-range `[off, off + len)` (`Buf::at`; panics outside it).
    pub fn at(&self, off: usize, len: usize) -> B {
        B(self.0.at(off as u64, len as u64))
    }
    /// The rows of `run` in a buffer with `width` bytes per wanted row.
    pub fn of_run(&self, run: &PickRun, width: usize) -> B {
        self.at(run.first * width, run.count * width)
    }
    pub fn len(&self) -> usize {
        self.0.len as usize
    }
}

/// A pipeline of the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pso(pub PsoId);

/// One weight on the device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wt {
    pub buf: B,
    pub fmt: Option<Fmt>,
    pub ty: u32,
    /// Values per row.
    pub k: usize,
    /// Rows (per expert for a bank).
    pub rows: usize,
    pub n_expert: usize,
    pub rb: usize,
}

impl Wt {
    pub fn fmt(&self) -> Result<Fmt> {
        self.fmt
            .ok_or_else(|| Error::Unsupported(format!("ggml type {} has no Metal GEMV", self.ty)))
    }
    pub fn stride(&self) -> u64 {
        (self.rows * self.rb) as u64
    }
}

/// What `LoadCx.x` downcasts to in the plan executor: weights, values, scratch and state as
/// [`B`]s, the library's format lists. Header-only when no device is open.
pub struct PlanLoad(pub(crate) super::load::Inner);

impl std::fmt::Debug for PlanLoad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PlanLoad")
    }
}

/// The formats a library is generated for (`msl::library`'s lists).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LibFmts {
    pub gemv: Vec<Fmt>,
    /// (gate, up).
    pub glu: Vec<(Fmt, Fmt)>,
    /// (experts, shared).
    pub glu2: Vec<(Fmt, Fmt)>,
    /// (experts, shared).
    pub down: Vec<(Fmt, Fmt)>,
}

/// A contiguous range of an engine's MSL (W3 `L-*`). Id: `<file stem>:<ord>`.
pub trait MslPart: Plugin {
    /// `ds`, `dsp`, `q`, `hy`, `vis`.
    fn flavor(&self) -> &'static str;
    /// The first cited line: the part's place in the library.
    fn ord(&self) -> u32;
    fn src(&self, f: &LibFmts) -> String;
}

konyok_core::declare_registry!(
    /// Every MSL part (`src/msl/*.rs`).
    pub MslRegistry => dyn MslPart
);
