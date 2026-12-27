// SPDX-License-Identifier: Apache-2.0

//! Device launcher `ops.kv_compress`: the per-call update of the KV compressor state on the
//! Cube executor. No device dispatch is recorded yet: `describe` answers `None` and `launch`
//! refuses.
//!
//! Args `a` (u32 each; `usize` as u32, `f32` as `f32::to_bits`):
//! `[rows, width, dim, ratio, eps_bits]`. Bufs, inputs first and outputs last, written in
//! place: `[x, w, gate, g, state, version]` — `x` is `[rows, width]`, `w` and `gate` are
//! `[dim, width]`, `g` is `[dim]`, `state` holds the completed rows then the pending
//! positions (`2 * dim` values each, kv then score), `version` is `[1]` with the completed
//! row count.

use konyok_backend::{burn_cubecl::tensor::CubeTensor, devcaps::DevCaps, ltrace::Disp};
use konyok_core::{Error, Plugin, Result};
use konyok_kernel::launch::{LaunchCx, LaunchRegistry, Launcher};

/// The op id this launcher answers to.
const PLUGIN_ID: &str = "ops.kv_compress";

#[derive(Debug)]
pub(crate) struct L;

impl Plugin for L {
    fn id(&self) -> &'static str {
        PLUGIN_ID
    }
}

impl Launcher for L {
    fn launch(&self, context: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()> {
        let _ = (context, a, bufs);
        Err(Error::not_yet("PERF-109b"))
    }

    /// No dispatch shape: the kernel has no device launch to describe.
    fn describe(&self, _a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
        None
    }
}

konyok_core::register!(LaunchRegistry, L);
