// SPDX-License-Identifier: Apache-2.0

//! `#[cube]` kernels of the Metal plan executor. A [`CubeEntry`] stands where an entry of the
//! load-time MSL library stood: [`Ctx::pso`](super::ctx::Ctx::pso) finds it by the same name and the
//! launch is the same dispatch, into the open command buffer (the binding layout is the MSL
//! kernels' one, see [`konyok_backend::msl`]). So an MSL kernel is ported by deleting its text and
//! registering its entry; the fragments that launch it do not change.

use konyok_backend::cubecl::prelude::{BufferCompilationArg, CubeKernel};
use konyok_backend::msl::{Source, compile};
use konyok_core::{Plugin, Result};

pub use konyok_backend::msl::Target;

/// A plan kernel written as `#[cube]`. Id: the pipeline's entry name (`q_argmax`).
pub trait CubeEntry: Plugin {
    /// The kernel on `target`. Its cube has as many units as the launches have `threads`.
    fn kernel(&self, target: Target) -> Box<dyn CubeKernel>;
}

konyok_core::declare_registry!(
    /// Every `#[cube]` kernel of the Metal plan executor.
    pub CubeEntryRegistry => dyn CubeEntry
);

/// The compilation argument of a buffer bound on its own (every buffer of a plan launch is).
pub fn buffer() -> BufferCompilationArg {
    BufferCompilationArg { inplace: None }
}

/// The Metal source of the `#[cube]` kernel `entry` (`None`: no such kernel).
pub(crate) fn source(entry: &str) -> Result<Option<Source>> {
    let Some(cube) = CubeEntryRegistry::get(entry) else {
        return Ok(None);
    };
    compile(cube.kernel(Target::metal()?).as_ref()).map(Some)
}
