// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O, konyok M4-C1): device launchers. A launcher is one device wrapper of a kernel crate
//! (`src/dev/<stem>.rs`, template T-L) seen through a fixed argument list `a`: [`Launcher::describe`]
//! says what it would dispatch on a device, without the device (checked against the launch
//! fixtures of M4-J0); [`Launcher::launch`] issues exactly that. Outputs are the trailing `bufs`,
//! written in place; a launch allocates nothing. Ids are `<tag>.<stem>` (`ops.rms_norm`).

use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::devcaps::DevCaps;
use konyok_backend::ltrace::Disp;
use konyok_core::{Plugin, Result, declare_registry};

/// What a launch reads besides its args and buffers.
#[derive(Clone, Copy)]
pub struct LaunchCx<'a> {
    pub client: &'a konyok_backend::cubecl::client::Client,
    pub device: &'a konyok_backend::Device,
    pub caps: &'a DevCaps,
}

impl std::fmt::Debug for LaunchCx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LaunchCx")
            .field("device", self.device)
            .field("caps", self.caps)
            .finish()
    }
}

/// Picks a tuned knob configuration: the cold tuner ([`crate::tune::ColdTuner`]) on a device, or
/// the recorded winners of `fixtures/tune/<device>.json` in a dry run.
pub trait Tuner {
    /// The index of the winner among `candidates` for `kernel` at `shape_key`.
    fn pick(&mut self, kernel: &str, shape_key: &str, candidates: &[String]) -> Result<usize>;
}

/// One device wrapper behind a fixed argument list (the order of `a` and `bufs` is fixed by the
/// header comment of its `dev/<stem>.rs`).
pub trait Launcher: Plugin {
    /// The dispatches of a launch with args `a` on `caps`, in order; `None`: this kernel does not
    /// run such a launch there.
    fn describe(&self, a: &[u32], caps: &DevCaps) -> Option<Vec<Disp>>;
    /// Knobs for `a` on this device (appended to `a` by the rule at load). Default: none.
    fn tune(&self, _a: &[u32], _t: &mut dyn Tuner) -> Result<Vec<u32>> {
        Ok(Vec::new())
    }
    /// Issue exactly `describe(a, cx.caps)`. Outputs are the trailing `bufs`, written in place;
    /// nothing is allocated.
    fn launch(&self, cx: &LaunchCx<'_>, a: &[u32], bufs: &[CubeTensor]) -> Result<()>;
}

declare_registry!(
    /// Every device launcher (`src/dev/*.rs` of konyok-ops, konyok-attn, konyok-gdn, konyok-quant; M4 T-L).
    pub LaunchRegistry => dyn Launcher
);

/// What every device launcher (`src/dev/<stem>.rs`, template T-L) imports: `use konyok_kernel::launch::prelude::*;`.
pub mod prelude {
    pub use super::{LaunchCx, LaunchRegistry, Launcher, Tuner};
    pub use konyok_backend::burn_cubecl::tensor::CubeTensor;
    pub use konyok_backend::cubecl::prelude::{CubeCount, CubeDim};
    pub use konyok_backend::cubecl::server::{KernelArguments, MetadataBindingInfo};
    pub use konyok_backend::devcaps::DevCaps;
    pub use konyok_backend::ltrace::Disp;
    pub use konyok_core::{Error, Plugin, Result};
}
