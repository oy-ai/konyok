// SPDX-License-Identifier: Apache-2.0

//! konyok's configuration of the wgpu runtime's extensions, which live in the vendored
//! cubecl-wgpu (`vendor/cubecl-wgpu/HH-PATCH.md`):
//!
//! - [`stamps`]: per-dispatch GPU timestamps (`vendor/cubecl-wgpu/STAMPS.md`), Metal and Vulkan;
//! - `native` (feature `native`, macOS): the native Metal encoder (`vendor/cubecl-wgpu/NATIVE.md`);
//! - [`fair`]: the encoder's GPU fairness, from the `gpu` knobs ([`knobs`]).
//!
//! [`install`] once before the first wgpu device is created (konyok-backend does).

pub mod fair;
pub mod knobs;
#[cfg(all(feature = "native", target_os = "macos"))]
pub use cubecl_wgpu::native;
#[cfg(all(test, target_os = "macos"))]
mod residency_check;
pub use cubecl_wgpu::stamps;

/// Install the stamps hooks, the fairness source, and the native encoder when it is built and on
/// (`CUBECL_WGPU_NATIVE` is not `0`). Idempotent.
pub fn install() {
    stamps::install();
    fair::install();
    #[cfg(all(feature = "native", target_os = "macos"))]
    native::install();
}
