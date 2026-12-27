// SPDX-License-Identifier: Apache-2.0

//! The Metal source of a `#[cube]` kernel, for a host that encodes its own command buffers (the
//! Metal plan executor of `konyok-exec`): expanded and compiled as the wgpu runtime does it, but
//! handed back as text instead of launched.
//!
//! The binding layout is the hand-written plan kernels' one, so both kinds go through the same
//! dispatch: the buffers at `[[buffer(0)]]..` in argument order, then the scalars as `u64` words in
//! argument order at the next index. That is why such a kernel takes `u64` scalars only, takes
//! slices (a tensor brings shapes and strides) and never reads `.len()` of a buffer: the host binds
//! no lengths. [`compile`] refuses a kernel that breaks one of these rules.

use crate::cubecl::ir::{ElemType, UIntKind};
use crate::cubecl::prelude::{
    AddressType, CubeDim, CubeKernel, DeviceProperties, ExecutionMode, KernelSettings,
    TargetProperties,
};
use crate::cubecl::{Compiler, define_kernel};
use konyok_core::{Error, Result};
use std::sync::{Arc, OnceLock};

/// What a generated kernel struct (`<Kernel>::new`) takes before its arguments.
#[derive(Clone)]
pub struct Target {
    /// The Metal device's properties.
    pub device: Arc<DeviceProperties>,
    /// The Metal runtime's properties.
    pub runtime: Arc<TargetProperties>,
}

impl std::fmt::Debug for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Target(metal:0)")
    }
}

impl Target {
    /// The properties of `metal:0` (opened on the first call of the process, then kept).
    pub fn metal() -> Result<Target> {
        static METAL: OnceLock<Target> = OnceLock::new();
        if let Some(target) = METAL.get() {
            return Ok(target.clone());
        }
        let device = crate::open(&"metal:0".parse()?)?;
        let burn::backend::DispatchDevice::Cube(cube) = device.as_dispatch() else {
            return Err(Error::Unsupported("metal:0 is not a CubeCL device".into()));
        };
        let client = cube.client();
        let target = Target {
            device: client.properties_shared(),
            runtime: client.target_properties_shared(),
        };
        Ok(METAL.get_or_init(|| target).clone())
    }

    /// The settings of a kernel of `threads` units per cube, without bounds checks (as
    /// `launch_unchecked`) and with 32-bit element indices.
    pub fn settings(threads: u32) -> KernelSettings {
        KernelSettings::new(
            CubeDim::new_1d(threads).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        )
    }
}

/// A `#[cube]` kernel as Metal source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    /// The kernel function's name in `text`.
    pub function: String,
    pub text: String,
}

/// The Metal source of `kernel` ([`Error::Unsupported`]: it needs more than buffers and `u64`
/// scalars).
pub fn compile(kernel: &dyn CubeKernel) -> Result<Source> {
    let name = kernel.name();
    let refuse = |what: &str| Err(Error::Unsupported(format!("{name}: {what}")));
    let mut definition =
        define_kernel(kernel).map_err(|e| Error::Internal(format!("{name}: {e}")))?;
    let info = &mut definition.info;
    if info
        .scalars
        .iter()
        .any(|field| field.ty != ElemType::UInt(UIntKind::U64))
    {
        return refuse("a scalar that is not u64");
    }
    if info.has_dynamic_meta {
        return refuse("a tensor argument (its shape is not bound); take a slice");
    }
    info.sized_meta = None;
    let function = definition.settings.kernel_name.clone();
    let text = cubecl_cpp::MslCompiler::default()
        .compile(definition, &Default::default())
        .map_err(|e| Error::Internal(format!("{name}: {e}")))?
        .source;
    if text.contains(".static_meta[") {
        return refuse("reads the length of a buffer (it is not bound); pass it as a scalar");
    }
    Ok(Source { function, text })
}
