// SPDX-License-Identifier: Apache-2.0

//! IR pins: a `#[cube]` kernel instance, keyed by (op, format, knobs) and not by its Rust name,
//! expanded to the CubeCL IR its compilers lower ([`CubeKernel::define`]) on a fixed synthetic
//! device, printed, hashed and compared with a pinned file. A refactor that keeps every pin (a
//! fold of a kernel into a template keeps its key) is behaviour-identical on every backend without
//! a device run.
//!
//! The pin file has one line per instance, `<key> <FNV-1a 64 of the IR, decimal>`, sorted by key.
//! `KONYOK_IR_BLESS=1` rewrites it; `KONYOK_IR_DUMP=<dir>` writes each instance's IR to
//! `<dir>/<key>.ir` (`/` in the key replaced by `_`) to diff a red pin against its base.
//!
//! The printed IR is the kernel module (the display of [`cubecl::ir::Scope`]) and its argument
//! layout, with the entry point's name replaced by `kernel`: no addresses and no hash-map order
//! (values are numbered in expansion order).

use cubecl::ir::interfaces::TypedExt;
use cubecl::ir::pliron::{context::Context, r#type::TypedHandle};
use cubecl::ir::settings::KernelSettings;
use cubecl::ir::types::matrix::{MatrixIdent, MatrixType};
use cubecl::ir::{AddressType, ContiguousElements, DeviceIdentity, DeviceProperties};
use cubecl::ir::{HardwareProperties, MemoryDeviceProperties, MmaProperties, TargetProperties};
use cubecl::prelude::{BufferCompilationArg, TensorCompilationArg, TensorMetaCompilationArg};
use cubecl::{CubeDim, CubeKernel, ExecutionMode};
use konyok_backend::cubecl;
use konyok_core::{Error, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A compilation argument as a plain launch registers it: its own buffer, no aliasing.
pub trait Arg {
    /// The argument.
    fn arg() -> Self;
}

impl Arg for () {
    fn arg() {}
}

impl Arg for BufferCompilationArg {
    fn arg() -> Self {
        BufferCompilationArg { inplace: None }
    }
}

impl Arg for TensorCompilationArg {
    fn arg() -> Self {
        TensorCompilationArg {
            meta: TensorMetaCompilationArg { len: (), rank: () },
            buffer: Arg::arg(),
        }
    }
}

/// Elements per lane register of an MMA fragment: 32-bit registers for A and B, pairs for the
/// accumulator (the register layout of the CUDA lowering).
fn contiguous(ctx: &Context, role: MatrixIdent, matrix: TypedHandle<MatrixType>) -> usize {
    match role {
        MatrixIdent::A | MatrixIdent::B => 32 / matrix.deref(ctx).elem_ty.size_bits(ctx).max(1),
        MatrixIdent::Accumulator => 2,
    }
}

/// The settings (`checked`: a `launch`, else a `launch_unchecked`) and the synthetic device an
/// instance expands on: 32-wide planes, 128-bit loads, 32 KiB shared memory, no optional
/// features, 32-bit MMA registers.
pub fn cx(checked: bool) -> (KernelSettings, Arc<DeviceProperties>, Arc<TargetProperties>) {
    let unknown = None;
    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 32,
        max_shared_memory_size: 32 << 10,
        max_cube_count: (65_535, 65_535, 65_535),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 64),
        num_streaming_multiprocessors: unknown,
        num_cpu_cores: unknown,
        last_level_cache_size: None,
        num_tensor_cores: unknown,
        min_tensor_cores_dim: unknown,
        max_vector_size: 4,
        cube_mma_reserved_shared_memory: 0,
    };
    let device = DeviceProperties::new(
        Default::default(),
        MemoryDeviceProperties::new(1 << 30, 64),
        hardware,
        cubecl::benchmark::TimingMethod::System,
        DeviceIdentity::default(),
    );
    let mma = MmaProperties {
        contiguous_elements: ContiguousElements::new(contiguous),
        ..Default::default()
    };
    let mode = if checked {
        ExecutionMode::Checked
    } else {
        ExecutionMode::Unchecked
    };
    let settings = KernelSettings::new(CubeDim::new_1d(128).into(), mode, AddressType::U32);
    (
        settings,
        Arc::new(device),
        Arc::new(TargetProperties { mma }),
    )
}

/// The printed IR of `kernel` (see the module docs).
pub fn ir<Kernel: CubeKernel>(kernel: &Kernel) -> Result<String> {
    let def = kernel.define();
    if def.settings.debug_symbols {
        return Err(Error::InvalidInput(
            "IR pin: debug symbols are on (CubeCL compilation log level full)".into(),
        ));
    }
    let name = def.settings.kernel_name.clone();
    Ok(format!("{}\n{:?}\n", def.body, def.info).replace(&name, "kernel"))
}

/// FNV-1a 64 of `text`, 20 decimal digits.
pub fn hash(text: &str) -> String {
    let sum = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |sum, byte| {
        (sum ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{sum:020}")
}

/// The instances of one pin file: key → printed IR, and the instances that failed to expand.
#[derive(Debug, Default)]
pub struct Pins {
    expanded: BTreeMap<String, String>,
    failed: Vec<String>,
}

impl Pins {
    /// Adds instance `op/fmt/knobs` (`knobs`: `name=value` joined by `,`), the IR from `expand`; a
    /// panic or error of the expansion is recorded and reported by [`Pins::check`].
    pub fn add(
        &mut self,
        op: &str,
        fmt: &str,
        knobs: &str,
        expand: impl FnOnce() -> Result<String>,
    ) {
        let key = format!("{op}/{fmt}/{knobs}");
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(expand)) {
            Ok(Ok(ir)) => {
                if self.expanded.insert(key.clone(), ir).is_some() {
                    self.failed.push(format!("{key}: added twice"));
                }
            }
            Ok(Err(err)) => self.failed.push(format!("{key}: {err}")),
            Err(_) => self.failed.push(format!("{key}: expansion panicked")),
        }
    }

    /// Compares with the pin file at `path` (or rewrites it with `KONYOK_IR_BLESS=1`): the number
    /// of instances, or every failed, changed, new and dropped key.
    pub fn check(&self, path: &std::path::Path) -> Result<usize> {
        if let Some(dir) = std::env::var_os("KONYOK_IR_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).map_err(|err| Error::io("IR dump dir", err))?;
            for (key, ir) in &self.expanded {
                let file = dir.join(format!("{}.ir", key.replace('/', "_")));
                std::fs::write(file, ir).map_err(|err| Error::io("IR dump", err))?;
            }
        }
        let now: BTreeMap<String, String> = self
            .expanded
            .iter()
            .map(|(key, ir)| (key.clone(), hash(ir)))
            .collect();
        let mut bad = self.failed.clone();
        if bad.is_empty() && std::env::var("KONYOK_IR_BLESS").is_ok_and(|value| value == "1") {
            let text: String = now
                .iter()
                .map(|(key, sum)| format!("{key} {sum}\n"))
                .collect();
            std::fs::write(path, text).map_err(|err| Error::io("IR pin file", err))?;
            return Ok(now.len());
        }
        let text = std::fs::read_to_string(path).map_err(|err| Error::io("IR pin file", err))?;
        let was: BTreeMap<&str, &str> = text
            .lines()
            .filter_map(|line| line.split_once(' '))
            .collect();
        for (key, sum) in &now {
            match was.get(key.as_str()) {
                Some(pinned) if pinned == sum => {}
                Some(pinned) => bad.push(format!("changed {key}: pinned {pinned}, now {sum}")),
                None => bad.push(format!("new {key} {sum}")),
            }
        }
        let dropped = was.keys().filter(|key| !now.contains_key(**key));
        bad.extend(dropped.map(|key| format!("dropped {key}")));
        if bad.is_empty() {
            return Ok(now.len());
        }
        Err(Error::InvalidInput(format!(
            "IR pins differ from {} (KONYOK_IR_BLESS=1 rewrites it):\n{}",
            path.display(),
            bad.join("\n")
        )))
    }
}

/// Adds one instance to a [`Pins`]: `pin!(pins, "op", fmt, checked, Kernel<..> [a b ..], knob =
/// value, ..)`. `Kernel` is the struct `#[cube(launch_unchecked)]` generates (`launch`: `checked`
/// true), one token per runtime argument between the brackets, then the comptime arguments in
/// declaration order. Knobs the type of `Kernel` carries (its format) come first in braces,
/// `[a b ..], {fmt = 1}, knob = value`: they name the key and are not arguments. A knob struct is an
/// argument the braces name field by field: `{fmt = 1, rows = 2} => (knobs)`.
#[macro_export]
macro_rules! pin {
    (
        $pins:expr, $op:expr, $fmt:expr, $checked:expr, $kernel:ty [$($arg:tt)*]
        $(, {$($typed:ident = $of_type:expr),*} $(=> ($($named:expr),*))?)?
        $(, $knob:ident = $value:expr)* $(,)?
    ) => {{
        let knobs: Vec<String> = vec![
            $($(format!("{}={:?}", stringify!($typed), $of_type),)*)?
            $(format!("{}={:?}", stringify!($knob), $value)),*
        ];
        $pins.add($op, $fmt, &knobs.join(","), || {
            let (settings, device, target) = $crate::pin::cx($checked);
            let kernel = <$kernel>::new(
                settings,
                device,
                target,
                $({ let _ = stringify!($arg); $crate::pin::Arg::arg() },)*
                $($($($named,)*)?)?
                $($value),*
            );
            $crate::pin::ir(&kernel)
        });
    }};
}
