// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]
#![allow(rustdoc::broken_intra_doc_links)]
#![forbid(unsafe_code)]

//! `konyok-backend` — layer L0: devices and backend plugins.
//!
//! burn 0.22 has ONE tensor type (`burn::tensor::Tensor<D, K>`) whose runtime backend is chosen by
//! the [`Device`] value (burn-dispatch): every CubeCL runtime (CPU via LLVM, CUDA, ROCm, Metal,
//! Vulkan/wgpu) is the same `Cube` backend, plus the pure-Rust `Flex` CPU backend. So engine code is
//! written once against `Tensor` and never names a backend type; a [`BackendPlugin`] only knows how
//! to *open* a device of its kind, report its memory, and describe its capabilities.
//!
//! Rules (ARCHITECTURE.md §2, L0):
//! * no vendor-specific code in this crate: CUDA specifics (driver queries, CUDA graphs, any
//!   hand-tuned CUDA-only kernel variant) live in `plugins/konyok-backend-cuda`;
//! * each runtime is a cargo feature; a build without a runtime still compiles (its plugin is absent);
//! * custom kernels are CubeCL (one source for every runtime) plus a pure-Rust reference used on Flex
//!   and as the correctness oracle (see `konyok-ops`).

use konyok_core::{Bytes, Error, Plugin, Result, declare_registry, register};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

pub use burn::tensor::Device;

pub mod probe;
pub use probe::{allocator_reserved, device_stall};

/// Family of a backend plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    /// Host CPU (Flex or CubeCL-CPU). The default: a `BackendCaps::default()` describes a host.
    #[default]
    Cpu,
    /// NVIDIA GPU (CUDA).
    Cuda,
    /// AMD GPU (ROCm).
    Rocm,
    /// Apple GPU (Metal).
    Metal,
    /// A wgpu Vulkan device.
    Vulkan,
}

impl DeviceKind {
    /// Whether a CubeCL kernel on this runtime can reproduce ggml's **CUDA** summation order
    /// (`NumericsProfile::GgmlCuda`), which is what llama.cpp-hh's CUDA kernels do.
    ///
    /// * `Cuda` — by definition.
    /// * `Cpu` — the CubeCL CPU runtime executes the same `#[cube]` source with a deterministic
    ///   host reduction order; `konyok-quant`'s in-crate tests prove it bit-exact to the CUDA host
    ///   emulation (`cuda_emu`), so it is the CI device for this profile.
    /// * `Metal`, `Vulkan`, `Rocm` — **false**: a wgpu/Metal workgroup reduction does not sum in
    ///   MMVQ's order. Vulkan conformance measured 1e-3 on Q8_0 under `GgmlCuda` (2026-11, the
    ///   reason this rule exists). Metal was never shown to reproduce it either — only to stay
    ///   inside the 1e-5 conformance band. Add a kind here only with a bit-exactness test, never
    ///   from a tolerance.
    pub const fn reproduces_ggml_cuda_order(self) -> bool {
        matches!(self, DeviceKind::Cuda | DeviceKind::Cpu)
    }
}

/// What a backend can do. Kernels and loaders consult this instead of matching on backend ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BackendCaps {
    /// The runtime family. A CubeCL kernel's numerics claim is device-qualified by this
    /// (`NumericsProfile::reproduced_on`); host kernels ignore it.
    pub kind: DeviceKind,
    /// Runs CubeCL kernels (`#[cube]`): false only for Flex, which uses the Rust reference kernels.
    pub cubecl_kernels: bool,
    /// Runs f16 arithmetic.
    pub f16: bool,
    /// Runs bf16 arithmetic.
    pub bf16: bool,
    /// Weights live in host memory shared with the device (Apple unified memory, CPU).
    pub unified_memory: bool,
    /// Supports autodiff (burn `Device::autodiff`).
    pub autodiff: bool,
}

/// Total / free bytes of one device's memory, as the backend reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMemory {
    /// Total bytes of the device's memory.
    pub total: Bytes,
    /// Bytes free right now.
    pub free: Bytes,
    /// What burn's allocator holds for us right now (`Device::memory_pool_usage`).
    pub allocator_reserved: Bytes,
}

/// A parsed device selector: `cpu`, `flex`, `cuda:0`, `metal`, `vulkan:1`, `rocm:0`.
/// The part before `:` is a backend plugin id; the index defaults to 0.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceSpec {
    /// The backend plugin id (`cpu`, `metal`, ...).
    pub backend: String,
    /// The device index within that backend.
    pub index: usize,
}

impl FromStr for DeviceSpec {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        let (backend, index) = match s.split_once(':') {
            Some((b, i)) => (
                b,
                i.parse::<usize>()
                    .map_err(|_| Error::InvalidInput(format!("bad device index in {s:?}")))?,
            ),
            None => (s, 0),
        };
        if backend.is_empty() || !backend.chars().all(|c| c.is_ascii_lowercase() || c == '-') {
            return Err(Error::InvalidInput(format!("bad device selector {s:?}")));
        }
        Ok(DeviceSpec {
            backend: backend.to_string(),
            index,
        })
    }
}

impl fmt::Display for DeviceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.backend, self.index)
    }
}

/// A backend plugin: opens devices of one runtime.
pub trait BackendPlugin: Plugin {
    /// The family of devices this plugin opens.
    fn kind(&self) -> DeviceKind;

    /// Capabilities of this runtime (static; per-device differences go in `memory`).
    fn caps(&self) -> BackendCaps;

    /// Number of devices present (0 when the runtime is compiled in but no device/driver exists).
    fn device_count(&self) -> usize;

    /// Open device `index`.
    fn open(&self, index: usize) -> Result<Device>;

    /// Memory of device `index`. Backends that cannot report it return `Unsupported`; the memory
    /// manager then relies on its configured budget alone.
    fn memory(&self, index: usize) -> Result<DeviceMemory>;

    /// The elastic memory of `device`, when it is one of this backend's and has any.
    fn elastic(&self, _device: &Device) -> Option<&'static dyn elastic::ElasticMemory> {
        None
    }
}

declare_registry!(
    /// Every compiled-in backend plugin.
    pub BackendRegistry => dyn BackendPlugin
);

/// Open the device a selector names.
pub fn open(spec: &DeviceSpec) -> Result<Device> {
    BackendRegistry::require(&spec.backend)?.open(spec.index)
}

/// Capabilities of an *opened* device: the plugin's static caps refined by what the device itself
/// reports (`Device::supports_dtype`). Use this, not `BackendPlugin::caps` alone, when selecting
/// kernels: e.g. cube-cpu reports BF16 support (verified 11-04) although no static table said so.
pub fn device_caps(plugin_caps: BackendCaps, device: &Device) -> BackendCaps {
    BackendCaps {
        f16: device.supports_dtype(burn::tensor::DType::F16),
        bf16: device.supports_dtype(burn::tensor::DType::BF16),
        ..plugin_caps
    }
}

/// The plugin serving a selector's backend id. A selector naming a runtime this build does not
/// carry (metal, vulkan, cuda, rocm, cpu) gets an error naming the cargo feature that adds it (or
/// the release binary); `cpu` opens the flex backend when the build has no cube-cpu. Any other
/// unknown id keeps the registry's own NotFound error.
fn lookup_backend(backend: &str) -> Result<&'static dyn BackendPlugin> {
    if let Some(plugin) = BackendRegistry::get(backend) {
        return Ok(plugin);
    }
    if backend == "cpu" {
        if let Some(flex) = BackendRegistry::get("flex") {
            return Ok(flex);
        }
        return Err(Error::NotFound(
            "this build has no cpu backend; rebuild with --features cube-cpu \
             or use the release binary"
                .into(),
        ));
    }
    if matches!(backend, "metal" | "vulkan" | "cuda" | "rocm") {
        return Err(Error::NotFound(format!(
            "this build has no {backend} backend; rebuild with --features {backend} \
             or use the release binary"
        )));
    }
    BackendRegistry::require(backend)
}

/// Open a device and return it with its refined capabilities. A backend this build lacks fails
/// with an error naming the feature that adds it; see `lookup_backend`.
pub fn open_with_caps(spec: &DeviceSpec) -> Result<(Device, BackendCaps)> {
    let plugin = lookup_backend(&spec.backend)?;
    let device = plugin.open(spec.index)?;
    let caps = device_caps(plugin.caps(), &device);
    Ok((device, caps))
}

/// burn's CubeCL backend crate and CubeCL itself, for kernel crates (only with a cube runtime).
/// Inside [`with_cube!`] write `use konyok_backend::{burn_cubecl, cubecl};` so `#[cube]` finds `cubecl`.
/// `cubecl_environment`: CubeCL's stream identities and policy (`stream::{StreamId, set_policy}`;
/// the CUDA plugin runs the process on one stream for graph capture, task R03-mt2).
#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
pub use {burn_cubecl, cubecl, cubecl_environment};

#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
mod kernel_out;
#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
pub use kernel_out::{
    MAX_GROUPS_PER_DIM, cube_count, exact_grid_split, kernel_output, kernel_output_layout,
    kernel_outputs, padded_grid,
};

/// CPU worker pool plan: physical cores, reserved host cores, cache domains.
pub mod cpu_pool;
/// Device facts for launch decisions (konyok M4-C1).
pub mod devcaps;
/// The GPU driver a tuning result was measured under, so a result of another driver is measured
/// again.
pub mod driver;
/// Tensors whose device memory is committed and returned by range.
pub mod elastic;
/// Per-kernel device time (a measurement aid for `konyok dump --profile kernels`).
pub mod gate;
pub mod kernel_types;
pub mod knobs;

/// Polite GPU mode for this process (`--gpu-polite`; docs/memory-guard.md, "GPU fairness"): two
/// command buffers in flight, ~10 ms buffers, the GPU idles ≥ 20 % of the time. Call before the
/// first device opens; `false` when the GPU configuration was already fixed (or no wgpu runtime
/// is built).
pub fn set_gpu_polite() -> bool {
    #[cfg(any(feature = "metal", feature = "vulkan"))]
    {
        konyok_wgpu_ext::fair::configure(konyok_wgpu_ext::fair::GpuFairness::POLITE)
    }
    #[cfg(not(any(feature = "metal", feature = "vulkan")))]
    {
        false
    }
}
pub mod kernels;
/// The launch recorder (konyok M4-C1; bodies M4-C3).
pub mod ltrace;
/// `#[cube]` kernels as Metal source, for a host with its own command encoder.
#[cfg(feature = "metal")]
pub mod msl;
pub mod stamps;
pub mod trials;

/// The macOS release (`uname -r`), `None` on other systems. The GPU driver and the shader compiler
/// come with it.
pub fn system_release() -> Option<String> {
    #[cfg(target_os = "macos")]
    let release = Some(
        rustix::system::uname()
            .release()
            .to_string_lossy()
            .into_owned(),
    );
    #[cfg(not(target_os = "macos"))]
    let release = None;
    release
}

/// Emit read-only buffers `positions` (`[[buffer(n)]]`: the kernel's array/tensor arguments in
/// order) of the `#[cube]` kernel named `kernel` in Metal's `constant` address space, which reads
/// through the constant cache (vendor/cubecl-cpp/METAL4.md, "constant buffers"). Call before the
/// kernel's first launch. Other runtimes ignore it.
pub fn metal_constant_buffers(kernel: &str, positions: &[usize]) {
    #[cfg(feature = "metal")]
    cubecl_cpp::metal::constant::register_constant_buffers(kernel, positions);
    #[cfg(not(feature = "metal"))]
    let _ = (kernel, positions);
}

/// True when this build has at least one CubeCL runtime (burn's `Cube` backend exists).
pub const CUBE_RUNTIME: bool = cfg!(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
));

/// Expands its items only when a CubeCL runtime is compiled in (any of the `cube-cpu`, `cuda`,
/// `metal`, `vulkan`, `rocm` features of this crate). L1 kernel crates wrap their
/// `#[backend_extension(Cube)]` traits and `CubeBackend` impls in it: burn's own `cube_backend` cfg
/// is private to burn-dispatch, and a kernel crate's own features are not set by
/// `--features konyok-backend/cube-cpu`, whereas this crate's features are unified across the build.
#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
#[macro_export]
macro_rules! with_cube {
    ($($item:item)*) => { $($item)* };
}

/// See [`with_cube!`]: this build has no CubeCL runtime, so the items are dropped.
#[cfg(not(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
)))]
#[macro_export]
macro_rules! with_cube {
    ($($item:item)*) => {};
}

/// The complement of [`with_cube!`]: expands its items only when NO CubeCL runtime is compiled in.
#[cfg(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
))]
#[macro_export]
macro_rules! without_cube {
    ($($item:item)*) => {};
}

/// See [`without_cube!`].
#[cfg(not(any(
    feature = "cube-cpu",
    feature = "cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "rocm"
)))]
#[macro_export]
macro_rules! without_cube {
    ($($item:item)*) => { $($item)* };
}

/// Count devices with a runtime probe that may panic (burn/cubecl enumerate devices by opening
/// the driver; a missing driver or library panics inside them). A panic counts as no device.
pub fn count_devices(what: &str, probe: impl FnOnce() -> usize) -> usize {
    konyok_core::guard::catch(what, || Ok(probe())).unwrap_or(0)
}

/// This process's physical footprint and peak footprint in bytes (macOS `proc_pid_rusage`:
/// dirty anonymous memory + GPU allocations, what Activity Monitor's "Memory" shows); `None`
/// elsewhere. For load-memory traces (`KONYOK_MEM_TRACE`).
pub fn phys_footprint() -> Option<(u64, u64)> {
    konyok_memguard::sys::self_footprint()
}

/// Host RAM total/available — used by the CPU plugins and by Metal (unified memory): Linux from
/// /proc/meminfo, macOS and Windows through `konyok-memguard` (`hw.memsize` +
/// `host_statistics64`, `GlobalMemoryStatusEx`). Other OSes return `Unsupported` (never a panic)
/// until a builder adds them: they are compile targets, and the memory manager then runs on the
/// configured budget alone (`budgets_mib`).
pub fn host_memory() -> Result<DeviceMemory> {
    #[cfg(any(target_os = "macos", windows))]
    {
        let (total, available) = konyok_memguard::sys::host_memory()?;
        Ok(DeviceMemory {
            total: Bytes(total),
            free: Bytes(available),
            allocator_reserved: Bytes::ZERO,
        })
    }
    #[cfg(target_os = "linux")]
    {
        let text =
            std::fs::read_to_string("/proc/meminfo").map_err(|e| Error::io("/proc/meminfo", e))?;
        let field = |name: &str| -> Option<u64> {
            text.lines()
                .find(|l| l.starts_with(name))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kib| kib * 1024)
        };
        match (field("MemTotal:"), field("MemAvailable:")) {
            (Some(total), Some(free)) => Ok(DeviceMemory {
                total: Bytes(total),
                free: Bytes(free),
                allocator_reserved: Bytes::ZERO,
            }),
            _ => Err(Error::Format(
                "/proc/meminfo lacks MemTotal/MemAvailable".into(),
            )),
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        Err(Error::Unsupported(format!(
            "host memory query on {}: set budgets_mib.host in the registry config",
            std::env::consts::OS
        )))
    }
}

/// Whether `device` is the plain Flex CPU device (not wrapped in autodiff): host fast paths in L1
/// crates (rayon + SIMD over `&[f32]`) apply there; every other device keeps the burn composition
/// (which is also the differentiable path).
pub fn is_flex(device: &Device) -> bool {
    #[cfg(feature = "flex")]
    {
        matches!(device.as_dispatch(), burn::backend::DispatchDevice::Flex(_))
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = device;
        false
    }
}

/// Run `f` on the f32 values of `t` in place — no copy — when `t` is a contiguous f32 tensor on the
/// plain Flex device (row-major, as `into_data` would return them); `None` otherwise (the caller
/// then copies with `into_data`). The borrow cannot outlive the call; `t` is unchanged.
pub fn with_flex_f32<const D: usize, R>(
    t: &burn::tensor::Tensor<D>,
    f: impl FnOnce(&[f32]) -> R,
) -> Option<R> {
    #[cfg(feature = "flex")]
    {
        if !is_flex(&t.device()) {
            return None;
        }
        let ft = t.clone().try_into_primitive::<burn::backend::Flex>().ok()?;
        ft.as_slice::<f32>().map(f)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (t, f);
        None
    }
}

/// Pure-Rust eager CPU backend (burn-flex). Default correctness backend; runs reference kernels.
#[cfg(feature = "flex")]
#[derive(Debug)]
pub struct FlexBackend;

#[cfg(feature = "flex")]
impl Plugin for FlexBackend {
    fn id(&self) -> &'static str {
        "flex"
    }
    fn description(&self) -> &'static str {
        "pure-Rust CPU (burn-flex); reference kernels"
    }
}

#[cfg(feature = "flex")]
impl BackendPlugin for FlexBackend {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }
    fn caps(&self) -> BackendCaps {
        BackendCaps {
            kind: DeviceKind::Cpu,
            cubecl_kernels: false,
            f16: true,
            bf16: true,
            unified_memory: true,
            autodiff: cfg!(feature = "autodiff"),
        }
    }
    fn device_count(&self) -> usize {
        1
    }
    fn open(&self, index: usize) -> Result<Device> {
        if index != 0 {
            return Err(Error::NotFound(format!(
                "flex has one device, asked for {index}"
            )));
        }
        Ok(Device::flex())
    }
    fn memory(&self, _index: usize) -> Result<DeviceMemory> {
        host_memory()
    }
}

#[cfg(feature = "flex")]
register!(BackendRegistry, FlexBackend);

/// CubeCL CPU runtime (LLVM): runs the same `#[cube]` kernels as the GPUs, on the host.
#[cfg(feature = "cube-cpu")]
#[derive(Debug)]
pub struct CubeCpuBackend;

#[cfg(feature = "cube-cpu")]
impl Plugin for CubeCpuBackend {
    fn id(&self) -> &'static str {
        "cpu"
    }
    fn description(&self) -> &'static str {
        "CubeCL CPU runtime (LLVM); the GPU kernels on the host"
    }
}

#[cfg(feature = "cube-cpu")]
impl BackendPlugin for CubeCpuBackend {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cpu
    }
    fn caps(&self) -> BackendCaps {
        BackendCaps {
            kind: DeviceKind::Cpu,
            cubecl_kernels: true,
            f16: true,
            bf16: true,
            unified_memory: true,
            autodiff: cfg!(feature = "autodiff"),
        }
    }
    fn device_count(&self) -> usize {
        1
    }
    fn open(&self, index: usize) -> Result<Device> {
        if index != 0 {
            return Err(Error::NotFound(format!(
                "cpu has one device, asked for {index}"
            )));
        }
        Ok(Device::cpu())
    }
    fn memory(&self, _index: usize) -> Result<DeviceMemory> {
        host_memory()
    }
}

#[cfg(feature = "cube-cpu")]
register!(BackendRegistry, CubeCpuBackend);

/// Generic CubeCL GPU runtime without vendor-specific code (Metal, Vulkan, ROCm). These are
/// compile targets by design (Mac Studio = Metal, the Linux Vulkan box Max = Vulkan/ROCm); memory reporting comes
/// from burn's allocator until a vendor plugin adds driver queries.
#[cfg(any(feature = "metal", feature = "vulkan", feature = "rocm"))]
#[derive(Debug)]
pub struct CubeGpuBackend {
    pub id: &'static str,
    pub kind: DeviceKind,
}

#[cfg(any(feature = "metal", feature = "vulkan", feature = "rocm"))]
impl Plugin for CubeGpuBackend {
    fn id(&self) -> &'static str {
        self.id
    }
    fn description(&self) -> &'static str {
        "CubeCL GPU runtime (no vendor-specific code)"
    }
}

#[cfg(any(feature = "metal", feature = "vulkan", feature = "rocm"))]
impl BackendPlugin for CubeGpuBackend {
    fn kind(&self) -> DeviceKind {
        self.kind
    }
    fn caps(&self) -> BackendCaps {
        BackendCaps {
            kind: self.kind,
            cubecl_kernels: true,
            f16: true,
            bf16: !matches!(self.kind, DeviceKind::Vulkan),
            unified_memory: matches!(self.kind, DeviceKind::Metal),
            autodiff: cfg!(feature = "autodiff"),
        }
    }
    fn device_count(&self) -> usize {
        #[cfg(feature = "vulkan")]
        if matches!(self.kind, DeviceKind::Vulkan) {
            pin_wave();
        }
        count_devices(self.id, || match self.kind {
            #[cfg(feature = "metal")]
            DeviceKind::Metal => Device::enumerate(burn::tensor::DeviceType::Metal).len(),
            #[cfg(feature = "vulkan")]
            DeviceKind::Vulkan => Device::enumerate(burn::tensor::DeviceType::Vulkan).len(),
            #[cfg(feature = "rocm")]
            DeviceKind::Rocm => Device::enumerate(burn::tensor::DeviceType::Rocm).len(),
            _ => 0,
        })
    }
    fn open(&self, index: usize) -> Result<Device> {
        gate::on_open();
        #[cfg(feature = "vulkan")]
        if matches!(self.kind, DeviceKind::Vulkan) {
            pin_wave();
        }
        #[cfg(all(feature = "metal-native", target_os = "macos"))]
        if matches!(self.kind, DeviceKind::Metal) {
            konyok_memguard::set_gpu_probe(|| {
                konyok_wgpu_ext::native::working_set().map(|(max, used)| {
                    konyok_memguard::GpuWorkingSet {
                        recommended_max: konyok_core::Bytes(max),
                        allocated: konyok_core::Bytes(used),
                    }
                })
            });
        }
        match self.kind {
            #[cfg(feature = "metal")]
            DeviceKind::Metal => self.nth(burn::tensor::DeviceType::Metal, index),
            #[cfg(feature = "vulkan")]
            DeviceKind::Vulkan => self.nth(burn::tensor::DeviceType::Vulkan, index),
            #[cfg(feature = "rocm")]
            DeviceKind::Rocm => Ok(Device::rocm(index)),
            other => Err(Error::Unsupported(format!(
                "{other:?} runtime not compiled in"
            ))),
        }
    }
    fn memory(&self, index: usize) -> Result<DeviceMemory> {
        match self.kind {
            DeviceKind::Metal => host_memory(),
            #[cfg(feature = "vulkan")]
            DeviceKind::Vulkan => self.card_memory(index),
            _ => Err(Error::Unsupported(format!(
                "{}:{index}: no driver memory query without a vendor plugin; set budgets_mib",
                self.id
            ))),
        }
    }
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
impl CubeGpuBackend {
    /// Device `index` of burn's enumeration on graphics API `ty`; a missing driver (a panic
    /// inside cubecl) or an index past the end is an error naming what was found.
    fn nth(&self, ty: burn::tensor::DeviceType, index: usize) -> Result<Device> {
        let devices = konyok_core::guard::catch(self.id, || Ok(Device::enumerate(ty)))?;
        let device = devices.get(index).cloned().ok_or_else(|| {
            Error::Unsupported(format!(
                "{}:{index}: no such device ({} enumerated)",
                self.id,
                devices.len()
            ))
        })?;
        configure_wgpu(&device);
        Ok(device)
    }
}

#[cfg(feature = "vulkan")]
impl CubeGpuBackend {
    /// The memory of Vulkan device `index`, as its driver reports it. The device is looked up once:
    /// the memory manager asks before every load.
    fn card_memory(&self, index: usize) -> Result<DeviceMemory> {
        static KNOWN: std::sync::Mutex<std::collections::BTreeMap<usize, Device>> =
            std::sync::Mutex::new(std::collections::BTreeMap::new());
        let mut known = KNOWN
            .lock()
            .map_err(|_| Error::Internal("Vulkan device list poisoned".into()))?;
        let device = match known.get(&index) {
            Some(device) => device.clone(),
            None => {
                let device = self.open(index)?;
                known.insert(index, device.clone());
                device
            }
        };
        let burn::backend::DispatchDevice::Cube(cubecl::Device::Wgpu(card)) = device.as_dispatch()
        else {
            return Err(Error::Internal(format!(
                "{}:{index} is not a wgpu device",
                self.id
            )));
        };
        let (total, free) = cubecl::wgpu::vulkan::device_memory(card).ok_or_else(|| {
            Error::Unsupported(format!(
                "{}:{index}: the driver reports no GPU memory; set budgets_mib",
                self.id
            ))
        })?;
        Ok(DeviceMemory {
            total: Bytes(total),
            free: Bytes(free),
            allocator_reserved: Bytes::ZERO,
        })
    }
}

/// Bring the wgpu runtime of `device` up with our [`RuntimeOptions`](cubecl::wgpu::RuntimeOptions)
/// before anything else touches it (metal-perf H3). CubeCL's default dynamic memory is `Adaptive`:
/// every allocation coalesces every page of its sliced pool, and every cleanup walks the pools a
/// growth left behind (`MemoryPage::coalesce` + `SlicedPool::release_empty` were ~65 % of the
/// device thread in a decode `sample`; a bonsai decode step allocates ~1,500 kernel outputs).
/// `ExclusivePages` serves each allocation from a free page of its size bucket: O(pages in the
/// bucket), no coalescing, no page carving. Decode's activation shapes repeat every token, so the
/// buckets reach a steady state after the first step and a step allocates nothing new from the
/// driver. `tasks_max` is how many dispatches wgpu records before it submits a command buffer.
///
/// On macOS (Metal) and on a card with its own memory the default is CubeCL's `Adaptive` (with the
/// vendored patch) instead; see the numbers at the match below. RTX 3090, Vulkan, exclusive vs
/// adaptive: a Qwen3.8-27B file of 17 GB runs out of memory vs answers, Qwen3-4B Q4_K_M peaks at
/// 10.0 vs 8.5 GB and decodes 135 vs 137 t/s, Qwen3-0.6B Q8_0 222 vs 186 t/s. `KONYOK_WGPU_MEMORY=adaptive|exclusive` picks either on any OS;
/// `KONYOK_WGPU_TASKS_MAX=<n>` overrides the
/// task batch (default here 128; CubeCL's default 32). A device whose runtime is already up
/// (opened twice in one process) keeps its first configuration.
///
/// Asks the vendored runtime for the pinned compute wave before the first Vulkan device is opened:
/// every compute pipeline of the device is then created at that plane size
/// (`VK_EXT_subgroup_size_control`), and the device reports it as its one plane size. A device
/// that cannot require the size keeps the driver's choice and reports its own range, so the
/// fixed-width kernels stay off there. Runs once per process;
/// [`plane_request`](crate::devcaps::plane_request) maps the
/// [`KONYOK_VK_WAVE`](crate::knobs::backend::Backend::wave) knob and the exact preset.
#[cfg(feature = "vulkan")]
fn pin_wave() {
    use cubecl::wgpu::hooks::{PlaneSizeRequest, set_plane_size};
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        let knob = crate::knobs::backend::get()
            .wave
            .as_deref()
            .unwrap_or("auto");
        let exact = konyok_config::section::<konyok_config::fixed::Numerics>().numerics == "exact";
        set_plane_size(match crate::devcaps::plane_request(knob, exact) {
            Some(width) => PlaneSizeRequest::Exact(width),
            None => PlaneSizeRequest::Driver,
        });
    });
}

/// How often a GPU of this process lost work it had accepted (`cubecl_wgpu::lost_work`): results
/// kept on a device since before the last change may be wrong.
pub fn lost_work() -> u64 {
    #[cfg(any(feature = "metal", feature = "vulkan"))]
    return cubecl::wgpu::lost_work();
    #[cfg(not(any(feature = "metal", feature = "vulkan")))]
    0
}

/// Vulkan (Strix Halo, RADV, Qwen3.6-35B-A3B, ~440 launches per decode token): at 128 the GPU
/// idles 1.3–2.3 ms per token after the logits read-back until the host has built 128 launches;
/// 32 measured tg128 56.1 vs 53.0 t/s in one session but 56.5 vs 56.4 in the next (the live
/// services share the GPU), and pp512 lost every time (970 vs 1008, 805 vs 998: more
/// submissions while another process holds the GPU), so 128 stays.
#[cfg(any(feature = "metal", feature = "vulkan"))]
fn has_own_memory(device: &cubecl::wgpu::WgpuDevice) -> bool {
    use cubecl::wgpu::WgpuDeviceKind;
    matches!(device.kind, WgpuDeviceKind::DiscreteGpu(_))
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
fn configure_wgpu(device: &Device) {
    use burn::backend::DispatchDevice;
    use cubecl::wgpu::{AutoGraphicsApi, MemoryConfiguration, RuntimeOptions, try_init_setup};
    konyok_wgpu_ext::install();
    cubecl::wgpu::hooks::set_launch_tap(|name, grid, sizes, info| {
        if crate::ltrace::recording() {
            crate::ltrace::wgpu_dispatch(name, grid, sizes, info);
        }
    });
    let DispatchDevice::Cube(outer) = device.as_dispatch() else {
        return;
    };
    let cubecl::Device::Wgpu(wgpu_device) = outer else {
        return;
    };
    let memory_config = match crate::knobs::backend::get().wgpu_memory.as_deref() {
        Some("adaptive") => MemoryConfiguration::default(),
        Some("exclusive") => MemoryConfiguration::ExclusivePages,
        _ if cfg!(target_os = "macos") || has_own_memory(wgpu_device) => {
            MemoryConfiguration::default()
        }
        _ => MemoryConfiguration::ExclusivePages,
    };
    let mem_name = format!("{memory_config:?}");
    let tasks_max = crate::knobs::backend::get().wgpu_tasks_max;
    let options = RuntimeOptions {
        tasks_max,
        memory_config,
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        try_init_setup::<AutoGraphicsApi>(wgpu_device, options)
    })) {
        Ok(Ok(setup)) => {
            let info = setup.adapter.get_info();
            driver::record(outer, &info.driver, &info.driver_info);
            if crate::knobs::backend::get().wgpu_debug {
                eprintln!(
                    "konyok-backend: wgpu {wgpu_device:?} up: tasks_max {tasks_max}, {mem_name}"
                );
            }
        }
        Ok(Err(e)) => {
            if crate::knobs::backend::get().wgpu_debug {
                eprintln!("konyok-backend: wgpu {wgpu_device:?} keeps its first setup: {e}");
            }
        }
        Err(_) => {}
    }
}

#[cfg(feature = "metal")]
register!(
    BackendRegistry,
    CubeGpuBackend {
        id: "metal",
        kind: DeviceKind::Metal
    }
);
#[cfg(feature = "vulkan")]
register!(
    BackendRegistry,
    CubeGpuBackend {
        id: "vulkan",
        kind: DeviceKind::Vulkan
    }
);
#[cfg(feature = "rocm")]
register!(
    BackendRegistry,
    CubeGpuBackend {
        id: "rocm",
        kind: DeviceKind::Rocm
    }
);

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_host_memory_is_reported() {
        let m = host_memory().unwrap();
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .unwrap();
        let installed: u64 = String::from_utf8(out.stdout)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert_eq!(m.total.0, installed, "{m:?}");
        assert!(m.free.0 > 0 && m.free.0 <= m.total.0, "{m:?}");
    }

    #[test]
    fn parse_specs() {
        let s: DeviceSpec = "cuda:1".parse().unwrap();
        assert_eq!((s.backend.as_str(), s.index), ("cuda", 1));
        let s: DeviceSpec = "flex".parse().unwrap();
        assert_eq!(s.index, 0);
        assert!("CUDA:x".parse::<DeviceSpec>().is_err());
        assert!("".parse::<DeviceSpec>().is_err());
    }

    #[cfg(feature = "flex")]
    #[test]
    fn device_caps_come_from_the_device() {
        let (_, caps) = open_with_caps(&"flex".parse().unwrap()).unwrap();
        assert!(caps.f16);
        assert!(!caps.cubecl_kernels);
        assert_eq!(caps.kind, DeviceKind::Cpu);
    }

    #[test]
    fn ggml_cuda_order_is_a_cuda_and_cubecl_cpu_claim() {
        assert_eq!(DeviceKind::default(), DeviceKind::Cpu);
        assert_eq!(BackendCaps::default().kind, DeviceKind::Cpu);
        assert!(DeviceKind::Cuda.reproduces_ggml_cuda_order());
        assert!(DeviceKind::Cpu.reproduces_ggml_cuda_order());
        for kind in [DeviceKind::Metal, DeviceKind::Vulkan, DeviceKind::Rocm] {
            assert!(!kind.reproduces_ggml_cuda_order(), "{kind:?}");
        }
    }

    #[cfg(feature = "flex")]
    #[test]
    fn the_flex_plugin_declares_a_cpu_kind() {
        assert_eq!(
            BackendRegistry::require("flex").unwrap().caps().kind,
            DeviceKind::Cpu
        );
    }

    #[test]
    fn unknown_backend_hint() {
        #[cfg(not(feature = "vulkan"))]
        {
            let spec: DeviceSpec = "vulkan:0".parse().unwrap();
            let message = open_with_caps(&spec).unwrap_err().to_string();
            assert!(
                message.contains("this build has no vulkan backend"),
                "{message}"
            );
            assert!(message.contains("--features vulkan"), "{message}");
        }
        #[cfg(all(feature = "flex", not(feature = "cube-cpu")))]
        {
            let spec: DeviceSpec = "cpu".parse().unwrap();
            let (device, caps) = open_with_caps(&spec).unwrap();
            assert!(is_flex(&device));
            assert_eq!(caps.kind, DeviceKind::Cpu);
        }
    }

    #[cfg(feature = "flex")]
    #[test]
    fn flex_device_runs_a_tensor_op() {
        use burn::tensor::{Tensor, TensorData};
        BackendRegistry::validate().unwrap();
        let dev = open(&"flex".parse().unwrap()).unwrap();
        let a = Tensor::<1>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0], [3]), &dev);
        let b = a.clone() + a;
        let v = b.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(v, vec![2.0, 4.0, 6.0]);
    }
}
