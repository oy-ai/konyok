//! Extension hooks (konyok patch, `HH-PATCH.md`). The native Metal encoder ([`crate::native`])
//! and per-dispatch timestamps ([`crate::stamps`]) reach the launch path only through these
//! traits, installed once per process before the first device is created (their `install`).
//! Nothing installed: upstream behaviour.

use crate::WgpuResource;
use alloc::boxed::Box;
use alloc::sync::Arc;
use core::any::Any;
use core::ffi::c_void;
use core::ptr::NonNull;
use cubecl_common::bytes::Bytes;
use cubecl_server::kernel::BufferIOAttr;
use cubecl_server::memory_management::SharedMemoryBindings;
use std::sync::OnceLock;

/// The raw native buffer (`MTLBuffer`) behind a wgpu buffer; the wgpu buffer keeps it alive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeBuffer(pub NonNull<c_void>);

// SAFETY: an opaque handle; only the encoder that made it dereferences it.
unsafe impl Send for NativeBuffer {}
unsafe impl Sync for NativeBuffer {}

/// A kernel's native pipeline, opaque here.
pub type NativePipeline = Arc<dyn Any + Send + Sync>;

/// Workgroup count of a native dispatch.
#[derive(Debug, Clone, Copy)]
pub enum NativeCount {
    Static(u32, u32, u32),
    Indirect(NativeBuffer, u64),
}

/// Encodes launches natively instead of through wgpu.
pub trait NativeEncoder: Send + Sync {
    /// Allocate `desc` natively, wrapped into wgpu; `None` lets wgpu allocate.
    fn create_buffer(
        &self,
        device: &wgpu::Device,
        desc: &wgpu::BufferDescriptor<'_>,
    ) -> Option<(wgpu::Buffer, NativeBuffer)>;
    /// Compile an MSL kernel natively; `None` keeps its launches on wgpu.
    fn compile(
        &self,
        device: &wgpu::Device,
        source: &str,
        entry: &str,
        cube_dim: (u32, u32, u32),
        io: Option<&[BufferIOAttr]>,
    ) -> Option<NativePipeline>;
    /// The native state of a stream on `queue`, or `None`.
    fn new_stream(&self, queue: &wgpu::Queue) -> Option<Box<dyn NativeStream>>;
    /// Launches the scheduler holds per stream before it encodes them.
    fn sched_tasks(&self) -> usize;
    /// Base scheduler group when the ramp after a starved GPU is on.
    fn ramp_base(&self) -> Option<usize>;
    /// For the `n`-th launch after a starved GPU: `Some(true)` at the end of a ramp group,
    /// `Some(false)` inside one, `None` past the ramp.
    fn ramp_group_end(&self, n: usize, base: usize) -> Option<bool>;
    /// Largest host write encoded inline.
    fn max_inline_write(&self) -> usize;
    /// Count a launch that stayed on wgpu.
    fn count_fallback(&self);
    /// The trace clock (s), when the trace is on.
    fn trace_now(&self) -> Option<f64>;
    /// A trace line `tag,ts...` (the trace is on).
    fn trace(&self, tag: &str, ts: &[f64]);
    /// After a submission of wgpu-encoded work (GPU fairness, konyok docs/memory-guard.md):
    /// the encoder may wait for it and pause. Default: nothing.
    fn after_wgpu_submit(&self, _device: &wgpu::Device, _index: &wgpu::SubmissionIndex) {}
}

/// One stream's native encoding state.
pub trait NativeStream: Send + core::fmt::Debug {
    fn set_kernel(&mut self, name: &'static str);
    fn bindable(&self, resources: &[WgpuResource]) -> bool;
    /// Encode a dispatch; `true` when the open command buffer should be committed now.
    fn dispatch(
        &mut self,
        pipeline: &(dyn Any + Send + Sync),
        resources: &[WgpuResource],
        info: &[u64],
        count: NativeCount,
    ) -> bool;
    fn write(&mut self, dst: &WgpuResource, data: &[u8]) -> bool;
    fn can_read(&self) -> bool;
    fn copy_out(&mut self, slot: usize, src: &WgpuResource, len: u64);
    fn staged(&self, slot: usize, len: usize) -> Bytes;
    fn is_open(&self) -> bool;
    fn commit(&mut self, pins: SharedMemoryBindings);
    /// Why a command buffer that finished since the last call failed, if one did.
    fn take_failure(&mut self) -> Option<String>;
    /// No command buffer of this stream is running.
    fn gpu_idle(&mut self) -> bool;
    /// Nothing of this stream is open or running.
    fn idle(&mut self) -> bool;
    fn wait(&mut self);
}

/// Per-dispatch GPU timestamps.
pub trait StampHooks: Send + Sync {
    fn enabled(&self) -> bool;
    fn note_unstamped(&self);
    fn collect_requested(&self) -> bool;
    /// A stream's stamp ring, or `None` (no timestamp queries / budget spent).
    fn new_stream(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<Box<dyn StampStream>>;
}

/// Where a dispatch writes its two timestamps.
pub struct StampSlot {
    pub query_set: wgpu::QuerySet,
    pub begin: u32,
}

/// One stream's stamp ring.
pub trait StampStream: Send + core::fmt::Debug {
    /// The device writes timestamps between dispatches of one pass.
    fn inside_passes(&self) -> bool;
    /// The next slot needs the stream's encoder submitted first.
    fn needs_submit(&self) -> bool;
    fn slot(
        &mut self,
        kernel: &'static str,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> StampSlot;
    fn submitted(&mut self, index: &wgpu::SubmissionIndex);
    fn collect(&mut self, device: &wgpu::Device, queue: &wgpu::Queue);
}

/// A launch tap (konyok M4-C3b, `crates/konyok-backend/src/ltrace.rs`): kernel name, static workgroup
/// count (`[0; 3]` when dynamic), byte length of every bound resource in binding order, and the info
/// (scalar/metadata) words. Called for every launch the stream executes, native or wgpu.
pub type LaunchTap = fn(&'static str, [u32; 3], &[u64], &[u64]);

static NATIVE: OnceLock<&'static dyn NativeEncoder> = OnceLock::new();
static TAP: OnceLock<LaunchTap> = OnceLock::new();

/// Install the launch tap (first call wins).
pub fn set_launch_tap(tap: LaunchTap) {
    let _ = TAP.get_or_init(|| tap);
}

pub(crate) fn launch_tap() -> Option<LaunchTap> {
    TAP.get().copied()
}

/// The plane size every compute pipeline of a Vulkan device opened by this runtime is created at
/// (`VK_EXT_subgroup_size_control`). A device whose size is single, or that cannot require one in
/// compute, keeps the driver's choice and reports its own range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlaneSizeRequest {
    /// The widest size of the device's range, the one a cube is laid out for.
    #[default]
    Widest,
    /// This size, where the device's range holds it.
    Exact(u32),
    /// No size: the driver picks one per pipeline.
    Driver,
}

static PLANE_SIZE: OnceLock<PlaneSizeRequest> = OnceLock::new();

/// Set the plane size request (first call wins), before the first Vulkan device is opened.
pub fn set_plane_size(request: PlaneSizeRequest) {
    let _ = PLANE_SIZE.set(request);
}

/// The plane size request, [`PlaneSizeRequest::Widest`] when none was set.
pub fn plane_size() -> PlaneSizeRequest {
    PLANE_SIZE.get().copied().unwrap_or_default()
}

static STAMPS: OnceLock<&'static dyn StampHooks> = OnceLock::new();

/// Install the native encoder (first call wins).
pub fn set_native_encoder(encoder: Box<dyn NativeEncoder>) {
    let _ = NATIVE.get_or_init(|| Box::leak(encoder));
}

/// Install the timestamp hooks (first call wins).
pub fn set_stamp_hooks(hooks: Box<dyn StampHooks>) {
    let _ = STAMPS.get_or_init(|| Box::leak(hooks));
}

pub(crate) fn native() -> Option<&'static dyn NativeEncoder> {
    NATIVE.get().copied()
}

pub(crate) fn stamps() -> Option<&'static dyn StampHooks> {
    STAMPS.get().copied()
}

pub(crate) fn stamps_on() -> bool {
    stamps().is_some_and(|s| s.enabled())
}
