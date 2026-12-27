// SPDX-License-Identifier: Apache-2.0

//! Replay of a recorded decode step (CUDA graphs): the helpers the model's graph runner needs.
//!
//! A recorded launch keeps its buffers and its launch arguments, so a step can be replayed only if
//! every launch of it reads what changes from one step to the next on the device, from buffers
//! that stay where they are: the step's scalars ([`crate::step`]), the input row (written in place
//! before the replay, [`write_f32`]), the KV storage and its block table (fixed allocations, the
//! table written in place when a page is added), the RoPE table (sized for the context up front)
//! and the recurrent state (updated in place while [`persistent`] is on).
//!
//! * [`mode`]: replay is on by default (CUDA only: the runner checks the device); `KONYOK_GRAPH=0`
//!   keeps the eager launches
//!   ([`set_mode`] overrides it; [`fail_next_capture`] makes the next capture fail, for tests).
//! * [`set_persistent`] / [`persistent`]: while on, the kernels that carry state from one step to
//!   the next (GDN decode) write it into the buffers they read instead of new tensors, so the
//!   buffers a recording captured stay the live state.
//! * [`buffer_key`]: the identity of a tensor's device buffer (a recording is valid only while
//!   the buffers it captured are the ones the caches hold).
//! * [`write_f32`], [`copy_into`], [`deep_copy`]: in-place writes and device copies.
//! * [`prepare`], [`start`], [`stop`], [`Graph::replay`]: CubeCL's capture API for `device`.
//! * [`capture_guard`]: the process-wide capture lock (task R03-mt2: one lock for the process,
//!   re-entrant per thread, poison-tolerant; held by [`crate::tensor::to_host`] and the runners'
//!   `forward`/`forward_verify` while they drive a CUDA device that may be capturing).
//!
//! Task R03-mt (; split → R03-mt1 `tensor::to_host` returns `Err`, R03-mt2
//! this lock, R03-mt3 a failed capture runs that step eagerly): two graph models decoding on two
//! OS threads with replay on must not break each other's captures (cubecl-cuda begins captures
//! in `CU_STREAM_CAPTURE_MODE_GLOBAL`: another thread's sync invalidates them).

use burn::tensor::{Device, Int, Tensor};
use konyok_core::{Error, Result};
use std::sync::atomic::{AtomicBool, Ordering};

/// R03-mt2: held while a thread drives a CUDA device that may be capturing (see
/// [`capture_guard`]). Dropping it releases the lock when this thread's outermost guard goes.
#[derive(Debug)]
pub struct CaptureGuard {
    /// The process-wide lock; only this thread's outermost CUDA guard holds it (`None`: an inner
    /// CUDA guard, or a guard that holds nothing off CUDA / with the replay mode off).
    lock: Option<std::sync::MutexGuard<'static, ()>>,
    /// Whether this guard counted itself in the thread's depth counter (CUDA + replay mode on);
    /// [`Drop`] decrements it, so every guard that counted must be dropped exactly once.
    counted: bool,
}

impl Drop for CaptureGuard {
    /// R03-mt2: the depth counter goes down; the outermost guard releases the lock.
    fn drop(&mut self) {
        if self.counted {
            DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
        drop(self.lock.take());
    }
}

/// R03-mt2: the process-wide capture lock (one for the whole process, every device).
static CAPTURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// R03-mt2: take the process-wide capture lock for `device`.
///
/// * One `static` `std::sync::Mutex<()>` for the whole process (both runners, every device).
/// * Re-entrant on one thread: a `thread_local!` depth counter; only the outermost guard holds the
///   `MutexGuard` (the inner ones hold nothing); `Drop` decrements, the outermost releases.
///   A poisoned mutex is taken anyway (`PoisonError::into_inner`): never panic, never `Err`.
/// * A guard that holds nothing (and never blocks) off CUDA (`!is_cuda(device)`) or with
///   [`mode`] off.
///
/// Callers (R03-mt2, first line of each: `let _g = konyok_ops::graph::capture_guard(..)?;`):
/// `konyok_exec::model` `CausalLm::forward` and `forward_verify`, `konyok_model_qwen35::model` the same
/// two (for `&self.device`), and [`crate::tensor::to_host`] (for `x.device()`).
///
/// The lock alone is not enough (measured on `replay_mt`: lock only 0/3 green): cubecl gives
/// every OS thread its own stream, so a capture on thread A's stream reads buffers another
/// stream wrote last (weights loaded on the main thread, the step buffer and RoPE tables that
/// are one per device) and cubecl inserts a cross-stream wait inside the window, which the
/// driver refuses (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`). R03-mt2 therefore also switches
/// CubeCL to one stream for the process when a CUDA device is opened
/// (`plugins/konyok-backend-cuda/src/lib.rs` `CudaBackend::open`, before `Device::cuda(index)`:
/// `konyok_backend::cubecl_environment::stream::set_policy(StreamPolicy::Single)`); lock + one
/// stream: 3/3 green. With the lock the work is serialised anyway.
///
pub fn capture_guard(device: &Device) -> Result<CaptureGuard> {
    if !is_cuda(device) || !mode() {
        return Ok(CaptureGuard {
            lock: None,
            counted: false,
        });
    }
    let outermost = DEPTH.with(|d| {
        let outermost = d.get() == 0;
        d.set(d.get().saturating_add(1));
        outermost
    });
    let lock = outermost.then(|| {
        CAPTURE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    });
    Ok(CaptureGuard {
        lock,
        counted: true,
    })
}

/// R03-why: why a capture (or the `graph_prepare` before it) was refused, from the backend's
/// error text (cubecl puts the failing CUDA call and its `CUresult` in it):
/// * `alloc_in_window`: an allocation inside the open window found no page the prepared pools
///   hold ("no page may be added") — something the step needs was not allocated in `prepare`;
/// * `invalidated`: `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` (an unsafe call — sync, `cuMemAlloc`,
///   a blocking copy — from any thread while a GLOBAL-mode capture was open, or a cross-stream
///   wait inside the window);
/// * `unsupported`: `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` (a sync / host wait inside the window);
/// * `already_prepared`: `graph_prepare` while another prepare is open on the same stream (two
///   models share the one CubeCL stream; the other model is between its prepare and capture);
/// * `skipped_op`: a launch inside the window read a buffer carrying an earlier failure;
/// * `memory_node`: the recording holds a memory node (an async alloc inside the window);
/// * `oom`: the device ran out of memory (`cuGraphInstantiate`, or an allocation inside the window:
///   "out of device memory", which also skips the launches after it);
/// * `injected`: [`fail_next_capture`]; `other`: anything else.
pub fn refusal_reason(e: &Error) -> &'static str {
    let t = e.to_string();
    if t.contains("failure injected") {
        "injected"
    } else if t.contains("already prepared") {
        "already_prepared"
    } else if t.contains("STREAM_CAPTURE_INVALIDATED") {
        "invalidated"
    } else if t.contains("STREAM_CAPTURE_UNSUPPORTED") {
        "unsupported"
    } else if t.contains("OUT_OF_MEMORY")
        || t.contains("out of memory")
        || t.contains("out of device memory")
    {
        "oom"
    } else if t.contains("no page may be added") {
        "alloc_in_window"
    } else if t.contains("memory node") {
        "memory_node"
    } else if t.contains("was skipped") || t.contains("carried the failure") {
        "skipped_op"
    } else {
        "other"
    }
}

/// R03-why: the first line of `e` that names the failing call (for the one-line warning).
pub fn refusal_detail(e: &Error) -> String {
    let t = e.to_string();
    let pick = t
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .find(|l| l.contains("CUDA_ERROR") || l.contains("No room") || l.contains("failed:"))
        .or_else(|| t.lines().next())
        .unwrap_or("");
    pick.chars().take(240).collect()
}

/// R03-why: `thread name (id)` of the caller, for the refusal warning.
pub fn thread_label() -> String {
    let t = std::thread::current();
    format!("{} ({:?})", t.name().unwrap_or("unnamed"), t.id())
}

/// 0: follow `KONYOK_GRAPH`; 1: off; 2: on ([`set_mode`]).
static MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether decode steps are replayed from a recording (default on; `KONYOK_GRAPH=0` turns it off;
/// read once), unless [`set_mode`] overrides it.
pub fn mode() -> bool {
    match MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => konyok_config::section::<konyok_config::fixed::Exec>().graph,
    }
}

/// Override [`mode`] for the process (`None`: back to `KONYOK_GRAPH`). Tests and A/B harnesses.
pub fn set_mode(on: Option<bool>) {
    MODE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

static FAIL_NEXT: AtomicBool = AtomicBool::new(false);
static REPLAYS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Replays run in this process (tests check that the graph path actually ran).
pub fn replays() -> u64 {
    REPLAYS.load(Ordering::Relaxed)
}

/// Make the next [`stop`] fail after closing the capture (the recording is dropped), as a
/// capture the driver refuses would: tests of the runner's fallback.
pub fn fail_next_capture() {
    FAIL_NEXT.store(true, Ordering::Relaxed);
}

static DOOM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Make the next `n` captures really fail (tests of the runner's fallback, R03-mt3): [`stop`]
/// first allocates a fresh 256 MiB buffer inside the still-open window, which no memory page
/// holds, so CubeCL dooms the window and, on stop, claims every buffer the window wrote ("The
/// bytes were never written") — as a capture the driver refuses does, unlike
/// [`fail_next_capture`], which drops a graph that sealed fine. Returns how many were still
/// pending (`doom_next_captures(0)` reads and clears).
pub fn doom_next_captures(n: u32) -> u32 {
    DOOM.swap(n, Ordering::Relaxed)
}

static BAKED: AtomicBool = AtomicBool::new(false);

/// R03-pos: a launch of the current persistent step (recorded, or a warm-up step that would be
/// recorded) took a per-step value from the host as a launch argument or an upload (a windowed
/// attention's key range, a RoPE angle row the device step buffer does not index): a recording
/// would replay it at the recorded step. No-op outside a persistent step. The graph runner
/// ([`take_baked`]) then runs the step eagerly and records nothing with it.
pub fn note_baked(what: &str) {
    if persistent()
        && !BAKED.swap(true, Ordering::Relaxed)
        && konyok_config::section::<konyok_config::fixed::Exec>().graph_trace
    {
        eprintln!("konyok graph: step not replayable: {what} is a host value");
    }
}

/// Whether a launch since the last call took a per-step host value ([`note_baked`]); clears it.
pub fn take_baked() -> bool {
    BAKED.swap(false, Ordering::Relaxed)
}

static PERSISTENT: AtomicBool = AtomicBool::new(false);

/// Turn in-place state updates on or off (the graph runner turns them on around the steps it
/// records or replays and the warm-up steps before; off, every kernel returns new tensors).
pub fn set_persistent(on: bool) {
    PERSISTENT.store(on, Ordering::Relaxed);
}

/// See [`set_persistent`].
pub fn persistent() -> bool {
    PERSISTENT.load(Ordering::Relaxed)
}

konyok_backend::with_cube! {
    use burn::backend::DispatchDevice;
    use konyok_backend::burn_cubecl::{CubeBackend, tensor::CubeTensor};
    use konyok_backend::cubecl;

    mod kernel {
        use super::cubecl;
        use cubecl::prelude::*;

        /// `dst[i] = src[i]` for `i < n` (both contiguous).
        #[cube(launch)]
        pub fn copy_kernel(src: &Tensor<f32>, dst: &mut Tensor<f32>, n: u32) {
            let i = ABSOLUTE_POS;
            if i < n as usize {
                dst[i] = src[i];
            }
        }

        /// `dst[to + i] = src[from + i]` for `i < n` (both contiguous).
        #[cube(launch)]
        pub fn copy_range_kernel(src: &Tensor<f32>, dst: &mut Tensor<f32>, from: u32, to: u32, n: u32) {
            let i = ABSOLUTE_POS;
            if i < n as usize {
                dst[to as usize + i] = src[from as usize + i];
            }
        }
    }

    fn client_of(device: &Device) -> Option<cubecl::client::Client> {
        match device.as_dispatch() {
            DispatchDevice::Cube(dev) => Some(dev.client()),
            _ => None,
        }
    }

    /// Whether `device` is a CUDA device (the only runtime the graph runner records on).
    pub fn is_cuda(device: &Device) -> bool {
        matches!(device.as_dispatch(), DispatchDevice::Cube(cubecl::Device::Cuda(_)))
    }

    /// Whether `device` is a wgpu device (Vulkan, wgpu-Metal): its recordings are the software
    /// graph of the vendored `cubecl-wgpu` (`vendor/cubecl-wgpu/src/compute/graph.rs`).
    pub fn is_wgpu(device: &Device) -> bool {
        matches!(device.as_dispatch(), DispatchDevice::Cube(cubecl::Device::Wgpu(_)))
    }

    fn key_of(t: &CubeTensor) -> (usize, u64) {
        (t.handle.memory.descriptor().id.value, t.handle.offset_start.unwrap_or(0))
    }

    /// The identity of `t`'s device buffer: (allocation id, byte offset). `None` off CubeCL.
    pub fn buffer_key<const D: usize>(t: &Tensor<D>) -> Option<(usize, u64)> {
        let p = t.clone().try_into_primitive::<CubeBackend>().ok()?;
        Some(key_of(&p))
    }

    /// [`buffer_key`] of an int tensor.
    pub fn buffer_key_int(t: &Tensor<1, Int>) -> Option<(usize, u64)> {
        let p = t.clone().try_into_primitive::<CubeBackend>().ok()?;
        Some(key_of(&p))
    }

    /// Write `v` into `t`'s buffer in place (stream-ordered after the launches before it).
    /// `false` (nothing written) off CubeCL, for a non-contiguous or non-f32 tensor, or a length
    /// mismatch.
    pub fn write_f32<const D: usize>(t: &Tensor<D>, v: &[f32]) -> bool {
        let Ok(p) = t.clone().try_into_primitive::<CubeBackend>() else { return false };
        if p.dtype != burn::tensor::DType::F32
            || !p.is_contiguous() || (p.handle.size() as usize) < 4 * v.len()
            || p.meta.shape().iter().product::<usize>() != v.len()
        {
            return false;
        }
        let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_ne_bytes()).collect();
        p.client.write(&p.handle, cubecl::bytes::Bytes::from_bytes_vec(bytes));
        true
    }

    /// Write `v` into an i32 tensor's buffer in place (see [`write_f32`]). The buffer may be
    /// larger than the tensor (an int tensor made `from_data` can sit in an allocation sized for
    /// 64-bit elements): the words go to its start, where the kernels read them.
    pub fn write_i32(t: &Tensor<1, Int>, v: &[i32]) -> bool {
        let Ok(p) = t.clone().try_into_primitive::<CubeBackend>() else { return false };
        if p.dtype != burn::tensor::DType::I32
            || !p.is_contiguous()
            || (p.handle.size() as usize) < 4 * v.len()
            || p.meta.shape().iter().product::<usize>() != v.len()
        {
            if konyok_config::section::<konyok_config::fixed::Exec>().graph_trace {
                eprintln!(
                    "konyok-ops graph: write_i32 refused: dtype {:?} contiguous {} ({} bytes) shape {:?} for {} words",
                    p.dtype, p.is_contiguous(), p.handle.size(), p.meta.shape(), v.len()
                );
            }
            return false;
        }
        let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_ne_bytes()).collect();
        p.client.write(&p.handle, cubecl::bytes::Bytes::from_bytes_vec(bytes));
        true
    }

    /// Copy `src` into `dst`'s buffer (one launch; f32, contiguous, same element count). `false`
    /// where that does not hold.
    pub fn copy_into<const D: usize, const E: usize>(src: &Tensor<D>, dst: &Tensor<E>) -> bool {
        let (Ok(s), Ok(d)) = (
            src.clone().try_into_primitive::<CubeBackend>(),
            dst.clone().try_into_primitive::<CubeBackend>(),
        ) else {
            return false;
        };
        let n = s.meta.shape().iter().product::<usize>();
        if s.dtype != burn::tensor::DType::F32
            || d.dtype != s.dtype
            || !d.is_contiguous() || (d.handle.size() as usize) < 4 * n
            || d.meta.shape().iter().product::<usize>() != n
            || u32::try_from(n).is_err()
        {
            return false;
        }
        if n == 0 {
            return true;
        }
        let s = konyok_backend::burn_cubecl::kernel::into_contiguous(s);
        let client = s.client.clone();
        let dim = cubecl::CubeDim::new_1d(256);
        let count = cubecl::CubeCount::Static(n.div_ceil(256) as u32, 1, 1);
        kernel::copy_kernel::launch(&client, count, dim, s.into_tensor_arg(), d.into_tensor_arg(), n as u32);
        true
    }

    /// Copy page `from` of the pool `src` over page `to` of the pool `dst`, in place (one launch;
    /// f32, contiguous, pages of the same shape). `false` where that does not hold.
    pub fn copy_page(src: &Tensor<4>, from: usize, dst: &Tensor<4>, to: usize) -> bool {
        let ([src_pages, src_page @ ..], [dst_pages, dst_page @ ..]) = (src.dims(), dst.dims());
        let len: usize = src_page.iter().product();
        let (Ok(src), Ok(dst)) = (
            src.clone().try_into_primitive::<CubeBackend>(),
            dst.clone().try_into_primitive::<CubeBackend>(),
        ) else {
            return false;
        };
        let words = src_pages.max(dst_pages) * len;
        if src_page != dst_page
            || from >= src_pages
            || to >= dst_pages
            || src.dtype != burn::tensor::DType::F32
            || dst.dtype != src.dtype
            || !src.is_contiguous()
            || !dst.is_contiguous()
            || u32::try_from(words).is_err()
        {
            return false;
        }
        let client = src.client.clone();
        kernel::copy_range_kernel::launch(
            &client,
            cubecl::CubeCount::Static(len.div_ceil(256) as u32, 1, 1),
            cubecl::CubeDim::new_1d(256),
            src.into_tensor_arg(),
            dst.into_tensor_arg(),
            (from * len) as u32,
            (to * len) as u32,
            len as u32,
        );
        true
    }

    /// A fresh buffer holding `t`'s values (one launch). `None` off CubeCL or for a non-f32 tensor.
    /// Drop this thread's per-thread decode scratch (`crate::q8` scratch and published codes):
    /// after a refused capture (R03-mt3) what the window wrote there carries the failure.
    pub fn release_thread_scratch() {
        crate::q8::release_thread();
    }

    pub fn deep_copy<const D: usize>(t: &Tensor<D>) -> Option<Tensor<D>> {
        let p = t.clone().try_into_primitive::<CubeBackend>().ok()?;
        if p.dtype != burn::tensor::DType::F32 {
            return None;
        }
        let out = konyok_backend::kernel_output(p.client.clone(), p.device.clone(), burn::tensor::Shape::new(t.dims()), p.dtype);
        let out = Tensor::<D>::from_primitive::<CubeBackend>(out);
        copy_into(t, &out).then_some(out)
    }

    /// A recorded launch sequence ([`stop`]); dropping it releases the recording and the pages it
    /// guarded.
    pub struct Graph(cubecl::client::Graph);

    impl std::fmt::Debug for Graph {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            self.0.fmt(f)
        }
    }

    impl Graph {
        /// Re-run the recorded launches on the stream they were recorded on.
        ///
        /// The caller keeps every buffer the recording read or wrote alive and unshared while the
        /// replay runs, and writes the step's inputs on the same thread (stream) before it.
        pub fn replay(&self) -> Result<()> {
            REPLAYS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: the graph runner holds the caches' buffers (their identities are checked
            unsafe { self.0.replay() }.map_err(|e| Error::Backend(format!("graph replay: {e:?}")))
        }
    }

    fn client_or_err(device: &Device) -> Result<cubecl::client::Client> {
        client_of(device).ok_or_else(|| Error::Unsupported("graph capture: not a CubeCL device".into()))
    }

    /// Prepare this thread's stream of `device` for a capture (before the warm-up run).
    pub fn prepare(device: &Device) -> Result<()> {
        client_or_err(device)?
            .graph_prepare()
            .map_err(|e| Error::Backend(format!("graph_prepare: {e:?}")))
    }

    /// Start recording (after [`prepare`] and a warm-up run).
    pub fn start(device: &Device) -> Result<()> {
        let client = client_or_err(device)?;
        for _ in 0..2 {
            client
                .flush()
                .map_err(|e| Error::Backend(format!("graph flush before capture: {e:?}")))?;
        }
        client
            .start_capture()
            .map_err(|e| Error::Backend(format!("start_capture: {e:?}")))
    }

    /// Stop recording: the graph, or why the window could not be sealed.
    pub fn stop(device: &Device) -> Result<Graph> {
        if DOOM.try_update(Ordering::Relaxed, Ordering::Relaxed, |d| d.checked_sub(1)).is_ok() {
            drop(Tensor::<1>::zeros([1usize << 26], device));
        }
        let g = client_or_err(device)?
            .stop_capture()
            .map(Graph)
            .map_err(|e| Error::Backend(format!("stop_capture: {e:?}")))?;
        if FAIL_NEXT.swap(false, Ordering::Relaxed) {
            drop(g);
            return Err(Error::Backend("stop_capture: failure injected (fail_next_capture)".into()));
        }
        Ok(g)
    }
}

konyok_backend::without_cube! {
    /// Never true without a CubeCL runtime.
    pub fn is_cuda(_device: &Device) -> bool {
        false
    }
    /// Never true without a CubeCL runtime.
    pub fn is_wgpu(_device: &Device) -> bool {
        false
    }
    pub fn buffer_key<const D: usize>(_t: &Tensor<D>) -> Option<(usize, u64)> {
        None
    }
    pub fn buffer_key_int(_t: &Tensor<1, Int>) -> Option<(usize, u64)> {
        None
    }
    pub fn write_f32<const D: usize>(_t: &Tensor<D>, _v: &[f32]) -> bool {
        false
    }
    pub fn write_i32(_t: &Tensor<1, Int>, _v: &[i32]) -> bool {
        false
    }
    pub fn copy_into<const D: usize, const E: usize>(_src: &Tensor<D>, _dst: &Tensor<E>) -> bool {
        false
    }
    pub fn deep_copy<const D: usize>(_t: &Tensor<D>) -> Option<Tensor<D>> {
        None
    }
    pub fn copy_page(_src: &Tensor<4>, _from: usize, _dst: &Tensor<4>, _to: usize) -> bool {
        false
    }
    /// No CubeCL runtime: no per-thread decode scratch.
    pub fn release_thread_scratch() {}
    /// Uninhabited without a CubeCL runtime.
    #[derive(Debug)]
    pub enum Graph {}
    impl Graph {
        pub fn replay(&self) -> Result<()> {
            match *self {}
        }
    }
    pub fn prepare(_device: &Device) -> Result<()> {
        Err(Error::Unsupported("graph capture without a CubeCL runtime".into()))
    }
    pub fn start(_device: &Device) -> Result<()> {
        Err(Error::Unsupported("graph capture without a CubeCL runtime".into()))
    }
    pub fn stop(_device: &Device) -> Result<Graph> {
        Err(Error::Unsupported("graph capture without a CubeCL runtime".into()))
    }
}
