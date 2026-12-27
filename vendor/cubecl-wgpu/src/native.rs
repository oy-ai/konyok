// SPDX-License-Identifier: Apache-2.0

//! Native Metal encoding of launches (feature `native`, `NATIVE.md`; installed into cubecl-wgpu
//! by [`install`]).
//!
//! wgpu-core validates, tracks and re-encodes every dispatch, and cubecl-wgpu builds a bind
//! group and uploads an info uniform per launch, all on the single device thread a decode step
//! is bound by. With this feature on (and `CUBECL_WGPU_NATIVE` not `0`) a launch of an MSL kernel
//! skips all of that: the stream encodes it straight into a native `MTLComputeCommandEncoder`
//! of the dispatch type `Concurrent`, on the same `MTLCommandQueue` wgpu submits to.
//!
//! - **Same kernels.** The MSL text cubecl compiled is compiled a second time with exactly
//!   wgpu-hal's passthrough options (`MTLCompileOptions::new()`, descriptor pipeline, no
//!   options), so the native pipeline runs the same machine code as the wgpu one.
//! - **Same buffers.** Every buffer the storages allocate is made here
//!   (`newBufferWithLength:options:` with wgpu-hal's options) and handed to wgpu with
//!   `create_buffer_from_hal`, so wgpu still owns, copies and maps it and the stream keeps the
//!   raw `MTLBuffer` next to it. Buffers stay hazard-tracked: Metal orders the native command
//!   buffers against wgpu's copies and writes, which go to the same queue.
//! - **No bind groups, no uniforms.** Bindings are `setBuffer:offset:atIndex:` (skipped when the
//!   slot already holds the same buffer and offset), the metadata info words are
//!   `setBytes:length:atIndex:` (copied into the command buffer by the driver).
//! - **Concurrent dispatch, explicit barriers.** A dispatch waits for the ones before it (a
//!   `memoryBarrierWithScope:Buffers`) only when it reads a byte range one of them writes or
//!   writes a range one of them touches; reads and writes come from the compiled kernel's buffer
//!   IO (`BufferIOAttr`), unknown = read + write. `CUBECL_WGPU_NATIVE_SERIAL=1` encodes serially.
//! - **Ordering with wgpu.** The native command buffer is committed whenever the stream flushes,
//!   after any pending `queue.write_buffer` has been submitted and before wgpu's own encoder, so
//!   the queue order equals the launch order. Work wgpu encodes itself (a profiled or stamped
//!   launch, a graph replay, a read-back copy) flushes the native buffer first.
use crate::WgpuResource;
use crate::hooks::{self, NativeBuffer, NativeCount, NativeEncoder};
use crate::wgpu;
use cubecl_server::kernel::BufferIOAttr;
use cubecl_server::memory_management::SharedMemoryBindings;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLDispatchType, MTLLibrary, MTLPipelineOption,
    MTLResourceOptions, MTLSize,
};
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use wgpu::hal::api::Metal;

type RawBuffer = ProtocolObject<dyn MTLBuffer>;

/// Whether launches are encoded natively (feature on and `CUBECL_WGPU_NATIVE` is not `0`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CUBECL_WGPU_NATIVE").map_or(true, |v| v != "0"))
}

fn serial() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CUBECL_WGPU_NATIVE_SERIAL").is_ok_and(|v| v != "0"))
}

/// Dispatches per native command buffer before the stream commits it on its own (the GPU
/// starts on a committed buffer while the host encodes the next one).
pub(crate) fn commit_every() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CUBECL_WGPU_NATIVE_COMMIT")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(128)
    })
}

fn stats_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CUBECL_WGPU_NATIVE_STATS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// The scheduler's base group with the native encoder (`CUBECL_WGPU_NATIVE_SCHED`, 32), when the
/// ramp after a starved GPU is on (`CUBECL_WGPU_NATIVE_RAMP`, default on).
pub(crate) fn ramp_base() -> Option<usize> {
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| {
        if !enabled() || std::env::var("CUBECL_WGPU_NATIVE_RAMP").is_ok_and(|v| v == "0") {
            return None;
        }
        Some(sched_base())
    })
}

/// The scheduler group with the native encoder (`CUBECL_WGPU_NATIVE_SCHED`, default 32).
pub(crate) fn sched_base() -> usize {
    std::env::var("CUBECL_WGPU_NATIVE_SCHED")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0)
        .unwrap_or(32)
}

/// For the `n`-th launch (1-based) after a starved GPU: `Some(true)` when it ends a ramp group
/// (groups of `CUBECL_WGPU_NATIVE_RAMP_FIRST` (4) doubling below `base`: they end at 4, 12,
/// 28 launches), `Some(false)` inside one, `None` once the ramp is over.
pub(crate) fn ramp_group_end(n: usize, base: usize) -> Option<bool> {
    static FIRST: OnceLock<usize> = OnceLock::new();
    let first = *FIRST.get_or_init(|| {
        std::env::var("CUBECL_WGPU_NATIVE_RAMP_FIRST")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(4)
    });
    let mut group = first;
    let mut end = first;
    while group < base {
        if n == end {
            return Some(true);
        }
        if n < end {
            return Some(false);
        }
        group *= 2;
        end += group;
    }
    None
}

fn copy4() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CUBECL_WGPU_NATIVE_COPY4").map_or(true, |v| v != "0"))
}

/// Seconds a read-back spin-polls the last command buffer before it blocks.
fn spin_budget() -> f64 {
    static N: OnceLock<f64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CUBECL_WGPU_NATIVE_SPIN")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.0)
            * 1e-6
    })
}

/// Dispatches after which an open command buffer is committed when the GPU is idle.
pub(crate) fn commit_idle() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CUBECL_WGPU_NATIVE_COMMIT_IDLE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
    })
}

/// [`NativeBuffer`] is a non-owning pointer to the `MTLBuffer` behind a wgpu buffer; the wgpu
/// buffer keeps it alive, and a native command buffer retains every buffer it binds until it
/// completes.
trait BufferExt {
    fn raw(&self) -> &RawBuffer;
    fn key(&self) -> usize;
}

impl BufferExt for NativeBuffer {
    fn raw(&self) -> &RawBuffer {
        // SAFETY: see the trait docs; only `native_metal::create_buffer` makes native buffers.
        unsafe { self.0.cast::<RawBuffer>().as_ref() }
    }
    fn key(&self) -> usize {
        self.0.as_ptr() as usize
    }
}

/// A kernel compiled natively from the MSL cubecl generated.
#[derive(Debug)]
pub struct NativePipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    threads: MTLSize,
    /// Per buffer binding: whether the kernel may write it (`None`: unknown, all written).
    writes: Option<Arc<[bool]>>,
    /// Per buffer binding: whether the kernel may read it.
    reads: Option<Arc<[bool]>>,
}

// SAFETY: pipeline states are immutable and thread-safe.
unsafe impl Send for NativePipeline {}
unsafe impl Sync for NativePipeline {}

/// Compile `source` like wgpu-hal's MSL passthrough does. `None` (logged) when anything fails:
/// the launch then stays on wgpu.
pub(crate) fn compile(
    device: &wgpu::Device,
    source: &str,
    entry: &str,
    cube_dim: (u32, u32, u32),
    io: Option<&[BufferIOAttr]>,
) -> Option<Arc<NativePipeline>> {
    // SAFETY: plain Metal object creation on the hal device.
    let state = unsafe {
        let hal = device.as_hal::<Metal>()?;
        let dev = hal.raw_device();
        let options = MTLCompileOptions::new();
        let library = match dev
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        {
            Ok(l) => l,
            Err(e) => {
                log::warn!("native-metal: `{entry}` did not compile ({e:?}); stays on wgpu");
                return None;
            }
        };
        let function = library.newFunctionWithName(&NSString::from_str(entry))?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        match dev.newComputePipelineStateWithDescriptor_options_reflection_error(
            &descriptor,
            MTLPipelineOption::empty(),
            None,
        ) {
            Ok(s) => s,
            Err(e) => {
                log::warn!("native-metal: `{entry}` pipeline refused ({e:?}); stays on wgpu");
                return None;
            }
        }
    };
    let writes = io.map(|io| io.iter().map(|a| a.is_writable()).collect::<Arc<[bool]>>());
    let reads = io.map(|io| io.iter().map(|a| a.is_readable()).collect::<Arc<[bool]>>());
    Some(Arc::new(NativePipeline {
        state,
        threads: MTLSize {
            width: cube_dim.0 as usize,
            height: cube_dim.1 as usize,
            depth: cube_dim.2 as usize,
        },
        writes,
        reads,
    }))
}

const WRITE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void konyok_native_write(device uchar* dst [[buffer(0)]], constant uchar* src [[buffer(1)]],
                            constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { dst[i] = src[i]; }
}
"#;

/// `setBytes` limit.
const SET_BYTES_MAX: usize = 4096;

/// The largest host write encoded natively (in `SET_BYTES_MAX` chunks).
pub(crate) const MAX_INLINE_WRITE: usize = 64 * 1024;

const COPY_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void konyok_native_copy(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                           constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { dst[i] = src[i]; }
}
"#;

fn compile_write(
    dev: &ProtocolObject<dyn MTLDevice>,
) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    compile_helper(dev, WRITE_MSL, "konyok_native_write")
}

fn compile_helper(
    dev: &ProtocolObject<dyn MTLDevice>,
    src: &str,
    name: &str,
) -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    let options = MTLCompileOptions::new();
    let library = dev
        .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&options))
        .ok()?;
    let function = library.newFunctionWithName(&NSString::from_str(name))?;
    let descriptor = MTLComputePipelineDescriptor::new();
    descriptor.setComputeFunction(Some(&function));
    dev.newComputePipelineStateWithDescriptor_options_reflection_error(
        &descriptor,
        MTLPipelineOption::empty(),
        None,
    )
    .ok()
}

#[derive(Debug, Clone, Copy)]
struct Span {
    buf: usize,
    start: u64,
    end: u64,
}

impl Span {
    fn overlaps(&self, o: &Span) -> bool {
        self.buf == o.buf && self.start < o.end && o.start < self.end
    }
}

/// What the dispatches since the last barrier read and wrote.
#[derive(Debug, Default)]
struct Hazards {
    reads: Vec<Span>,
    writes: Vec<Span>,
}

impl Hazards {
    const MAX: usize = 256;

    fn conflicts(&self, reads: &[Span], writes: &[Span]) -> bool {
        writes.iter().any(|w| {
            self.writes
                .iter()
                .chain(self.reads.iter())
                .any(|o| o.overlaps(w))
        }) || reads
            .iter()
            .any(|r| self.writes.iter().any(|o| o.overlaps(r)))
    }

    fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }
}

/// A committed native command buffer and what must outlive it.
#[derive(Debug)]
struct InFlight {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    _pins: SharedMemoryBindings,
    /// Host time of the commit (s, the `GPUStartTime` clock) and dispatches, for the trace.
    commit_t: f64,
    /// Host time the command buffer was opened (first dispatch encoded), for the trace.
    open_t: f64,
    dispatches: usize,
}

/// `CUBECL_WGPU_NATIVE_TRACE=<file>`: one CSV line per completed native command buffer
/// (`commit_s,gpu_start_s,gpu_end_s,dispatches`, host-uptime clock).
static TRACE: std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>> =
    std::sync::Mutex::new(None);

fn trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let Ok(path) = std::env::var("CUBECL_WGPU_NATIVE_TRACE") else {
            return false;
        };
        let Ok(f) = std::fs::File::create(path) else {
            return false;
        };
        *TRACE.lock().unwrap() = Some(std::io::BufWriter::new(f));
        true
    })
}

/// A free-form trace line (`tag,t...`), when the trace is on.
pub(crate) fn trace_event(tag: &str, ts: &[f64]) {
    if !trace_on() {
        return;
    }
    use std::io::Write;
    if let Some(w) = TRACE.lock().unwrap().as_mut() {
        let _ = write!(w, "{tag}");
        for t in ts {
            let _ = write!(w, ",{t:.7}");
        }
        let _ = writeln!(w);
    }
}

pub(crate) fn trace_enabled() -> bool {
    trace_on()
}

pub(crate) fn uptime() -> f64 {
    objc2_foundation::NSProcessInfo::processInfo().systemUptime()
}

fn trace(f: &InFlight) {
    if !trace_on() {
        return;
    }
    use std::io::Write;
    if let Some(w) = TRACE.lock().unwrap().as_mut() {
        let _ = writeln!(
            w,
            "{:.7},{:.7},{:.7},{},{:.7}",
            f.commit_t,
            f.cb.GPUStartTime(),
            f.cb.GPUEndTime(),
            f.dispatches,
            f.open_t
        );
        let _ = w.flush();
    }
}

/// Counters, for the report (`take_stats`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NativeStats {
    pub dispatches: u64,
    pub barriers: u64,
    pub commits: u64,
    pub fallbacks: u64,
    /// GPU time of the completed native command buffers (union of their GPU intervals), s.
    pub gpu_busy_s: f64,
    /// From the first completed command buffer's GPU start to the last one's GPU end, s.
    pub gpu_span_s: f64,
}

static STATS: std::sync::Mutex<NativeStats> = std::sync::Mutex::new(NativeStats {
    dispatches: 0,
    barriers: 0,
    commits: 0,
    fallbacks: 0,
    gpu_busy_s: 0.0,
    gpu_span_s: 0.0,
});

static CAUSES: std::sync::Mutex<(u64, u64, u64)> = std::sync::Mutex::new((0, 0, 0));

/// GPU interval bookkeeping across streams: (first start, last end).
static GPU_EDGES: std::sync::Mutex<(f64, f64)> = std::sync::Mutex::new((0.0, 0.0));

/// GPU seconds per dispatch (EWMA over completed command buffers, f64 bits): the command-buffer
/// time bound ([`crate::fair`]).
static PER_DISPATCH_S: AtomicU64 = AtomicU64::new(0);

fn per_dispatch_s() -> f64 {
    f64::from_bits(PER_DISPATCH_S.load(Ordering::Relaxed))
}

/// Dispatches the open command buffer may hold before it is committed: `commit_every`, fewer
/// when the measured GPU time per dispatch says the buffer would run longer than `cb_ms`.
fn dispatch_limit() -> usize {
    let cfg = crate::fair::get();
    crate::fair::dispatch_limit(
        cfg.cb_ms,
        per_dispatch_s(),
        commit_idle().max(4),
        commit_every(),
    )
}

/// Every committed native command buffer of the process (all streams), for the process-wide
/// in-flight cap.
struct Committed(Retained<ProtocolObject<dyn MTLCommandBuffer>>);
// SAFETY: a Metal command buffer may be waited on and queried from any thread.
unsafe impl Send for Committed {}
static COMMITTED: std::sync::Mutex<VecDeque<Committed>> = std::sync::Mutex::new(VecDeque::new());

fn done(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> bool {
    matches!(
        cb.status(),
        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
    )
}

/// Register a committed buffer and wait for the oldest of the process's buffers while more than
/// `max_inflight` are queued (never holding the lock while waiting).
fn bound_process_inflight(cb: &Retained<ProtocolObject<dyn MTLCommandBuffer>>, max: usize) {
    let mut q = COMMITTED.lock().unwrap();
    // release the completed ones at the front (usually one status check): a completed buffer
    // held here would keep the buffers it used alive
    while q.front().is_some_and(|c| done(&c.0)) {
        q.pop_front();
    }
    q.push_back(Committed(cb.clone()));
    if q.len() <= max.max(1) {
        return;
    }
    // over the cap: drop every completed one, then wait for the oldest
    q.retain(|c| !done(&c.0));
    while q.len() > max.max(1) {
        let Some(oldest) = q.pop_front() else { break };
        drop(q);
        oldest.0.waitUntilCompleted();
        q = COMMITTED.lock().unwrap();
        q.retain(|c| !done(&c.0));
    }
}

/// Books a finished command buffer; why it failed, if the GPU gave up on it: then what its
/// dispatches should have written is not there.
fn account(f: &InFlight) -> Option<String> {
    trace(f);
    let failure = failure_of(&f.cb);
    book_times(f);
    failure
}

static FAIL_NEXT: AtomicBool = AtomicBool::new(false);

/// Tests: the next command buffer of this process that ends counts as failed.
pub fn fail_next_buffer() {
    FAIL_NEXT.store(true, Ordering::Release);
}

fn failure_of(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Option<String> {
    if FAIL_NEXT.swap(false, Ordering::AcqRel) {
        return Some("a test asked for it".into());
    }
    if cb.status() != MTLCommandBufferStatus::Error {
        return None;
    }
    let reason = cb.error().map_or_else(
        || "no reason given".to_string(),
        |error| format!("code {}, {}", error.code(), error.localizedDescription()),
    );
    let reason = format!("{:?}: {reason}", cb.status());
    log::error!("native-metal: a command buffer failed, {reason}");
    Some(reason)
}

fn book_times(f: &InFlight) {
    let cb = &f.cb;
    let (start, end) = (cb.GPUStartTime(), cb.GPUEndTime());
    if start <= 0.0 || end <= start {
        return;
    }
    let dt = end - start;
    if f.dispatches > 0 {
        let per = dt / f.dispatches as f64;
        let old = per_dispatch_s();
        let new = if old > 0.0 {
            0.75 * old + 0.25 * per
        } else {
            per
        };
        PER_DISPATCH_S.store(new.to_bits(), Ordering::Relaxed);
    }
    let mut edges = GPU_EDGES.lock().unwrap();
    let mut s = STATS.lock().unwrap();
    if edges.0 == 0.0 {
        edges.0 = start;
    }
    s.gpu_busy_s += end - start.max(edges.1).min(end);
    edges.1 = edges.1.max(end);
    s.gpu_span_s = edges.1 - edges.0;
}

/// The native counters since the last call (all streams).
pub fn take_stats() -> NativeStats {
    core::mem::take(&mut *STATS.lock().unwrap())
}

pub(crate) fn count_fallback() {
    STATS.lock().unwrap().fallbacks += 1;
}

/// The native encoding state of one stream.
pub(crate) struct NativeStream {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// `konyok_native_write`: small host writes as a dispatch with the bytes inline.
    write: Option<NativePipeline>,
    /// `konyok_native_copy` (read-backs) and the shared staging buffers it copies into.
    copy: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    staging: Vec<Retained<RawBuffer>>,
    cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    open_t: f64,
    enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    last_pipeline: usize,
    bound: Vec<(usize, u64)>,
    hazards: Hazards,
    inflight: VecDeque<InFlight>,
    /// Why the first failed command buffer of this stream failed, until [`Self::take_failure`].
    failure: Option<String>,
    serial: bool,
    /// Dispatches in the open command buffer.
    pub(crate) pending: usize,
    stats: NativeStats,
    scratch_reads: Vec<Span>,
    scratch_writes: Vec<Span>,
    /// Stats only: the kernel being encoded, and the writer of each span in `hazards.writes`.
    pub(crate) cur_name: &'static str,
    writer_names: Vec<&'static str>,
}

/// Stats only: barriers by (cause, writer kernel, this kernel).
static PAIRS: std::sync::Mutex<
    Option<std::collections::HashMap<(&'static str, &'static str, &'static str), u64>>,
> = std::sync::Mutex::new(None);

fn note_pair(cause: &'static str, prev: &'static str, cur: &'static str) {
    let mut m = PAIRS.lock().unwrap();
    *m.get_or_insert_with(Default::default)
        .entry((cause, prev, cur))
        .or_insert(0) += 1;
}

fn print_pairs() {
    let m = PAIRS.lock().unwrap();
    let Some(m) = m.as_ref() else { return };
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    for ((c, p, k), n) in v.iter().take(40) {
        eprintln!("native-metal barrier {c:4} {n:8} {p} -> {k}");
    }
}

impl core::fmt::Debug for NativeStream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NativeStream")
            .field("pending", &self.pending)
            .field("inflight", &self.inflight.len())
            .finish()
    }
}

// SAFETY: the stream is used by one thread at a time (the device server); Metal command queues,
// buffers and encoders may be handed between threads when not used concurrently.
unsafe impl Send for NativeStream {}

impl NativeStream {
    /// The native state for a stream on `queue`, or `None` when the queue is not Metal.
    pub(crate) fn new(queue: &wgpu::Queue) -> Option<Self> {
        if !enabled() || crate::stamps::enabled() {
            return None;
        }
        // SAFETY: the raw queue is retained; wgpu keeps using it from its own side.
        let raw: Retained<ProtocolObject<dyn MTLCommandQueue>> = unsafe {
            let hal = queue.as_hal::<Metal>()?;
            Retained::from(hal.as_raw())
        };
        let write = compile_write(&raw.device()).map(|state| NativePipeline {
            state,
            threads: MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
            writes: Some(Arc::from([true, false])),
            reads: Some(Arc::from([false, true])),
        });
        let copy = compile_helper(&raw.device(), COPY_MSL, "konyok_native_copy");
        Some(Self {
            queue: raw,
            write,
            copy,
            staging: Vec::new(),
            cb: None,
            open_t: 0.0,
            enc: None,
            last_pipeline: 0,
            bound: Vec::new(),
            hazards: Hazards::default(),
            inflight: VecDeque::new(),
            failure: None,
            serial: serial(),
            pending: 0,
            stats: NativeStats::default(),
            scratch_reads: Vec::new(),
            scratch_writes: Vec::new(),
            cur_name: "",
            writer_names: Vec::new(),
        })
    }

    fn encoder(&mut self) -> &ProtocolObject<dyn MTLComputeCommandEncoder> {
        if self.enc.is_none() {
            let cb = self
                .queue
                .commandBuffer()
                .expect("native-metal: no command buffer");
            let ty = if self.serial {
                MTLDispatchType::Serial
            } else {
                MTLDispatchType::Concurrent
            };
            let enc = cb
                .computeCommandEncoderWithDispatchType(ty)
                .expect("native-metal: no compute encoder");
            self.cb = Some(cb);
            self.enc = Some(enc);
            self.open_t = if trace_on() { uptime() } else { 0.0 };
            self.last_pipeline = 0;
            self.bound.clear();
            self.hazards.clear();
            self.writer_names.clear();
        }
        self.enc.as_deref().unwrap()
    }

    /// Whether every resource of a launch has a native buffer.
    pub(crate) fn bindable(resources: &[WgpuResource]) -> bool {
        resources.iter().all(|r| r.native.is_some())
    }

    /// Encode one dispatch. `resources` are the kernel's buffers in binding order (every one
    /// [`bindable`](Self::bindable)), `info` its metadata words (bound after them).
    pub(crate) fn dispatch(
        &mut self,
        pipeline: &NativePipeline,
        resources: &[WgpuResource],
        info: &[u64],
        count: NativeCount,
    ) {
        // The spans this dispatch reads and writes.
        let mut reads = core::mem::take(&mut self.scratch_reads);
        let mut writes = core::mem::take(&mut self.scratch_writes);
        reads.clear();
        writes.clear();
        if !self.serial {
            for (i, r) in resources.iter().enumerate() {
                let span = Span {
                    buf: r.native.unwrap().key(),
                    start: r.offset,
                    end: r.offset + r.size.max(1),
                };
                let w = pipeline
                    .writes
                    .as_ref()
                    .map_or(true, |w| w.get(i).copied().unwrap_or(true));
                let rd = pipeline
                    .reads
                    .as_ref()
                    .map_or(true, |r| r.get(i).copied().unwrap_or(true));
                if w {
                    writes.push(span);
                }
                if rd || !w {
                    reads.push(span);
                }
            }
            if let NativeCount::Indirect(buf, off) = &count {
                reads.push(Span {
                    buf: buf.key(),
                    start: *off,
                    end: off + 12,
                });
            }
        }

        let serial = self.serial;
        let enc_ptr: *const ProtocolObject<dyn MTLComputeCommandEncoder> = self.encoder();
        // SAFETY: the encoder lives in `self.enc` for the rest of this call.
        let enc = unsafe { &*enc_ptr };

        if !serial {
            let full = self.hazards.reads.len() + self.hazards.writes.len() > Hazards::MAX;
            if stats_every() > 0 {
                let raw = reads
                    .iter()
                    .any(|r| self.hazards.writes.iter().any(|o| o.overlaps(r)));
                let waw = writes
                    .iter()
                    .any(|w| self.hazards.writes.iter().any(|o| o.overlaps(w)));
                let war = writes
                    .iter()
                    .any(|w| self.hazards.reads.iter().any(|o| o.overlaps(w)));
                let mut c = CAUSES.lock().unwrap();
                if raw {
                    c.0 += 1
                } else if waw {
                    c.1 += 1
                } else if war {
                    c.2 += 1
                }
                let who = |spans: &[Span]| {
                    self.hazards
                        .writes
                        .iter()
                        .position(|o| spans.iter().any(|x| o.overlaps(x)))
                        .and_then(|i| self.writer_names.get(i).copied())
                        .unwrap_or("?")
                };
                if raw {
                    note_pair("raw", who(&reads), self.cur_name);
                } else if waw {
                    note_pair("waw", who(&writes), self.cur_name);
                } else if war {
                    note_pair("war", "(reader)", self.cur_name);
                }
            }
            if full || self.hazards.conflicts(&reads, &writes) {
                enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                self.hazards.clear();
                self.writer_names.clear();
                self.stats.barriers += 1;
            }
            self.hazards.reads.extend_from_slice(&reads);
            self.hazards.writes.extend_from_slice(&writes);
            if stats_every() > 0 {
                self.writer_names
                    .truncate(self.hazards.writes.len() - writes.len());
                self.writer_names
                    .extend(core::iter::repeat_n(self.cur_name, writes.len()));
            }
        }
        self.scratch_reads = reads;
        self.scratch_writes = writes;

        let key = Retained::as_ptr(&pipeline.state) as *const u8 as usize;
        if self.last_pipeline != key {
            enc.setComputePipelineState(&pipeline.state);
            self.last_pipeline = key;
        }
        let slots = resources.len() + usize::from(!info.is_empty());
        if self.bound.len() < slots {
            self.bound.resize(slots, (0, u64::MAX));
        }
        for (i, r) in resources.iter().enumerate() {
            let buf = r.native.unwrap();
            let want = (buf.key(), r.offset);
            if self.bound[i] != want {
                // SAFETY: the buffer is alive (see `NativeBuffer`); the command buffer retains it.
                unsafe {
                    if self.bound[i].0 == want.0 {
                        enc.setBufferOffset_atIndex(r.offset as usize, i);
                    } else {
                        enc.setBuffer_offset_atIndex(Some(buf.raw()), r.offset as usize, i);
                    }
                }
                self.bound[i] = want;
            }
        }
        if !info.is_empty() {
            let i = resources.len();
            let bytes = core::mem::size_of_val(info);
            // SAFETY: the driver copies `bytes` bytes out of `info` before returning.
            unsafe {
                enc.setBytes_length_atIndex(
                    NonNull::new_unchecked(info.as_ptr() as *mut core::ffi::c_void),
                    bytes,
                    i,
                );
            }
            // setBytes replaces whatever buffer the slot held.
            self.bound[i] = (0, u64::MAX);
        }
        match count {
            NativeCount::Static(x, y, z) => enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: x as usize,
                    height: y as usize,
                    depth: z as usize,
                },
                pipeline.threads,
            ),
            // SAFETY: the indirect buffer is alive and holds three u32.
            NativeCount::Indirect(buf, off) => unsafe {
                enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    buf.raw(),
                    off as usize,
                    pipeline.threads,
                )
            },
        }
        self.pending += 1;
        self.stats.dispatches += 1;
    }

    /// Encode a host write of `data` (at most [`MAX_INLINE_WRITE`] bytes) into `dst` as a
    /// dispatch, in stream order with the launches around it. `false` when it cannot be.
    pub(crate) fn write(&mut self, dst: &WgpuResource, data: &[u8]) -> bool {
        if data.is_empty() || data.len() > MAX_INLINE_WRITE || dst.native.is_none() {
            return false;
        }
        let Some(write) = self.write.take() else {
            return false;
        };
        // One dispatch per 4 KiB chunk (the setBytes limit): the chunk is the source (slot 1),
        // its length slot 2.
        for (i, chunk) in data.chunks(SET_BYTES_MAX).enumerate() {
            let mut dst_res = dst.clone();
            dst_res.offset += (i * SET_BYTES_MAX) as u64;
            dst_res.size = chunk.len() as u64;
            self.dispatch_raw(&write, &dst_res, chunk, chunk.len() as u32);
        }
        self.write = Some(write);
        true
    }

    /// Whether read-backs can be native.
    pub(crate) fn can_read(&self) -> bool {
        self.copy.is_some()
    }

    /// Copy `len` bytes (a multiple of 4) of `src` into staging buffer `slot` (grown as needed),
    /// in stream order. The bytes are there once the command buffer completed: [`commit`] and
    /// [`wait`], then [`staged`].
    pub(crate) fn copy_out(&mut self, slot: usize, src: &WgpuResource, len: u64) {
        let copy = self.copy.clone().unwrap();
        while self.staging.len() <= slot {
            self.staging.push(self.new_staging(len));
        }
        if (self.staging[slot].length() as u64) < len {
            self.staging[slot] = self.new_staging(len);
        }
        let staging = self.staging[slot].clone();
        let src_buf = src.native.unwrap();
        let read = Span {
            buf: src_buf.key(),
            start: src.offset,
            end: src.offset + len.max(1),
        };
        let write = Span {
            buf: Retained::as_ptr(&staging) as *const u8 as usize,
            start: 0,
            end: len.max(1),
        };
        let enc_ptr: *const ProtocolObject<dyn MTLComputeCommandEncoder> = self.encoder();
        // SAFETY: the encoder lives in `self.enc` for the rest of this call.
        let enc = unsafe { &*enc_ptr };
        if !self.serial {
            if self.hazards.conflicts(&[read], &[write]) {
                enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                self.hazards.clear();
                self.stats.barriers += 1;
            }
            self.hazards.reads.push(read);
            self.hazards.writes.push(write);
        }
        let key = Retained::as_ptr(&copy) as *const u8 as usize;
        if self.last_pipeline != key {
            enc.setComputePipelineState(&copy);
            self.last_pipeline = key;
        }
        if self.bound.len() < 3 {
            self.bound.resize(3, (0, u64::MAX));
        }
        let n = (len / 4) as u32;
        // SAFETY: both buffers are alive and retained by the command buffer; setBytes copies.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(src_buf.raw()), src.offset as usize, 0);
            enc.setBuffer_offset_atIndex(Some(&staging), 0, 1);
            enc.setBytes_length_atIndex(
                NonNull::new_unchecked(&n as *const u32 as *mut core::ffi::c_void),
                4,
                2,
            );
        }
        self.bound[0] = (src_buf.key(), src.offset);
        self.bound[1] = (write.buf, 0);
        self.bound[2] = (0, u64::MAX);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (n as usize).div_ceil(256),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        self.pending += 1;
        self.stats.dispatches += 1;
    }

    fn new_staging(&self, len: u64) -> Retained<RawBuffer> {
        self.queue
            .device()
            .newBufferWithLength_options(
                (len.max(4) as usize).next_multiple_of(16384),
                MTLResourceOptions::StorageModeShared,
            )
            .expect("native-metal: no staging buffer")
    }

    /// The first `len` bytes of staging buffer `slot` (after [`wait`]). A length that is a
    /// multiple of 4 comes back as a `u32` allocation, so a 4-byte element type (the f32
    /// logits) leaves `Bytes` without a second copy.
    pub(crate) fn staged(&self, slot: usize, len: usize) -> cubecl_common::bytes::Bytes {
        let buf = &self.staging[slot];
        // SAFETY: a shared buffer of at least `len` bytes, written by a completed command buffer.
        unsafe {
            let ptr = buf.contents().as_ptr() as *const u8;
            if len % 4 == 0 && copy4() {
                let mut v = Vec::<u32>::with_capacity(len / 4);
                core::ptr::copy_nonoverlapping(ptr, v.as_mut_ptr() as *mut u8, len);
                v.set_len(len / 4);
                cubecl_common::bytes::Bytes::from_elems(v)
            } else {
                cubecl_common::bytes::Bytes::from_bytes_vec(
                    core::slice::from_raw_parts(ptr, len).to_vec(),
                )
            }
        }
    }

    fn dispatch_raw(&mut self, pipeline: &NativePipeline, dst: &WgpuResource, data: &[u8], n: u32) {
        let span = Span {
            buf: dst.native.unwrap().key(),
            start: dst.offset,
            end: dst.offset + dst.size.max(1),
        };
        let serial = self.serial;
        let enc_ptr: *const ProtocolObject<dyn MTLComputeCommandEncoder> = self.encoder();
        // SAFETY: the encoder lives in `self.enc` for the rest of this call.
        let enc = unsafe { &*enc_ptr };
        if !serial {
            let full = self.hazards.reads.len() + self.hazards.writes.len() > Hazards::MAX;
            if full || self.hazards.conflicts(&[], &[span]) {
                enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                self.hazards.clear();
                self.stats.barriers += 1;
            }
            self.hazards.writes.push(span);
        }
        let key = Retained::as_ptr(&pipeline.state) as *const u8 as usize;
        if self.last_pipeline != key {
            enc.setComputePipelineState(&pipeline.state);
            self.last_pipeline = key;
        }
        if self.bound.len() < 3 {
            self.bound.resize(3, (0, u64::MAX));
        }
        let buf = dst.native.unwrap();
        // SAFETY: as in `dispatch`; setBytes copies.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(buf.raw()), dst.offset as usize, 0);
            enc.setBytes_length_atIndex(
                NonNull::new_unchecked(data.as_ptr() as *mut core::ffi::c_void),
                data.len(),
                1,
            );
            enc.setBytes_length_atIndex(
                NonNull::new_unchecked(&n as *const u32 as *mut core::ffi::c_void),
                4,
                2,
            );
        }
        self.bound[0] = (buf.key(), dst.offset);
        self.bound[1] = (0, u64::MAX);
        self.bound[2] = (0, u64::MAX);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (n as usize).div_ceil(64),
                height: 1,
                depth: 1,
            },
            pipeline.threads,
        );
        self.pending += 1;
        self.stats.dispatches += 1;
    }

    /// Whether a command buffer is open.
    pub(crate) fn is_open(&self) -> bool {
        self.cb.is_some()
    }

    /// End and commit the open command buffer (if any), keeping `pins` alive until it completes.
    pub(crate) fn commit(&mut self, pins: SharedMemoryBindings) {
        let Some(cb) = self.cb.take() else {
            return;
        };
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let fair = crate::fair::get();
        // polite: every ~2 x cb_ms, let the GPU drain and stay idle for `gap` x that time (at
        // most 5 ms), so it is busy at most ~1 / (1 + gap) of the time
        if let Some(busy) = polite_due() {
            self.wait();
            polite_sleep(busy);
        }
        let dispatches = self.pending;
        let commit_t = if trace_on() { uptime() } else { 0.0 };
        cb.commit();
        bound_process_inflight(&cb, fair.max_inflight);
        self.pending = 0;
        self.stats.commits += 1;
        self.inflight.push_back(InFlight {
            cb,
            _pins: pins,
            commit_t,
            open_t: self.open_t,
            dispatches,
        });
        self.reap();
        // Bound the queue: wait for the oldest when too many are in flight.
        while self.inflight.len() > 16 {
            let first = self.inflight.pop_front().unwrap();
            first.cb.waitUntilCompleted();
            self.finish(&first);
        }
        let mut s = STATS.lock().unwrap();
        s.dispatches += self.stats.dispatches;
        s.barriers += self.stats.barriers;
        s.commits += self.stats.commits;
        self.stats = NativeStats::default();
        if stats_every() > 0 && s.commits % stats_every() == 0 {
            eprintln!(
                "native-metal: {:?} causes(raw, waw-only, war-only) {:?}",
                *s,
                *CAUSES.lock().unwrap()
            );
            print_pairs();
        }
    }

    /// Release the command buffers that completed.
    pub(crate) fn reap(&mut self) {
        while let Some(f) = self.inflight.front() {
            match f.cb.status() {
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error => {
                    let f = self.inflight.pop_front().unwrap();
                    self.finish(&f);
                }
                _ => break,
            }
        }
    }

    /// Whether every committed native command buffer completed (the GPU waits for us).
    pub(crate) fn gpu_idle(&mut self) -> bool {
        self.reap();
        self.inflight.is_empty()
    }

    /// Whether nothing native is open or running.
    pub(crate) fn idle(&mut self) -> bool {
        self.reap();
        self.cb.is_none() && self.inflight.is_empty()
    }

    /// Block until every committed native command buffer completed. The last one is
    /// spin-polled for `CUBECL_WGPU_NATIVE_SPIN` us (default 0: `waitUntilCompleted`; polling
    /// the status measured no faster, the status flips on the same completion path).
    pub(crate) fn wait(&mut self) {
        let budget = spin_budget();
        while let Some(f) = self.inflight.pop_front() {
            if self.inflight.is_empty() && budget > 0.0 {
                let t0 = std::time::Instant::now();
                loop {
                    match f.cb.status() {
                        MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error => break,
                        _ => {}
                    }
                    if t0.elapsed().as_secs_f64() > budget {
                        f.cb.waitUntilCompleted();
                        break;
                    }
                    std::hint::spin_loop();
                }
            } else {
                f.cb.waitUntilCompleted();
            }
            self.finish(&f);
        }
    }

    fn finish(&mut self, f: &InFlight) {
        if let Some(reason) = account(f) {
            self.failure.get_or_insert(reason);
        }
    }

    /// Why a command buffer that finished since the last call failed, if one did.
    pub(crate) fn take_failure(&mut self) -> Option<String> {
        self.failure.take()
    }
}

/// This process's Metal working set on the system default device:
/// `(recommendedMaxWorkingSetSize, currentAllocatedSize)` in bytes (the memory guard's GPU
/// check, docs/memory-guard.md).
pub fn working_set() -> Option<(u64, u64)> {
    struct Dev(Retained<ProtocolObject<dyn MTLDevice>>);
    // SAFETY: MTLDevice is thread-safe; it is only queried here.
    unsafe impl Send for Dev {}
    // SAFETY: as above (immutable queries).
    unsafe impl Sync for Dev {}
    static DEV: OnceLock<Option<Dev>> = OnceLock::new();
    let d = DEV
        .get_or_init(|| objc2_metal::MTLCreateSystemDefaultDevice().map(Dev))
        .as_ref()?;
    Some((
        d.0.recommendedMaxWorkingSetSize(),
        d.0.currentAllocatedSize() as u64,
    ))
}

/// Install the native encoder into the [`hooks`] when it is on ([`enabled`]); first call wins.
pub fn install() {
    if enabled() {
        hooks::set_native_encoder(Box::new(Encoder));
    }
}

/// The encoder cubecl-wgpu calls ([`install`]).
struct Encoder;

impl NativeEncoder for Encoder {
    fn create_buffer(
        &self,
        device: &wgpu::Device,
        desc: &wgpu::BufferDescriptor<'_>,
    ) -> Option<(wgpu::Buffer, NativeBuffer)> {
        crate::native_metal::create_buffer(device, desc)
    }
    fn compile(
        &self,
        device: &wgpu::Device,
        source: &str,
        entry: &str,
        cube_dim: (u32, u32, u32),
        io: Option<&[BufferIOAttr]>,
    ) -> Option<hooks::NativePipeline> {
        compile(device, source, entry, cube_dim, io).map(|p| p as hooks::NativePipeline)
    }
    fn new_stream(&self, queue: &wgpu::Queue) -> Option<Box<dyn hooks::NativeStream>> {
        NativeStream::new(queue).map(|s| Box::new(s) as Box<dyn hooks::NativeStream>)
    }
    fn sched_tasks(&self) -> usize {
        sched_base()
    }
    fn ramp_base(&self) -> Option<usize> {
        ramp_base()
    }
    fn ramp_group_end(&self, n: usize, base: usize) -> Option<bool> {
        ramp_group_end(n, base)
    }
    fn max_inline_write(&self) -> usize {
        MAX_INLINE_WRITE
    }
    fn count_fallback(&self) {
        count_fallback();
    }
    fn trace_now(&self) -> Option<f64> {
        trace_enabled().then(uptime)
    }
    fn trace(&self, tag: &str, ts: &[f64]) {
        trace_event(tag, ts);
    }
    fn after_wgpu_submit(&self, device: &wgpu::Device, index: &wgpu::SubmissionIndex) {
        wgpu_polite_pause(device, index);
    }
}

/// Polite mode (`crate::fair`): one wall clock for the whole process, so the native and the wgpu
/// paths share one duty cycle. Returns the time since the last pause when another one is due
/// (every ~2 x `cb_ms`), and restarts the clock.
fn polite_due() -> Option<f64> {
    let fair = crate::fair::get();
    if !fair.polite || fair.gap <= 0.0 {
        return None;
    }
    static SINCE: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let mut s = SINCE.lock().unwrap();
    let t0 = *s.get_or_insert_with(std::time::Instant::now);
    let busy = t0.elapsed().as_secs_f64();
    if busy * 1e3 < 2.0 * fair.cb_ms.max(1.0) {
        return None;
    }
    *s = None;
    Some(busy)
}

fn polite_sleep(busy: f64) {
    let gap = (busy * crate::fair::get().gap).min(5e-3);
    std::thread::sleep(std::time::Duration::from_secs_f64(gap));
}

/// Polite mode on the wgpu path (prefill GEMMs, attention, every kernel the native encoder does
/// not take): when a pause is due, wait for the last submission and pause.
fn wgpu_polite_pause(device: &wgpu::Device, index: &wgpu::SubmissionIndex) {
    let Some(busy) = polite_due() else { return };
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: Some(index.clone()),
        timeout: None,
    });
    polite_sleep(busy);
}

impl hooks::NativeStream for NativeStream {
    fn set_kernel(&mut self, name: &'static str) {
        self.cur_name = name;
    }
    fn bindable(&self, resources: &[WgpuResource]) -> bool {
        NativeStream::bindable(resources)
    }
    fn dispatch(
        &mut self,
        pipeline: &(dyn core::any::Any + Send + Sync),
        resources: &[WgpuResource],
        info: &[u64],
        count: NativeCount,
    ) -> bool {
        // Every native pipeline cubecl-wgpu holds was made by `Encoder::compile`.
        if let Some(pipeline) = pipeline.downcast_ref::<NativePipeline>() {
            NativeStream::dispatch(self, pipeline, resources, info, count);
        }
        // Commit every `commit_every` dispatches, and early while the GPU has nothing of ours
        // to run (the start of a step, after a read-back): it starts on the first few
        // dispatches instead of waiting for a full buffer.
        // The commit count is bounded by the measured GPU time too (`crate::fair`: a buffer
        // of ~`cb_ms`), so the OS reaches a command-buffer boundary regularly in long prefills.
        self.pending >= dispatch_limit() || (self.pending >= commit_idle() && self.gpu_idle())
    }
    fn write(&mut self, dst: &WgpuResource, data: &[u8]) -> bool {
        NativeStream::write(self, dst, data)
    }
    fn can_read(&self) -> bool {
        NativeStream::can_read(self)
    }
    fn copy_out(&mut self, slot: usize, src: &WgpuResource, len: u64) {
        NativeStream::copy_out(self, slot, src, len);
    }
    fn staged(&self, slot: usize, len: usize) -> cubecl_common::bytes::Bytes {
        NativeStream::staged(self, slot, len)
    }
    fn is_open(&self) -> bool {
        NativeStream::is_open(self)
    }
    fn commit(&mut self, pins: SharedMemoryBindings) {
        NativeStream::commit(self, pins);
    }
    fn take_failure(&mut self) -> Option<String> {
        NativeStream::take_failure(self)
    }
    fn gpu_idle(&mut self) -> bool {
        NativeStream::gpu_idle(self)
    }
    fn idle(&mut self) -> bool {
        NativeStream::idle(self)
    }
    fn wait(&mut self) {
        NativeStream::wait(self);
    }
}
