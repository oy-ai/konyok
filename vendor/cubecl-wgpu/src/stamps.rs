// SPDX-License-Identifier: Apache-2.0

//! Per-dispatch GPU timestamps without a sync per launch ("stamps"; konyok patch, see
//! `STAMPS.md` at the crate root; installed into cubecl-wgpu by [`install`]).
//!
//! CubeCL's own launch timing (`LaunchObserver` + `TimingRequest`) opens a profiling window per
//! launch, and on Metal every window first drains the queue and resolves after completion: each
//! measured launch costs a host round trip, so a measured decode runs several times slower than
//! the real one and its kernels are timed in an idle, cold GPU.
//!
//! Stamps measure the ordinary launch stream instead. With [`set_enabled`] on, every dispatch is
//! bracketed by two device timestamps written into a ring of query sets the stream owns:
//!
//! * where the device can write timestamps between dispatches of one compute pass
//!   (`TIMESTAMP_QUERY_INSIDE_PASSES`) the pass is kept and `write_timestamp` brackets the
//!   dispatch;
//! * otherwise (Metal on Apple GPUs: counters are sampled only at *stage boundaries*) the
//!   dispatch gets a compute pass of its own whose begin/end are sampled
//!   (`ComputePassTimestampWrites`), i.e. one `MTLComputeCommandEncoder` per dispatch.
//!
//! Nothing waits on the host while stamping: a full query set is resolved only when the ring
//! comes back to it, after the submission that last wrote it has retired (Metal writes the
//! samples when the encoder retires), which `SETS - 1` sets of later work have long covered.
//! [`request_collect`] + a device sync resolves the rest and publishes every record for
//! [`take`].
//!
//! The records carry absolute device timestamps (ns), so a reader gets both each kernel's own
//! duration *and* the gaps between kernels (device idle: host-bound launch, submission, sync).

use crate::hooks::{StampHooks, StampSlot, StampStream};
use crate::wgpu;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// One stamped dispatch: the kernel's name and its device begin/end, in nanoseconds of the
/// device clock (raw ticks times the queue's timestamp period).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Record {
    /// `CubeKernel::name()` of the launch.
    pub kernel: &'static str,
    /// Device time the dispatch's pass (or the timestamp before the dispatch) was sampled.
    pub start_ns: f64,
    /// Device time the dispatch's pass ended (or the timestamp after the dispatch).
    pub end_ns: f64,
    /// Order of the dispatch on its stream (counts every stamped dispatch since enabling).
    pub seq: u64,
}

/// One command-buffer submission of a stamping stream: the host time it was handed to the queue
/// and how many stamped dispatches the stream had encoded by then (dispatches `seq < self.seq`
/// are on it or on an earlier submission).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Submit {
    /// [`host_now_ns`] right after `Queue::submit` returned.
    pub host_ns: f64,
    /// Stamped dispatches encoded on the stream before this submission.
    pub seq: u64,
}

/// What [`take`] hands back.
#[derive(Debug, Clone, Default)]
pub struct Taken {
    pub records: Vec<Record>,
    pub submits: Vec<Submit>,
    pub counters: Counters,
}

/// The host clock the submissions are stamped with, in ns. On macOS this is
/// `mach_absolute_time` (the clock Metal's GPU timestamps on Apple GPUs are kept in, so a
/// record and a submission compare directly); elsewhere a monotonic clock of the process.
pub fn host_now_ns() -> f64 {
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct Timebase {
            numer: u32,
            denom: u32,
        }
        unsafe extern "C" {
            fn mach_absolute_time() -> u64;
            fn mach_timebase_info(info: *mut Timebase) -> i32;
        }
        static RATIO: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        let ratio = *RATIO.get_or_init(|| {
            let mut tb = Timebase { numer: 1, denom: 1 };
            // SAFETY: a plain out-parameter call into libSystem.
            unsafe { mach_timebase_info(&mut tb) };
            f64::from(tb.numer) / f64::from(tb.denom.max(1))
        });
        // SAFETY: no arguments, no state.
        unsafe { mach_absolute_time() as f64 * ratio }
    }
    #[cfg(not(target_os = "macos"))]
    {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as f64
    }
}

/// What the streams saw besides the records.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    /// Dispatches launched while enabled that carry no stamp (a CubeCL profiling window was open
    /// on the stream, the device has no timestamp queries, or the query-set budget was spent).
    pub unstamped: u64,
    /// Whether the stamps were written inside passes (`true`) or by one pass per dispatch.
    pub inside_passes: bool,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static COLLECT: AtomicBool = AtomicBool::new(false);
static UNSTAMPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INSIDE_PASSES: AtomicBool = AtomicBool::new(false);
static DONE: Mutex<Vec<Record>> = Mutex::new(Vec::new());
static SUBMITS: Mutex<Vec<Submit>> = Mutex::new(Vec::new());
/// Live stamp query sets on the process (all devices): Metal caps counter sample buffers at 32
/// per device and CubeCL's own profiler budgets 28 of them.
static LIVE_SETS: AtomicU32 = AtomicU32::new(0);
const MAX_LIVE_SETS: u32 = 4;

/// Turn stamping on or off for every launch that reaches a stream from now on.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether launches are being stamped.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Ask every stream to resolve what it holds at its next sync (`client.sync()`, burn's
/// `Device::sync`). Call [`take`] after that sync.
pub fn request_collect() {
    COLLECT.store(true, Ordering::Relaxed);
}

/// Every record published so far (in publication order), the submissions, and the counters; all
/// are cleared. Ends a [`request_collect`].
pub fn take() -> Taken {
    COLLECT.store(false, Ordering::Relaxed);
    let records = std::mem::take(&mut *DONE.lock().unwrap_or_else(|e| e.into_inner()));
    let submits = std::mem::take(&mut *SUBMITS.lock().unwrap_or_else(|e| e.into_inner()));
    let counters = Counters {
        unstamped: UNSTAMPED.swap(0, Ordering::Relaxed),
        inside_passes: INSIDE_PASSES.load(Ordering::Relaxed),
    };
    Taken {
        records,
        submits,
        counters,
    }
}

pub(crate) fn collect_requested() -> bool {
    COLLECT.load(Ordering::Relaxed)
}

pub(crate) fn note_unstamped() {
    UNSTAMPED.fetch_add(1, Ordering::Relaxed);
}

/// Dispatches per query set: two timestamps each, 4096 queries (wgpu's `QUERY_SET_MAX_QUERIES`).
const SET_DISPATCHES: u32 = 2048;
/// Query sets per stream in the ring.
const SETS: usize = 4;

#[derive(Debug)]
struct StampSet {
    query_set: wgpu::QuerySet,
    names: Vec<&'static str>,
    first_seq: u64,
    /// The last submission that carried a pass of this set (`None`: still on the encoder).
    last: Option<wgpu::SubmissionIndex>,
}

#[derive(Debug)]
struct Readback {
    map: wgpu::Buffer,
    names: Vec<&'static str>,
    first_seq: u64,
}

/// One stream's stamp ring.
#[derive(Debug)]
pub(crate) struct StampState {
    sets: Vec<StampSet>,
    cur: usize,
    seq: u64,
    readbacks: Vec<Readback>,
    period: f64,
    pub(crate) inside_passes: bool,
}

/// Where the dispatch about to be encoded writes its two timestamps.
type Slot = StampSlot;

impl StampState {
    /// A ring for a stream on `device`, or `None` (with the launch counted as unstamped) when the
    /// device has no timestamp queries or the process-wide budget is spent.
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let features = device.features();
        if !features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let want = SETS as u32;
        let prev = LIVE_SETS.fetch_add(want, Ordering::Relaxed);
        if prev + want > MAX_LIVE_SETS {
            LIVE_SETS.fetch_sub(want, Ordering::Relaxed);
            return None;
        }
        let inside_passes = features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        INSIDE_PASSES.store(inside_passes, Ordering::Relaxed);
        let sets = (0..SETS)
            .map(|_| StampSet {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("hh stamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: SET_DISPATCHES * 2,
                }),
                names: Vec::with_capacity(SET_DISPATCHES as usize),
                first_seq: 0,
                last: None,
            })
            .collect();
        Some(Self {
            sets,
            cur: 0,
            seq: 0,
            readbacks: Vec::new(),
            period: f64::from(queue.get_timestamp_period()),
            inside_passes,
        })
    }

    /// Whether the ring would have to resolve a set before it can hand out the next slot, and
    /// that set's work is still on the stream's (unsubmitted) encoder: the caller submits first.
    pub(crate) fn needs_submit(&self) -> bool {
        if (self.sets[self.cur].names.len() as u32) < SET_DISPATCHES {
            return false;
        }
        let next = &self.sets[(self.cur + 1) % SETS];
        !next.names.is_empty() && next.last.is_none()
    }

    /// The slot of the next dispatch, named `kernel`. Rotates the ring when the current set is
    /// full, resolving the set it rotates into (its last submission has retired by then; the
    /// wait is a formality unless the ring is far too small for the submission batch).
    pub(crate) fn slot(
        &mut self,
        kernel: &'static str,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Slot {
        if self.sets[self.cur].names.len() as u32 >= SET_DISPATCHES {
            self.cur = (self.cur + 1) % SETS;
            self.resolve(self.cur, device, queue);
        }
        let seq = self.seq;
        self.seq += 1;
        let set = &mut self.sets[self.cur];
        if set.names.is_empty() {
            set.first_seq = seq;
        }
        let begin = set.names.len() as u32 * 2;
        set.names.push(kernel);
        set.last = None;
        Slot {
            query_set: set.query_set.clone(),
            begin,
        }
    }

    /// The stream submitted its encoder as `index`: every set written since is on it.
    pub(crate) fn submitted(&mut self, index: &wgpu::SubmissionIndex) {
        let carries_stamps = self
            .sets
            .iter()
            .any(|s| !s.names.is_empty() && s.last.is_none());
        if carries_stamps {
            SUBMITS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Submit {
                    host_ns: host_now_ns(),
                    seq: self.seq,
                });
        }
        for s in &mut self.sets {
            if !s.names.is_empty() && s.last.is_none() {
                s.last = Some(index.clone());
            }
        }
    }

    /// Resolve set `i` (if it holds anything) into a mapped read-back buffer.
    fn resolve(&mut self, i: usize, device: &wgpu::Device, queue: &wgpu::Queue) {
        let set = &mut self.sets[i];
        if set.names.is_empty() {
            return;
        }
        let Some(last) = set.last.take() else {
            // Never submitted: nothing ran, so there is nothing to read; drop the names (the
            // caller submits before rotating, so this is not reached in practice).
            set.names.clear();
            return;
        };
        // Metal writes stage-boundary samples when the encoder retires: resolve after.
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: Some(last),
            timeout: None,
        });
        let n = set.names.len() as u32 * 2;
        let size = u64::from(n) * u64::from(wgpu::QUERY_SIZE);
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hh stamps resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let map = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hh stamps map"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hh stamps resolve"),
        });
        enc.resolve_query_set(&set.query_set, 0..n, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &map, 0, Some(size));
        queue.submit([enc.finish()]);
        map.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        self.readbacks.push(Readback {
            map,
            names: std::mem::take(&mut set.names),
            first_seq: set.first_seq,
        });
    }

    /// Resolve every set and publish all records. The caller has submitted the stream's work.
    pub(crate) fn collect(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        // oldest first: the set after `cur` is the oldest still holding names
        for k in 1..=SETS {
            let i = (self.cur + k) % SETS;
            self.resolve(i, device, queue);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mut out = Vec::new();
        for rb in self.readbacks.drain(..) {
            {
                let Ok(view) = rb.map.slice(..).get_mapped_range() else {
                    continue;
                };
                let ticks: Vec<u64> = view
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| u64::from_le_bytes(*c))
                    .collect();
                for (k, name) in rb.names.iter().enumerate() {
                    let (b, e) = (ticks[2 * k], ticks[2 * k + 1]);
                    out.push(Record {
                        kernel: name,
                        start_ns: b as f64 * self.period,
                        end_ns: e as f64 * self.period,
                        seq: rb.first_seq + k as u64,
                    });
                }
            }
            rb.map.unmap();
        }
        DONE.lock().unwrap_or_else(|e| e.into_inner()).extend(out);
    }
}

impl Drop for StampState {
    fn drop(&mut self) {
        LIVE_SETS.fetch_sub(SETS as u32, Ordering::Relaxed);
    }
}

/// Install the stamp hooks into [`crate::hooks`]; first call wins. Stamping stays off until
/// [`set_enabled`].
pub fn install() {
    crate::hooks::set_stamp_hooks(Box::new(Hooks));
}

/// The hooks cubecl-wgpu calls.
struct Hooks;

impl StampHooks for Hooks {
    fn enabled(&self) -> bool {
        enabled()
    }
    fn note_unstamped(&self) {
        note_unstamped();
    }
    fn collect_requested(&self) -> bool {
        collect_requested()
    }
    fn new_stream(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<Box<dyn StampStream>> {
        StampState::new(device, queue).map(|s| Box::new(s) as Box<dyn StampStream>)
    }
}

impl StampStream for StampState {
    fn inside_passes(&self) -> bool {
        self.inside_passes
    }
    fn needs_submit(&self) -> bool {
        StampState::needs_submit(self)
    }
    fn slot(
        &mut self,
        kernel: &'static str,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> StampSlot {
        StampState::slot(self, kernel, device, queue)
    }
    fn submitted(&mut self, index: &wgpu::SubmissionIndex) {
        StampState::submitted(self, index);
    }
    fn collect(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        StampState::collect(self, device, queue);
    }
}
