// SPDX-License-Identifier: Apache-2.0

//! Task F-q-26 ( §3.6; stub from S-q-10, Q2: M3 streams as a host job after
//! `route`). Decided 12-11: split in two, the file move first.
//!
//! **F-q-26a** (S, verbatim move; max-lines 1010): the SSD expert cache. Paste lines `44–1011` of
//! `plugins/konyok-model-qwen4exp/src/metal/stream.rs` (at `810d2b01`: `const NONE` .. the closing `}`
//! of `impl ExpertCache`) between the `use` lines and [`Need`] below, unchanged, with one
//! substitution: `use crate::io::{..}` (its line 234) → `use crate::metal::io::{..}` (W1-09). The
//! moved code needs these `use` lines at the top (the plugin's lines 30–42 minus `SharedEvent`,
//! `MTLSharedEvent`, `mpsc`, `Condvar` if unused; `super::mtl` → `crate::metal`):
//!     use crate::metal::buf::Buf; use crate::metal::ctx::Ctx; plus the objc2 / std lines as there.
//! The `Syncer` (`1012–1297`) does NOT move: the plan's sync point is the host island of
//! `mk/q_sync.rs`. Delete the stub fn [`f_q_26a`]. A `#![allow(dead_code)]` stays until F-q-26b.
//! `metal::ctx::Ctx` must offer what the cache calls on `ctx` (`device()`, `shared`, residency):
//! if a method is missing, add it to the use of the field the cache needs, never to ctx.rs.
//!
//! **F-q-26b** (S, after F-q-26a): [`resident`] here and `StreamW::of` in `mk/q_sync.rs` (see
//! there). Accept: O-runbook in the plan row (GPU: qwen4-small with a memory budget, greedy text
//! equal to full residency).

#![allow(dead_code)]

use konyok_core::{Error, Result};

/// The SSD expert cache, moved verbatim. Compiled out until this crate depends on `serde`, whose
/// `Serialize` its `StreamStats` derives.
#[cfg(any())]
#[rustfmt::skip]
mod expert_cache {
use crate::metal::buf::Buf;
use crate::metal::ctx::Ctx;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLResidencySet, MTLResidencySetDescriptor};
use std::collections::VecDeque;
use std::fs::File;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

const NONE: u32 = u32::MAX;
/// Bytes of one pointer-table entry (`QEP` in the MSL: gate, up, down, pad).
pub const EP_BYTES: usize = 32;
const PAGE: usize = 16384;

/// Where one layer's experts live in the GGUF.
#[derive(Debug, Clone)]
pub struct ExpertSrc {
    pub layer: usize,
    pub n_expert: usize,
    /// Shard index of each matrix (gate, up, down).
    pub file: [usize; 3],
    /// Byte offset of expert 0 of each matrix in its shard.
    pub off: [u64; 3],
    /// Bytes per expert of each matrix (rows x row bytes).
    pub bytes: [usize; 3],
    /// ggml types (the class key).
    pub ty: [u32; 3],
}

/// Settings.
#[derive(Debug, Clone)]
pub struct StreamOpts {
    /// Bytes for expert slots (all classes).
    pub cache_bytes: u64,
    pub io_threads: usize,
    /// `F_NOCACHE` reads (no page cache: every miss is an SSD read). Off: plain `pread`.
    pub nocache: bool,
    /// Queue predicted experts of the next layer.
    pub prefetch: bool,
    /// Slots per segment buffer.
    pub seg_slots: usize,
    /// Use-counter ceiling of the CLOCK (1 = plain CLOCK; higher favours frequently used experts).
    pub ref_max: u8,
}

impl StreamOpts {
    pub fn from_env(cache_bytes: u64) -> StreamOpts {
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
        StreamOpts {
            cache_bytes,
            io_threads: env("KONYOK_Q4X_IO_THREADS").unwrap_or(8).clamp(1, 64),
            nocache: std::env::var("KONYOK_Q4X_NOCACHE").map_or(true, |v| v != "0"),
            prefetch: std::env::var("KONYOK_Q4X_PREFETCH").map_or(true, |v| v != "0"),
            seg_slots: env("KONYOK_Q4X_SEG_SLOTS").unwrap_or(64).clamp(8, 4096),
            ref_max: env("KONYOK_Q4X_REF_MAX").unwrap_or(3).clamp(1, 255) as u8,
        }
    }
}

/// Counters (cumulative; `/api/scheduler`, `/metrics`, the benches).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct StreamStats {
    /// Demanded experts already resident (loaded by an earlier demand or a prefetch).
    pub hits: u64,
    /// Demanded experts the GPU waited for (read on demand, or a prefetch still reading).
    pub misses: u64,
    /// Demanded experts a prefetch had already read (subset of hits).
    pub prefetch_hits: u64,
    /// Demanded experts a prefetch was still reading (subset of misses).
    pub prefetch_late: u64,
    pub prefetch_issued: u64,
    /// Prefetched experts evicted before any use.
    pub prefetch_wasted: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    /// Sum of the I/O jobs' read time (s; overlapping jobs add up).
    pub io_s: f64,
    /// Time the GPU waited at sync points (s): from our seeing the router's signal to ours.
    pub stall_s: f64,
    pub syncs: u64,
    /// Skip / optimistic modes: selected experts that were not resident during the forward (skip: they
    /// added nothing that step; optimistic: the forward ran again once they were read).
    pub skipped: u64,
    /// Optimistic decode: forwards run again.
    pub retries: u64,
    /// Wall time with at least one read in flight (s): bytes_read / busy_s is the SSD rate.
    pub busy_s: f64,
}

impl StreamStats {
    pub fn hit_rate(&self) -> f64 {
        let n = self.hits + self.misses;
        if n == 0 {
            1.0
        } else {
            self.hits as f64 / n as f64
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum St {
    Empty,
    Loading,
    Ready,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    /// `layer << 16 | expert`, or NONE.
    owner: u32,
    refc: u8,
    st: St,
    /// Protected while `pin >= epoch` of the cache.
    pin: u64,
    /// Read by a prefetch and not used since.
    pf: bool,
}

const EMPTY: Slot = Slot {
    owner: NONE,
    refc: 0,
    st: St::Empty,
    pin: 0,
    pf: false,
};

struct Seg {
    buf: Buf,
    gpu: u64,
}

struct Class {
    ty: [u32; 3],
    b: [usize; 3],
    slot_b: usize,
    segs: Vec<Seg>,
    slots: Vec<Slot>,
    hand: usize,
    /// Fewest slots this class may have (prefill: a layer's experts plus the next layer's).
    min_slots: usize,
}

struct Layer {
    class: usize,
    /// Every expert resident and never evicted: no sync point (the GPU reads the table straight away).
    pinned: bool,
    slot_of: Vec<u32>,
    ptab: Buf,
    src: ExpertSrc,
}

struct Job {
    layer: usize,
    expert: usize,
    /// Reserved slot (demand), or NONE: the worker claims one (prefetch).
    slot: u32,
    pin: u64,
}

struct Inner {
    classes: Vec<Class>,
    layers: Vec<Option<Layer>>,
    epoch: u64,
    stats: StreamStats,
    demand: VecDeque<Job>,
    pf: VecDeque<Job>,
    in_flight: usize,
    busy_since: Option<Instant>,
    quit: bool,
    err: Option<String>,
    /// The residency set of the segments (changed only while idle).
    rs: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
}

/// The expert cache and its I/O workers.
pub struct ExpertCache {
    /// All-zero bytes the size of the largest slot: the table entry of an expert that is not resident
    /// (K-quant blocks of zeros decode to 0: the expert adds nothing — the opt-in lossy `skip` mode
    /// reads it; the exact mode never reads a non-resident entry).
    zero: (Buf, u64),
    m: Mutex<Inner>,
    cv: Condvar,
    files: Vec<File>,
    opts: StreamOpts,
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ExpertCache")
    }
}

// SAFETY: the Metal objects inside (buffers, a residency set) are thread-safe Objective-C objects; every
unsafe impl Send for ExpertCache {}
// SAFETY: as above.
unsafe impl Sync for ExpertCache {}

use crate::metal::io::{Staging, open_file as open_nocache, read_aligned};

impl ExpertCache {
    /// A cache over `srcs` (one per streamed layer) in the shard files `paths`.
    pub fn new(
        ctx: &Ctx,
        paths: &[std::path::PathBuf],
        srcs: Vec<ExpertSrc>,
        n_layers: usize,
        opts: StreamOpts,
    ) -> Result<Arc<ExpertCache>> {
        let files = paths
            .iter()
            .map(|p| open_nocache(p, opts.nocache))
            .collect::<Result<Vec<_>>>()?;
        let mut classes: Vec<Class> = Vec::new();
        let mut layers: Vec<Option<Layer>> = (0..n_layers).map(|_| None).collect();
        let mut n_layers_of: Vec<usize> = Vec::new();
        for src in srcs {
            let ci = match classes
                .iter()
                .position(|c| c.ty == src.ty && c.b == src.bytes)
            {
                Some(i) => i,
                None => {
                    let raw = src.bytes.iter().sum::<usize>();
                    classes.push(Class {
                        ty: src.ty,
                        b: src.bytes,
                        slot_b: raw.div_ceil(PAGE) * PAGE,
                        segs: Vec::new(),
                        slots: Vec::new(),
                        hand: 0,
                        min_slots: 0,
                    });
                    n_layers_of.push(0);
                    classes.len() - 1
                }
            };
            n_layers_of[ci] += 1;
            classes[ci].min_slots = (2 * src.n_expert).min(n_layers_of[ci] * src.n_expert);
            let ptab = ctx.shared(src.n_expert * EP_BYTES)?;
            if src.layer >= layers.len() {
                return Err(Error::Internal(format!(
                    "streamed layer {} out of range",
                    src.layer
                )));
            }
            let l = src.layer;
            layers[l] = Some(Layer {
                class: ci,
                pinned: false,
                slot_of: vec![NONE; src.n_expert],
                ptab,
                src,
            });
        }
        let zmax = classes.iter().map(|c| c.slot_b).max().unwrap_or(PAGE);
        let zbuf = ctx.shared(zmax)?;
        let zgpu = zbuf.raw.gpuAddress();
        for l in layers.iter().flatten() {
            for e in 0..l.src.n_expert {
                let ep = [zgpu, zgpu, zgpu, 0u64];
                // SAFETY: a fresh table of n_expert entries
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ep.as_ptr() as *const u8,
                        l.ptab.ptr().wrapping_add(e * EP_BYTES),
                        EP_BYTES,
                    )
                };
            }
        }
        let cache = Arc::new(ExpertCache {
            zero: (zbuf, zgpu),
            m: Mutex::new(Inner {
                classes,
                layers,
                epoch: 1,
                stats: StreamStats::default(),
                demand: VecDeque::new(),
                pf: VecDeque::new(),
                in_flight: 0,
                busy_since: None,
                quit: false,
                err: None,
                rs: None,
            }),
            cv: Condvar::new(),
            files,
            opts,
        });
        cache.resize(ctx, cache.opts.cache_bytes)?;
        for i in 0..cache.opts.io_threads {
            let c = cache.clone();
            std::thread::Builder::new()
                .name(format!("q4x-io-{i}"))
                .spawn(move || c.worker())
                .map_err(|e| Error::Internal(format!("I/O thread: {e}")))?;
        }
        Ok(cache)
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.m.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn opts(&self) -> &StreamOpts {
        &self.opts
    }

    /// The pointer table of `layer` (None: not streamed).
    pub fn ptab(&self, layer: usize) -> Option<Buf> {
        self.lock()
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .map(|l| l.ptab.clone())
    }

    pub fn stats(&self) -> StreamStats {
        self.lock().stats.clone()
    }

    pub fn reset_stats(&self) {
        self.lock().stats = StreamStats::default();
    }

    /// Bytes of slot buffers now.
    pub fn bytes(&self) -> u64 {
        let g = self.lock();
        g.classes
            .iter()
            .map(|c| (c.slots.len() * c.slot_b) as u64)
            .sum()
    }

    /// Bytes every expert of every streamed layer takes in slots (full residency of the experts).
    pub fn total_bytes(&self) -> u64 {
        let g = self.lock();
        g.layers
            .iter()
            .flatten()
            .map(|l| (l.src.n_expert * g.classes[l.class].slot_b) as u64)
            .sum()
    }

    /// Fewest bytes the cache runs with (prefill needs a layer's experts plus the next one's).
    pub fn min_bytes(&self) -> u64 {
        let g = self.lock();
        let ss = self.opts.seg_slots;
        g.classes
            .iter()
            .map(|c| (c.min_slots.div_ceil(ss) * ss * c.slot_b) as u64)
            .sum()
    }

    /// Resident experts now.
    pub fn resident(&self) -> usize {
        let g = self.lock();
        g.classes
            .iter()
            .map(|c| c.slots.iter().filter(|s| s.st == St::Ready).count())
            .sum()
    }

    /// Grow or shrink the slot buffers to about `bytes` (split over the classes by their share of
    /// the experts, each at least its minimum, at most all its experts). Drops queued prefetches and
    /// waits for reads in flight; call only between forwards (the GPU reads slots through the
    /// tables). Shrinking evicts the experts of the dropped (tail) segments. Returns the new size.
    pub fn resize(&self, ctx: &Ctx, bytes: u64) -> Result<u64> {
        let mut g = self.lock();
        g.pf.clear();
        while g.in_flight > 0 || !g.demand.is_empty() {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        let ss = self.opts.seg_slots;
        let nc = g.classes.len();
        let n_exp: Vec<usize> = (0..nc)
            .map(|ci| {
                g.layers
                    .iter()
                    .flatten()
                    .filter(|l| l.class == ci)
                    .map(|l| l.src.n_expert)
                    .sum()
            })
            .collect();
        let seg_b: Vec<u64> = (0..nc)
            .map(|ci| (ss * g.classes[ci].slot_b) as u64)
            .collect();
        let min_segs: Vec<usize> = (0..nc)
            .map(|ci| {
                g.classes[ci]
                    .min_slots
                    .div_ceil(ss)
                    .min(n_exp[ci].div_ceil(ss))
            })
            .collect();
        let max_segs: Vec<usize> = (0..nc).map(|ci| n_exp[ci].div_ceil(ss)).collect();
        let base: u64 = (0..nc).map(|ci| min_segs[ci] as u64 * seg_b[ci]).sum();
        let lack: Vec<u64> = (0..nc)
            .map(|ci| (max_segs[ci] - min_segs[ci]) as u64 * seg_b[ci])
            .collect();
        let lack_all: u64 = lack.iter().sum();
        let rest = bytes.saturating_sub(base);
        let want_segs_of: Vec<usize> = (0..nc)
            .map(|ci| {
                let extra = if lack_all == 0 {
                    0.0
                } else {
                    rest as f64 * lack[ci] as f64 / lack_all as f64
                };
                (min_segs[ci] + (extra / seg_b[ci] as f64) as usize).min(max_segs[ci])
            })
            .collect();
        let mut added: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();
        let mut removed: Vec<Retained<ProtocolObject<dyn MTLBuffer>>> = Vec::new();
        for (ci, &want_segs) in want_segs_of.iter().enumerate() {
            let slot_b = g.classes[ci].slot_b;
            let have_segs = g.classes[ci].segs.len();
            if want_segs > have_segs {
                for _ in have_segs..want_segs {
                    let buf = ctx.shared(ss * slot_b)?;
                    let gpu = buf.raw.gpuAddress();
                    added.push(buf.raw.clone());
                    let c = &mut g.classes[ci];
                    c.segs.push(Seg { buf, gpu });
                    c.slots.extend(std::iter::repeat_n(EMPTY, ss));
                }
            } else if want_segs < have_segs {
                let keep = want_segs * ss;
                if g.classes[ci].slots[keep..]
                    .iter()
                    .any(|s| s.pin == u64::MAX)
                {
                    for s in &mut g.classes[ci].slots {
                        if s.pin == u64::MAX {
                            s.pin = 0;
                        }
                    }
                    for l in g.layers.iter_mut().flatten().filter(|l| l.class == ci) {
                        l.pinned = false;
                    }
                }
                let owners: Vec<(u32, bool)> = g.classes[ci].slots[keep..]
                    .iter()
                    .filter(|s| s.owner != NONE)
                    .map(|s| (s.owner, s.pf))
                    .collect();
                for (o, pf) in owners {
                    let (l, e) = ((o >> 16) as usize, (o & 0xffff) as usize);
                    if let Some(Some(ly)) = g.layers.get_mut(l) {
                        ly.slot_of[e] = NONE;
                        self.zero_entry(&ly.ptab, e);
                    }
                    g.stats.evictions += 1;
                    if pf {
                        g.stats.prefetch_wasted += 1;
                    }
                }
                let c = &mut g.classes[ci];
                c.slots.truncate(keep);
                c.hand = 0;
                for s in c.segs.drain(want_segs..) {
                    removed.push(s.buf.raw.clone());
                }
            }
        }
        if !added.is_empty() || !removed.is_empty() {
            if g.rs.is_none() {
                let d = MTLResidencySetDescriptor::new();
                d.setLabel(Some(&objc2_foundation::NSString::from_str("q4x-experts")));
                let rs = ctx
                    .dev
                    .newResidencySetWithDescriptor_error(&d)
                    .map_err(|e| Error::Internal(format!("expert residency set: {e:?}")))?;
                ctx.queue.addResidencySet(&rs);
                g.rs = Some(rs);
            }
            if let Some(rs) = &g.rs {
                for b in &removed {
                    rs.removeAllocation(ProtocolObject::from_ref(&**b));
                }
                for b in &added {
                    rs.addAllocation(ProtocolObject::from_ref(&**b));
                }
                rs.commit();
                rs.requestResidency();
            }
        }
        drop(removed);
        Ok(g.classes
            .iter()
            .map(|c| (c.slots.len() * c.slot_b) as u64)
            .sum())
    }

    /// A victim slot of class `ci` (CLOCK over the use counters; never a pinned or loading slot);
    /// evicts its owner. None: everything is pinned.
    fn victim(&self, g: &mut Inner, ci: usize) -> Option<usize> {
        let epoch = g.epoch;
        let n = g.classes[ci].slots.len();
        if n == 0 {
            return None;
        }
        let mut found = None;
        let c = &mut g.classes[ci];
        for _ in 0..(8 * n + 1) {
            let i = c.hand;
            c.hand = (c.hand + 1) % n;
            let s = &mut c.slots[i];
            if s.st == St::Loading || s.pin >= epoch {
                continue;
            }
            if s.st == St::Empty || s.refc == 0 {
                found = Some(i);
                break;
            }
            s.refc -= 1;
        }
        let i = found?;
        let s = g.classes[ci].slots[i];
        if s.owner != NONE {
            let (l, e) = ((s.owner >> 16) as usize, (s.owner & 0xffff) as usize);
            if let Some(Some(ly)) = g.layers.get_mut(l) {
                ly.slot_of[e] = NONE;
                self.zero_entry(&ly.ptab, e);
            }
            g.stats.evictions += 1;
            if s.pf {
                g.stats.prefetch_wasted += 1;
            }
        }
        g.classes[ci].slots[i] = EMPTY;
        Some(i)
    }

    /// Claims a slot for (layer, expert): marks it loading and owned. None when nothing can be evicted.
    fn zero_entry(&self, ptab: &Buf, e: usize) {
        let z = self.zero.1;
        let ep = [z, z, z, 0u64];
        // SAFETY: e < n_expert of this table; written only while the GPU cannot read this entry (the
        unsafe {
            std::ptr::copy_nonoverlapping(
                ep.as_ptr() as *const u8,
                ptab.ptr().wrapping_add(e * EP_BYTES),
                EP_BYTES,
            )
        };
    }

    fn claim(&self, g: &mut Inner, layer: usize, expert: usize, pin: u64, pf: bool) -> Option<u32> {
        let ci = g.layers[layer].as_ref()?.class;
        let i = self.victim(g, ci)?;
        g.classes[ci].slots[i] = Slot {
            owner: ((layer as u32) << 16) | expert as u32,
            refc: 1,
            st: St::Loading,
            pin,
            pf,
        };
        if let Some(ly) = g.layers[layer].as_mut() {
            ly.slot_of[expert] = i as u32;
        }
        Some(i as u32)
    }

    fn worker(self: Arc<Self>) {
        let ss = self.opts.seg_slots;
        let mut stage = Staging::new(4 << 20);
        loop {
            let (job, dst, gpu, src, b) = {
                let mut g = self.lock();
                let job = loop {
                    if g.quit {
                        return;
                    }
                    if let Some(j) = g.demand.pop_front() {
                        break j;
                    }
                    if let Some(j) = g.pf.pop_front() {
                        if !g.layers[j.layer]
                            .as_ref()
                            .is_some_and(|l| l.slot_of[j.expert] == NONE)
                        {
                            continue;
                        }
                        let Some(s) = self.claim(&mut g, j.layer, j.expert, j.pin, true) else {
                            continue;
                        };
                        g.stats.prefetch_issued += 1;
                        break Job { slot: s, ..j };
                    }
                    g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
                };
                let Some(ly) = g.layers[job.layer].as_ref() else {
                    continue;
                };
                let c = &g.classes[ly.class];
                let (si, so) = (job.slot as usize / ss, job.slot as usize % ss);
                let Some(seg) = c.segs.get(si) else { continue };
                let dst = seg.buf.ptr() as usize + so * c.slot_b;
                let gpu = seg.gpu + (so * c.slot_b) as u64;
                let (src, b) = (ly.src.clone(), c.b);
                if g.in_flight == 0 {
                    g.busy_since = Some(Instant::now());
                }
                g.in_flight += 1;
                (job, dst, gpu, src, b)
            };
            let t = Instant::now();
            let mut res = Ok(());
            let mut o = 0usize;
            for (m, &bm) in b.iter().enumerate() {
                // SAFETY: dst..dst + slot bytes is inside a live shared segment (segments change only
                let d = unsafe { std::slice::from_raw_parts_mut((dst + o) as *mut u8, bm) };
                let off = src.off[m] + (job.expert * src.bytes[m]) as u64;
                if let Err(e) = read_aligned(&self.files[src.file[m]], &mut stage, d, off) {
                    res = Err(e);
                    break;
                }
                o += bm;
            }
            let dt = t.elapsed().as_secs_f64();
            let mut g = self.lock();
            g.in_flight -= 1;
            if g.in_flight == 0
                && let Some(t0) = g.busy_since.take()
            {
                g.stats.busy_s += t0.elapsed().as_secs_f64();
            }
            g.stats.io_s += dt;
            let ci = g.layers[job.layer].as_ref().map(|l| l.class);
            match (res, ci) {
                (Ok(()), Some(ci)) => {
                    g.stats.bytes_read += (b[0] + b[1] + b[2]) as u64;
                    if let Some(s) = g.classes[ci].slots.get_mut(job.slot as usize) {
                        s.st = St::Ready;
                    }
                    if let Some(ly) = g.layers[job.layer].as_ref() {
                        let ep = [gpu, gpu + b[0] as u64, gpu + (b[0] + b[1]) as u64, 0u64];
                        // SAFETY: the table holds n_expert entries of EP_BYTES; the GPU reads this entry
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                ep.as_ptr() as *const u8,
                                ly.ptab.ptr().wrapping_add(job.expert * EP_BYTES),
                                EP_BYTES,
                            )
                        };
                    }
                }
                (res, ci) => {
                    if let Err(e) = res {
                        g.err = Some(format!("expert {}/{} read: {e}", job.layer, job.expert));
                    }
                    if let Some(ci) = ci {
                        g.classes[ci].slots[job.slot as usize] = EMPTY;
                    }
                    if let Some(ly) = g.layers[job.layer].as_mut() {
                        ly.slot_of[job.expert] = NONE;
                    }
                }
            }
            drop(g);
            self.cv.notify_all();
        }
    }

    /// Makes `experts` of `layer` resident (blocking), pinned while this layer runs; their table
    /// entries are valid on return. Starts a new pin generation (the previous layer is done).
    pub fn demand(&self, layer: usize, experts: &[usize]) -> Result<()> {
        self.demand_in(layer, experts, true)
    }

    /// [`ExpertCache::demand`]; `bump` false: in the current pin generation (several layers' experts
    /// pinned together).
    fn demand_in(&self, layer: usize, experts: &[usize], bump: bool) -> Result<()> {
        let mut g = self.lock();
        if bump {
            g.epoch += 1;
        }
        let epoch = g.epoch;
        let Some(ci) = g
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .map(|l| l.class)
        else {
            return Ok(());
        };
        let rmax = self.opts.ref_max;
        let mut wait: Vec<u32> = Vec::new();
        let mut queued = false;
        for &e in experts {
            let s = g.layers[layer]
                .as_ref()
                .map_or(NONE, |l| l.slot_of.get(e).copied().unwrap_or(NONE));
            if s != NONE {
                let sl = &mut g.classes[ci].slots[s as usize];
                sl.pin = epoch;
                sl.refc = sl.refc.saturating_add(1).min(rmax);
                let (st, pf) = (sl.st, sl.pf);
                sl.pf = false;
                if st == St::Ready {
                    g.stats.hits += 1;
                    if pf {
                        g.stats.prefetch_hits += 1;
                    }
                } else {
                    g.stats.misses += 1;
                    g.stats.prefetch_late += 1;
                    wait.push(s);
                }
                continue;
            }
            g.stats.misses += 1;
            let Some(s) = self.claim(&mut g, layer, e, epoch, false) else {
                return Err(Error::OutOfMemory(format!(
                    "expert cache: no free slot for {layer}/{e} (every slot pinned)"
                )));
            };
            g.demand.push_back(Job {
                layer,
                expert: e,
                slot: s,
                pin: epoch,
            });
            queued = true;
            wait.push(s);
        }
        if queued {
            self.cv.notify_all();
        }
        while wait.iter().any(|&s| {
            g.classes[ci]
                .slots
                .get(s as usize)
                .is_some_and(|x| x.st == St::Loading)
        }) {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        if let Some(e) = g.err.take() {
            return Err(Error::Internal(e));
        }
        if wait.iter().any(|&s| {
            g.classes[ci]
                .slots
                .get(s as usize)
                .is_none_or(|x| x.st != St::Ready)
        }) {
            return Err(Error::Internal(format!(
                "expert cache: layer {layer} experts not resident after their reads"
            )));
        }
        Ok(())
    }

    /// Queues `experts` of `layer` for a background read (low priority), pinned for the next layer.
    pub fn prefetch(&self, layer: usize, experts: &[usize]) {
        if !self.opts.prefetch {
            return;
        }
        let mut g = self.lock();
        let pin = g.epoch + 1;
        let Some(ci) = g
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .map(|l| l.class)
        else {
            return;
        };
        g.pf.clear();
        let mut any = false;
        for &e in experts {
            let s = g.layers[layer]
                .as_ref()
                .map_or(NONE, |l| l.slot_of.get(e).copied().unwrap_or(NONE));
            if s != NONE {
                g.classes[ci].slots[s as usize].pin = pin;
                continue;
            }
            g.pf.push_back(Job {
                layer,
                expert: e,
                slot: NONE,
                pin,
            });
            any = true;
        }
        if any {
            self.cv.notify_all();
        }
    }

    /// Whether `layer` is pinned (all experts resident for good: no sync point).
    pub fn pinned(&self, layer: usize) -> bool {
        self.lock()
            .layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .is_some_and(|l| l.pinned)
    }

    /// Pins up to `n` layers (all their experts resident, never evicted, no sync points), the first
    /// ones of `order`, while every class keeps at least `keep` (fraction) of its other experts' slots
    /// free for streaming and its minimum. Call between forwards. Returns the pinned layers.
    pub fn pin_layers(&self, order: &[usize], n: usize, keep: f64) -> Result<Vec<usize>> {
        let mut done = Vec::new();
        for &l in order {
            if done.len() >= n {
                break;
            }
            let ok = {
                let g = self.lock();
                let Some(ly) = g.layers.get(l).and_then(|x| x.as_ref()) else {
                    continue;
                };
                if ly.pinned {
                    done.push(l);
                    continue;
                }
                let ci = ly.class;
                let c = &g.classes[ci];
                let pinned_slots = c.slots.iter().filter(|s| s.pin == u64::MAX).count();
                let others: usize = g
                    .layers
                    .iter()
                    .flatten()
                    .filter(|x| x.class == ci && !x.pinned && !std::ptr::eq(*x, ly))
                    .map(|x| x.src.n_expert)
                    .sum();
                let free = c.slots.len().saturating_sub(pinned_slots + ly.src.n_expert);
                free >= c.min_slots && free as f64 >= keep * others as f64
            };
            if !ok {
                continue;
            }
            let ne = self.lock().layers[l].as_ref().map_or(0, |x| x.src.n_expert);
            let all: Vec<usize> = (0..ne).collect();
            self.demand(l, &all)?;
            let mut g = self.lock();
            let ci = g.layers[l].as_ref().map(|x| x.class).unwrap_or(0);
            let slots: Vec<u32> = g.layers[l]
                .as_ref()
                .map(|x| x.slot_of.clone())
                .unwrap_or_default();
            for s in slots {
                if s != NONE {
                    g.classes[ci].slots[s as usize].pin = u64::MAX;
                }
            }
            if let Some(x) = g.layers[l].as_mut() {
                x.pinned = true;
            }
            done.push(l);
        }
        Ok(done)
    }

    /// Unpins every layer (their experts become ordinary cached ones; their sync points come back).
    pub fn unpin_all(&self) {
        let mut g = self.lock();
        for c in &mut g.classes {
            for s in &mut c.slots {
                if s.pin == u64::MAX {
                    s.pin = 0;
                }
            }
        }
        for l in g.layers.iter_mut().flatten() {
            l.pinned = false;
        }
    }

    /// Lossy `skip` mode, after a forward: the experts each layer selected (`ids`); counts the ones that
    /// were not resident as skipped and reads them now (blocking, between forwards: no kernel runs).
    pub fn settle(&self, layer: usize, ids: &[usize]) -> Result<usize> {
        self.settle_many(&[(layer, ids.to_vec())])
    }

    /// [`ExpertCache::settle`] for several layers, all pinned in one generation (none of them evicts
    /// another's experts). Returns how many were not resident.
    pub fn settle_many(&self, sets: &[(usize, Vec<usize>)]) -> Result<usize> {
        let mut miss = 0;
        {
            let g = self.lock();
            for (layer, ids) in sets {
                let Some(ly) = g.layers.get(*layer).and_then(|l| l.as_ref()) else {
                    continue;
                };
                miss += ids
                    .iter()
                    .filter(|&&e| {
                        ly.slot_of.get(e).is_none_or(|&s| {
                            s == NONE || g.classes[ly.class].slots[s as usize].st != St::Ready
                        })
                    })
                    .count();
            }
        }
        self.lock().stats.skipped += miss as u64;
        for (i, (layer, ids)) in sets.iter().enumerate() {
            self.demand_in(*layer, ids, i == 0)?;
        }
        Ok(miss)
    }

    /// [`ExpertCache::settle_many`] that also returns the lowest layer with a missing expert
    /// (`usize::MAX`: none).
    pub fn settle_first(&self, sets: &[(usize, Vec<usize>)]) -> Result<(usize, usize)> {
        let mut first = usize::MAX;
        {
            let g = self.lock();
            for (layer, ids) in sets {
                let Some(ly) = g.layers.get(*layer).and_then(|l| l.as_ref()) else {
                    continue;
                };
                if ids.iter().any(|&e| {
                    ly.slot_of.get(e).is_none_or(|&s| {
                        s == NONE || g.classes[ly.class].slots[s as usize].st != St::Ready
                    })
                }) {
                    first = first.min(*layer);
                }
            }
        }
        Ok((self.settle_many(sets)?, first))
    }

    /// Drops queued prefetches and waits for reads in flight: nothing changes a slot or a table entry
    /// while a forward without sync points runs (optimistic / skip decode).
    pub fn quiesce(&self) {
        let mut g = self.lock();
        g.pf.clear();
        while g.in_flight > 0 || !g.demand.is_empty() {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Counts an optimistic forward run again.
    pub fn note_retry(&self) {
        self.lock().stats.retries += 1;
    }

    /// Stops the workers.
    pub fn shutdown(&self) {
        self.lock().quit = true;
        self.cv.notify_all();
    }

    /// The classes: (ggml types, slot bytes, slots, resident).
    pub fn classes(&self) -> Vec<([u32; 3], usize, usize, usize)> {
        let g = self.lock();
        g.classes
            .iter()
            .map(|c| {
                (
                    c.ty,
                    c.slot_b,
                    c.slots.len(),
                    c.slots.iter().filter(|s| s.st == St::Ready).count(),
                )
            })
            .collect()
    }
}
}

/// What a sync point needs resident (`stream::Need`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Need {
    /// Decode / verify: the routed ids of the call's rows (`-1`: none).
    Ids(Vec<i32>),
    /// Prefill: the bucket table after `moe_map` (`[n_expert]` row counts first).
    Tab(Vec<u32>),
}

/// Make the experts of `need` of `layer` resident and write the layer's pointer table `ptab`
/// (`[n_expert]` entries of `EP_BYTES`).
///
/// F-q-26b: one cache per loaded plan (built by `q_sync::StreamW::of`); `demand(layer, ids)`
/// (the distinct ids of `need`: `Ids` skips `-1`; `Tab` = the experts with a non-zero count,
/// as the plugin's `read_need`), then copy the cache's `ptab(layer)` bytes into `ptab`.
pub(crate) fn resident(layer: usize, need: &Need, ptab: &mut [u8]) -> Result<()> {
    let _ = (layer, need, ptab);
    Err(Error::not_yet("F-q-26b"))
}
