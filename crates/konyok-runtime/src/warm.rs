// SPDX-License-Identifier: Apache-2.0

//! Warm models: weights kept in the OS page cache while the model is not loaded, so loading it
//! again reads memory instead of the SSD (`docs/scheduler.md`).
//!
//! A model's weights are mmap'd files; after an unload their pages stay in the unified buffer cache
//! until memory pressure pushes them out. This module measures that (`mincore` over a read-only
//! mapping: [`cached`]), fills it in the background ([`warm`]: reads only the pages that are not
//! cached, at the throttled I/O tier, and only while the free memory stays above a reserve, so it
//! never pushes other files or anyone's memory out) and, for measurements, drops it ([`evict`]:
//! `msync(MS_INVALIDATE)`, which discards clean cached pages nobody has wired; Linux keeps them on
//! that call and drops them on `posix_fadvise(POSIX_FADV_DONTNEED)`).
//!
//! [`Habits`] counts requests per model and hour of day (decayed daily) to keep the models of the
//! coming hour warm.

use crate::registry::ModelEntry;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The files a model reads at load: [`members`] — the architecture's answer (weight shards,
/// compose members, attachment files, the `*.mdf.yaml` itself; on error the weight shards of
/// `entry.path`, with a warning naming the entry) — and `extra` (a drafter the plugin finds
/// next to the model), sorted and deduplicated.
pub fn model_files(entry: &ModelEntry, extra: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = match members(entry) {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!(model = %entry.id, %e,
                "warm: cannot list the model's files; falling back to the weight shards");
            if entry.path.as_os_str().is_empty() {
                Vec::new()
            } else {
                shards(&entry.path)
            }
        }
    };
    out.extend(extra.iter().filter(|p| p.is_file()).cloned());
    out.sort();
    out.dedup();
    out
}

/// The files a load of `entry` reads, through the architecture's hook:
/// [`konyok_graph::PreparedModel::open`] on `entry.path`, then its
/// [`konyok_graph::PreparedModel::member_files`] with the options the registry gives the entry's
/// architecture ([`crate::registry::options_for`]), sorted and deduplicated. Header-only: never
/// reads a tensor.
pub fn members(entry: &ModelEntry) -> konyok_core::Result<Vec<PathBuf>> {
    let p = konyok_graph::PreparedModel::open(&entry.path)?;
    let mut out = p.member_files(&crate::registry::options_for(entry, p.arch())?)?;
    out.sort();
    out.dedup();
    Ok(out)
}

/// `path` and, for a split GGUF (`<stem>-00001-of-00007.gguf`), its siblings that exist.
pub fn shards(path: &Path) -> Vec<PathBuf> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let parse = || -> Option<(String, usize, usize, String)> {
        let of = name.rfind("-of-")?;
        let dash = name[..of].rfind('-')?;
        let idx_s = &name[dash + 1..of];
        let rest = &name[of + 4..];
        let dot = rest.find('.')?;
        let n_s = &rest[..dot];
        let (idx, n) = (idx_s.parse::<usize>().ok()?, n_s.parse::<usize>().ok()?);
        (idx_s.len() == n_s.len() && idx >= 1 && idx <= n).then(|| {
            (
                name[..dash].to_string(),
                n,
                idx_s.len(),
                rest[dot..].to_string(),
            )
        })
    };
    match parse() {
        Some((stem, n, w, ext)) => (1..=n)
            .map(|k| path.with_file_name(format!("{stem}-{k:0w$}-of-{n:0w$}{ext}")))
            .filter(|p| p.is_file())
            .collect(),
        None => vec![path.to_path_buf()],
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
const WINDOW: usize = 1 << 30;

#[cfg(unix)]
fn page_size() -> usize {
    rustix::param::page_size()
}

/// A read-only mapping of one window of a file (unmapped on drop).
#[cfg(unix)]
struct Map {
    mapping: memmap2::Mmap,
}

#[cfg(unix)]
impl Map {
    fn new(f: &std::fs::File, off: usize, len: usize) -> Option<Map> {
        let mut options = memmap2::MmapOptions::new();
        options.offset(off as u64);
        options.len(len);
        // SAFETY: read-only map of an open file window; nothing truncates it while mapped.
        let mapping = unsafe { options.map(f) }.ok()?;
        Some(Map { mapping })
    }

    /// Residency of every page (bit 0 = in core).
    fn incore(&self) -> Vec<u8> {
        let pg = page_size();
        let mut v = vec![0u8; self.mapping.len().div_ceil(pg)];
        // SAFETY: `v` has one byte per page of the mapping.
        let r = unsafe {
            libc::mincore(
                self.mapping.as_ptr().cast_mut().cast::<libc::c_void>(),
                self.mapping.len(),
                v.as_mut_ptr().cast(),
            )
        };
        if r != 0 {
            v.fill(0);
        }
        v
    }
}

/// The files of `files` that open, each with its length in bytes (0 when unknown).
#[cfg(unix)]
fn opened(files: &[PathBuf]) -> impl Iterator<Item = (std::fs::File, usize)> {
    files.iter().filter_map(|path| {
        let file = std::fs::File::open(path).ok()?;
        let len = file.metadata().map_or(0, |meta| meta.len() as usize);
        Some((file, len))
    })
}

/// Bytes of `files` in the page cache, and their total size.
#[cfg(unix)]
pub fn cached(files: &[PathBuf]) -> (u64, u64) {
    let pg = page_size();
    let (mut c, mut t) = (0u64, 0u64);
    for (f, len) in opened(files) {
        t += len as u64;
        let mut off = 0;
        while off < len {
            let w = (len - off).min(WINDOW);
            if let Some(m) = Map::new(&f, off, w) {
                let v = m.incore();
                let n = v.iter().filter(|b| **b & 1 != 0).count();
                c += ((n * pg).min(w)) as u64;
            }
            off += w;
        }
    }
    (c, t)
}

/// Fraction of `files` in the page cache from one page every `step` bytes (fast: ~6000 samples
/// for 400 GB at 64 MiB).
#[cfg(unix)]
pub fn sample_cached(files: &[PathBuf], step: usize) -> f64 {
    let pg = page_size();
    let step = step.max(pg) / pg * pg;
    let (mut hit, mut n) = (0usize, 0usize);
    for (f, len) in opened(files) {
        let mut off = 0;
        while off < len {
            if let Some(m) = Map::new(&f, off, pg.min(len - off)) {
                n += 1;
                if m.incore().first().is_some_and(|b| b & 1 != 0) {
                    hit += 1;
                }
            }
            off += step;
        }
    }
    if n == 0 { 1.0 } else { hit as f64 / n as f64 }
}

/// Drop `files` from the page cache (clean pages nobody wires; for measurements). Files of an
/// in-memory file system (tmpfs) stay: the cache is their only copy. So do, for now, pages just
/// written to a file system that ignores `fsync` (a container's volatile overlay): the call only
/// starts their write-back, and a later call drops them.
#[cfg(unix)]
pub fn evict(files: &[PathBuf]) -> u64 {
    let mut done = 0;
    for (f, len) in opened(files) {
        let mut off = 0;
        while off < len {
            let w = (len - off).min(WINDOW);
            if let Some(m) = Map::new(&f, off, w) {
                // SAFETY: our own mapping; MS_INVALIDATE discards its clean cached pages.
                unsafe {
                    libc::msync(
                        m.mapping.as_ptr().cast_mut().cast::<libc::c_void>(),
                        m.mapping.len(),
                        libc::MS_INVALIDATE | libc::MS_SYNC,
                    )
                };
                done += w as u64;
            }
            off += w;
        }
        #[cfg(target_os = "linux")]
        {
            let _ = f.sync_data();
            let _ = rustix::fs::fadvise(&f, 0, None, rustix::fs::Advice::DontNeed);
        }
    }
    done
}

/// Make room in the page cache for a load: drop the cached pages of `files` (in this order,
/// whole files) until at least `need` bytes of them are gone. A model switch reads the incoming
/// model's whole weights (DeepSeek 404 GB, Hy4 373 GB) into a cache that still holds the model
/// just unloaded; left to the kernel, the reads run under page-out pressure (13.3 GB/s instead
/// of the SSD's 14.9) and the kernel took back pages of the incoming model it had just read
/// (DeepSeek after Hy4: 233 GB faulted again from the SSD in the loader, +18 s). Only for files no
/// loaded model maps: `MS_INVALIDATE` discards clean pages that are not wired, and a model
/// mapping them would fault them in again. Returns (bytes dropped (sampled), files touched, seconds).
///
/// The cached share of a file is sampled (one page per 16 MiB), not counted per page as [`cached`]
/// does: the exact count takes seconds on the largest models and would run before every read.
#[cfg(unix)]
pub fn drop_cached(files: &[PathBuf], need: u64) -> (u64, usize, f64) {
    let t0 = Instant::now();
    let mut picked: Vec<&PathBuf> = Vec::new();
    let mut sum = 0u64;
    for p in files {
        if sum >= need {
            break;
        }
        let len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        let c = (sample_cached(std::slice::from_ref(p), 16 << 20) * len as f64) as u64;
        if c > 0 {
            picked.push(p);
            sum += c;
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..picked.len().min(8) {
            sc.spawn(|| {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(p) = picked.get(k) else { return };
                    evict(std::slice::from_ref(*p));
                }
            });
        }
    });
    (sum, picked.len(), t0.elapsed().as_secs_f64())
}

/// Bytes of `files` in the page cache, and their total size. Windows has no `mincore` or
/// `MS_INVALIDATE`, so page-cache residency is not observable: these stubs report "everything cached"
/// and "nothing to drop", which leaves the warmer and the registry's cache-drop logic idle and the
/// read-ahead to the OS cache manager.
#[cfg(not(unix))]
pub fn cached(files: &[PathBuf]) -> (u64, u64) {
    let t = files
        .iter()
        .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    (t, t)
}

/// Fraction of `files` in the page cache (unobservable here: reported fully cached).
#[cfg(not(unix))]
pub fn sample_cached(_files: &[PathBuf], _step: usize) -> f64 {
    1.0
}

/// Drop `files` from the page cache (not available here).
#[cfg(not(unix))]
pub fn evict(_files: &[PathBuf]) -> u64 {
    0
}

/// Make room in the page cache for a load (nothing to drop here).
#[cfg(not(unix))]
pub fn drop_cached(_files: &[PathBuf], _need: u64) -> (u64, usize, f64) {
    (0, 0, 0.0)
}

/// Free memory right now: unknown here (`u64::MAX` is the "unknown" value callers handle).
#[cfg(not(unix))]
pub fn free_bytes() -> u64 {
    u64::MAX
}

/// Free memory right now (bytes): `vm.page_free_count` pages.
#[cfg(target_vendor = "apple")]
pub fn free_bytes() -> u64 {
    sysctl_u32("vm.page_free_count")
        .map(|n| n as u64 * page_size() as u64)
        .unwrap_or(u64::MAX)
}

/// Free memory right now (bytes): `MemFree` of `/proc/meminfo` (pages nobody holds, the page
/// cache not counted: what `vm.page_free_count` is on Apple systems).
#[cfg(all(unix, not(target_vendor = "apple")))]
pub fn free_bytes() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("MemFree:"))
                .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        })
        .map(|kib| kib * 1024)
        .unwrap_or(u64::MAX)
}

#[cfg(target_vendor = "apple")]
fn sysctl_u32(name: &str) -> Option<u32> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut v: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    // SAFETY: a 4-byte out buffer with its length.
    let r = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            (&mut v as *mut u32).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (r == 0).then_some(v)
}

#[cfg(target_vendor = "apple")]
fn throttle_io() {
    unsafe extern "C" {
        fn setiopolicy_np(
            iotype: libc::c_int,
            scope: libc::c_int,
            policy: libc::c_int,
        ) -> libc::c_int;
    }
    // SAFETY: sets this thread's own policy: IOPOL_TYPE_DISK 0, IOPOL_SCOPE_THREAD 1, IOPOL_THROTTLE 3.
    unsafe { setiopolicy_np(0, 1, 3) };
}

#[cfg(not(target_vendor = "apple"))]
#[cfg_attr(not(unix), allow(dead_code))]
fn throttle_io() {}

/// What one [`warm`] pass did.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WarmReport {
    pub total: u64,
    /// Already cached before the pass.
    pub cached_before: u64,
    /// Read now.
    pub read: u64,
    pub secs: f64,
    /// Stopped early: the free memory reached the reserve.
    pub low_memory: bool,
    /// Stopped early: asked to.
    pub stopped: bool,
}

/// Read the pages of `files` that are not cached, while the free memory stays above `reserve`
/// bytes and `stop` is not set: the background pass (one thread at the throttled I/O tier).
pub fn warm(files: &[PathBuf], reserve: u64, stop: &AtomicBool) -> WarmReport {
    read_in(files, reserve, stop, true, 1)
}

/// [`warm`] at full speed with `threads` readers over 256 MiB windows in file order: the read
/// ahead of a load. A model's loader faults its weight pages in one by one (Qwen3.8 cold: 113 GB in
/// 377 s, 0.3 GB/s); sequential reads run at the SSD's ~15 GB/s, so pages the loader touches are
/// mostly in memory already.
pub fn preread(files: &[PathBuf], reserve: u64, stop: &AtomicBool, threads: usize) -> WarmReport {
    read_in(files, reserve, stop, false, threads.max(1))
}

#[cfg_attr(not(unix), allow(dead_code))]
const READ_WINDOW: usize = 256 << 20;

#[cfg(unix)]
fn read_in(
    files: &[PathBuf],
    reserve: u64,
    stop: &AtomicBool,
    throttle: bool,
    threads: usize,
) -> WarmReport {
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::AtomicU64;
    let t0 = Instant::now();
    let pg = page_size();
    let mut windows: Vec<(usize, usize, usize)> = Vec::new();
    let mut total = 0u64;
    for (fi, p) in files.iter().enumerate() {
        let len = std::fs::metadata(p).map(|m| m.len() as usize).unwrap_or(0);
        total += len as u64;
        let mut off = 0;
        while off < len {
            let w = (len - off).min(READ_WINDOW);
            windows.push((fi, off, w));
            off += w;
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let (read, cached_before) = (AtomicU64::new(0), AtomicU64::new(0));
    let (low, stopped) = (AtomicBool::new(false), AtomicBool::new(false));
    let since_check = AtomicU64::new(u64::MAX / 2);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                if throttle {
                    throttle_io();
                }
                let mut buf = vec![0u8; 8 << 20];
                let mut open: Option<(usize, std::fs::File)> = None;
                loop {
                    if stop.load(Ordering::Relaxed) {
                        stopped.store(true, Ordering::Relaxed);
                        return;
                    }
                    if low.load(Ordering::Relaxed) {
                        return;
                    }
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(fi, off, w)) = windows.get(k) else {
                        return;
                    };
                    if open.as_ref().is_none_or(|(i, _)| *i != fi) {
                        open = std::fs::File::open(&files[fi]).ok().map(|f| (fi, f));
                    }
                    let Some((_, f)) = open.as_ref() else {
                        continue;
                    };
                    let incore = match Map::new(f, off, w) {
                        Some(m) => m.incore(),
                        None => vec![0u8; w.div_ceil(pg)],
                    };
                    let mut j = 0;
                    while j < incore.len() {
                        if incore[j] & 1 != 0 {
                            cached_before.fetch_add(pg.min(w - j * pg) as u64, Ordering::Relaxed);
                            j += 1;
                            continue;
                        }
                        let start = j;
                        while j < incore.len() && incore[j] & 1 == 0 && (j - start) * pg < buf.len()
                        {
                            j += 1;
                        }
                        let (a, b) = (off + start * pg, (off + j * pg).min(off + w));
                        if since_check.load(Ordering::Relaxed) >= 256 << 20 {
                            since_check.store(0, Ordering::Relaxed);
                            if free_bytes() < reserve {
                                low.store(true, Ordering::Relaxed);
                                return;
                            }
                        }
                        let mut o = a;
                        while o < b {
                            match f.read_at(&mut buf[..b - o], o as u64) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    o += n;
                                    read.fetch_add(n as u64, Ordering::Relaxed);
                                    since_check.fetch_add(n as u64, Ordering::Relaxed);
                                }
                            }
                        }
                        if stop.load(Ordering::Relaxed) {
                            stopped.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            });
        }
    });
    WarmReport {
        total,
        cached_before: cached_before.into_inner(),
        read: read.into_inner(),
        secs: t0.elapsed().as_secs_f64(),
        low_memory: low.into_inner(),
        stopped: stopped.into_inner(),
    }
}

/// The background read passes are a no-op without page-cache introspection (see the stubs above).
#[cfg(not(unix))]
fn read_in(
    files: &[PathBuf],
    _reserve: u64,
    _stop: &AtomicBool,
    _throttle: bool,
    _threads: usize,
) -> WarmReport {
    let total: u64 = files
        .iter()
        .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    WarmReport {
        total,
        cached_before: total,
        read: 0,
        secs: 0.0,
        low_memory: false,
        stopped: false,
    }
}

/// Local hour of day (0..24) of the unix time `t`; UTC where there is no `localtime_r`.
#[cfg(not(unix))]
pub fn local_hour(t: i64) -> usize {
    (t.rem_euclid(86_400) / 3600) as usize
}

/// Local hour of day (0..24) of the unix time `t`.
#[cfg(unix)]
pub fn local_hour(t: i64) -> usize {
    // SAFETY: `tm` is plain data filled by localtime_r.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let tt: libc::time_t = t as libc::time_t;
    // SAFETY: valid pointers to a time_t and a tm.
    let r = unsafe { libc::localtime_r(&tt, &mut tm) };
    if r.is_null() {
        return 0;
    }
    (tm.tm_hour as usize).min(23)
}

pub fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Requests per model and local hour of day, decayed by `DECAY` per day.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Habits {
    pub counts: BTreeMap<String, Vec<f64>>,
    /// Unix day of the last decay.
    pub day: i64,
}

const DECAY: f64 = 0.9;

impl Habits {
    pub fn load(path: &Path) -> Habits {
        std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) {
        if let Ok(b) = serde_json::to_vec_pretty(self) {
            let tmp = path.with_extension("tmp");
            if std::fs::write(&tmp, b).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
    }

    fn decay_to(&mut self, day: i64) {
        if self.day == 0 {
            self.day = day;
        }
        if day > self.day {
            let f = DECAY.powi((day - self.day).min(365) as i32);
            for v in self.counts.values_mut() {
                v.iter_mut().for_each(|x| *x *= f);
            }
            self.day = day;
        }
    }

    /// One request for `model` at unix time `t`.
    pub fn record(&mut self, model: &str, t: i64) {
        self.decay_to(t.div_euclid(86_400));
        let h = local_hour(t);
        let v = self
            .counts
            .entry(model.to_string())
            .or_insert_with(|| vec![0.0; 24]);
        v.resize(24, 0.0);
        v[h] += 1.0;
    }

    /// The models whose share of the requests in hour `h` is at least `min_share` (and that have
    /// at least two requests there), most used first.
    pub fn likely(&self, h: usize, min_share: f64) -> Vec<String> {
        let h = h % 24;
        let total: f64 = self
            .counts
            .values()
            .map(|v| v.get(h).copied().unwrap_or(0.0))
            .sum();
        if total <= 0.0 {
            return Vec::new();
        }
        let mut v: Vec<(String, f64)> = self
            .counts
            .iter()
            .map(|(m, c)| (m.clone(), c.get(h).copied().unwrap_or(0.0)))
            .filter(|(_, c)| *c >= 2.0 && *c / total >= min_share)
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.into_iter().map(|(m, _)| m).collect()
    }
}

/// One model's page-cache state on the scheduler's status.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WarmState {
    pub id: String,
    pub files: usize,
    /// Bytes of its files in the page cache at the last measurement, and their total.
    pub cached: u64,
    pub total: u64,
    pub measured_unix: i64,
    pub warming: bool,
    pub queued: bool,
    pub last: Option<WarmReport>,
}

/// How many loads run now.
#[derive(Debug, Default)]
pub struct Loads {
    running: std::sync::Mutex<usize>,
    ended: std::sync::Condvar,
}

impl Loads {
    fn running(&self) -> std::sync::MutexGuard<'_, usize> {
        self.running
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn begin(&self) {
        *self.running() += 1;
    }

    pub fn end(&self) {
        *self.running() -= 1;
        self.ended.notify_all();
    }

    /// Wait until no load runs.
    pub fn wait_for_none(&self) {
        let _none = self
            .ended
            .wait_while(self.running(), |running| *running > 0);
    }
}

/// The background warmer: one worker thread reading one model's files at a time
/// ([`warm`]), paused while a scheduled model loads (it would compete for the SSD and the memory
/// the load needs).
#[derive(Debug)]
pub struct Warmer {
    pub cfg: crate::sched::WarmConfig,
    files: Vec<Vec<PathBuf>>,
    tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<usize>>>,
    stop: std::sync::Arc<AtomicBool>,
    /// Loads of scheduled models running now (the worker waits for their end).
    pub loading: std::sync::Arc<Loads>,
    state: std::sync::Arc<std::sync::Mutex<Vec<WarmState>>>,
    habits: std::sync::Mutex<Habits>,
    habits_dirty: AtomicBool,
    last_used: std::sync::Mutex<Vec<Option<Duration>>>,
}

impl Warmer {
    /// `models`: (id, files) in the scheduler's order.
    pub fn new(cfg: crate::sched::WarmConfig, models: Vec<(String, Vec<PathBuf>)>) -> Warmer {
        use std::sync::{Arc, Mutex};
        let habits = cfg
            .state_file
            .as_deref()
            .map(Habits::load)
            .unwrap_or_default();
        let state = Arc::new(Mutex::new(
            models
                .iter()
                .map(|(id, f)| WarmState {
                    id: id.clone(),
                    files: f.len(),
                    ..WarmState::default()
                })
                .collect::<Vec<_>>(),
        ));
        let files: Vec<Vec<PathBuf>> = models.iter().map(|(_, f)| f.clone()).collect();
        let stop = Arc::new(AtomicBool::new(false));
        let loading = Arc::new(Loads::default());
        let n = files.len();
        let tx = if cfg.enabled {
            let (tx, rx) = std::sync::mpsc::channel::<usize>();
            let (st, fl, sp, ld) = (state.clone(), files.clone(), stop.clone(), loading.clone());
            let reserve = cfg.reserve_free_gib << 30;
            let spawned = std::thread::Builder::new()
                .name("konyok-warm".into())
                .spawn(move || {
                    while let Ok(i) = rx.recv() {
                        ld.wait_for_none();
                        sp.store(false, Ordering::Relaxed);
                        if let Ok(mut g) = st.lock() {
                            g[i].queued = false;
                            g[i].warming = true;
                        }
                        let rep = warm(&fl[i], reserve, &sp);
                        let (c, t) = cached(&fl[i]);
                        if rep.read == 0 && rep.low_memory {
                            tracing::debug!(
                                cached_gb = c as f64 / 1e9,
                                "warm pass: no free memory above the reserve"
                            );
                        } else {
                            tracing::info!(
                                model = %st.lock().map(|g| g[i].id.clone()).unwrap_or_default(),
                                read_gb = rep.read as f64 / 1e9,
                                secs = rep.secs,
                                cached_gb = c as f64 / 1e9,
                                total_gb = t as f64 / 1e9,
                                low_memory = rep.low_memory,
                                stopped = rep.stopped,
                                "warm pass"
                            );
                        }
                        if let Ok(mut g) = st.lock() {
                            g[i].warming = false;
                            g[i].cached = c;
                            g[i].total = t;
                            g[i].measured_unix = unix_now();
                            g[i].last = Some(rep);
                        }
                    }
                });
            spawned.ok().map(|_| tx)
        } else {
            None
        };
        Warmer {
            cfg,
            files,
            tx: Mutex::new(tx),
            stop,
            loading,
            state,
            habits: Mutex::new(habits),
            habits_dirty: AtomicBool::new(false),
            last_used: Mutex::new(vec![None; n]),
        }
    }

    pub fn files(&self, i: usize) -> &[PathBuf] {
        &self.files[i]
    }

    /// Queue a warm pass of model `i` (once; a queued or running pass is not repeated).
    pub fn request(&self, i: usize) -> bool {
        if self.files.get(i).is_none_or(|f| f.is_empty()) {
            return false;
        }
        if let Ok(mut g) = self.state.lock() {
            if g[i].queued || g[i].warming {
                return false;
            }
            g[i].queued = true;
        }
        let sent = self
            .tx
            .lock()
            .ok()
            .and_then(|t| t.as_ref().map(|t| t.send(i).is_ok()))
            .unwrap_or(false);
        if !sent && let Ok(mut g) = self.state.lock() {
            g[i].queued = false;
        }
        sent
    }

    /// Stop the pass running now (a load starts).
    pub fn interrupt(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Measure model `i`'s cached bytes now (blocking: `mincore` over its files).
    pub fn measure(&self, i: usize) -> (u64, u64) {
        let (c, t) = cached(&self.files[i]);
        if let Ok(mut g) = self.state.lock() {
            g[i].cached = c;
            g[i].total = t;
            g[i].measured_unix = unix_now();
        }
        (c, t)
    }

    /// A request for model `i` (`id`) arrived: habits and recency.
    pub fn record_use(&self, i: usize, id: &str, now: Duration) {
        if let Ok(mut l) = self.last_used.lock()
            && let Some(x) = l.get_mut(i)
        {
            *x = Some(now);
        }
        if self.cfg.habits
            && let Ok(mut h) = self.habits.lock()
        {
            h.record(id, unix_now());
            self.habits_dirty.store(true, Ordering::Relaxed);
        }
    }

    /// Models worth keeping warm now, of those not resident (`hot[i]` false): used within
    /// `keep_warm_s`, or a habit of this hour or the next.
    pub fn due(&self, hot: &[bool], now: Duration) -> Vec<usize> {
        let keep = Duration::from_secs(self.cfg.keep_warm_s);
        let recent: Vec<bool> = self
            .last_used
            .lock()
            .map(|l| {
                l.iter()
                    .map(|t| t.is_some_and(|t| now.saturating_sub(t) <= keep))
                    .collect()
            })
            .unwrap_or_default();
        let likely: Vec<String> = if self.cfg.habits {
            let h = local_hour(unix_now());
            self.habits
                .lock()
                .map(|hb| {
                    let mut v = hb.likely(h, self.cfg.habit_min_share);
                    v.extend(hb.likely(h + 1, self.cfg.habit_min_share));
                    v
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let ids: Vec<String> = self
            .state
            .lock()
            .map(|g| g.iter().map(|s| s.id.clone()).collect())
            .unwrap_or_default();
        (0..self.files.len())
            .filter(|&i| !hot.get(i).copied().unwrap_or(false))
            .filter(|&i| {
                recent.get(i).copied().unwrap_or(false)
                    || ids.get(i).is_some_and(|id| likely.contains(id))
            })
            .collect()
    }

    /// Write the habits to `state_file` if they changed.
    pub fn save_habits(&self) {
        if let Some(p) = self.cfg.state_file.as_deref()
            && self.habits_dirty.swap(false, Ordering::Relaxed)
            && let Ok(h) = self.habits.lock()
        {
            h.save(p);
        }
    }

    pub fn status(&self) -> serde_json::Value {
        let states = self.state.lock().map(|g| g.clone()).unwrap_or_default();
        let h = local_hour(unix_now());
        let (likely_now, likely_next) = self
            .habits
            .lock()
            .map(|hb| {
                (
                    hb.likely(h, self.cfg.habit_min_share),
                    hb.likely(h + 1, self.cfg.habit_min_share),
                )
            })
            .unwrap_or_default();
        serde_json::json!({
            "enabled": self.cfg.enabled,
            "reserve_free_gib": self.cfg.reserve_free_gib,
            "free_gb": free_bytes() as f64 / 1e9,
            "models": states,
            "habits": {"hour": h, "likely_now": likely_now, "likely_next_hour": likely_next},
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the files of `dir` live only in memory, so nothing can drop them from the cache.
    fn in_memory(dir: &Path) -> bool {
        #[cfg(target_os = "linux")]
        {
            rustix::fs::statfs(dir).unwrap().f_type as i64 == libc::TMPFS_MAGIC
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = dir;
            false
        }
    }

    /// Evict `files` until at most `kept` bytes are cached, for at most ten seconds: pages just
    /// written can still be on their way to the disk. Returns what is cached then.
    fn evicted(files: &[PathBuf], kept: u64) -> u64 {
        let start = Instant::now();
        loop {
            evict(files);
            let left = cached(files).0;
            if left <= kept || start.elapsed().as_secs() >= 10 {
                return left;
            }
            konyok_core::clock::pause(std::time::Duration::from_millis(50));
        }
    }

    /// A file just read is cached, after `evict` it is not, and `warm` brings it back. A reserve
    /// above the free memory reads nothing. With the temporary directory in memory `evict` keeps
    /// the file, and the test checks that instead.
    #[test]
    fn split_gguf_shards_are_found_and_the_page_cache_is_measured_warmed_and_evicted() {
        let d = std::env::temp_dir().join(format!("konyok-warm-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for k in 1..=3 {
            std::fs::write(d.join(format!("M-UD-Q4-{k:05}-of-00003.gguf")), b"x").unwrap();
        }
        std::fs::write(d.join("single.gguf"), vec![7u8; 1 << 20]).unwrap();
        let s = shards(&d.join("M-UD-Q4-00001-of-00003.gguf"));
        assert_eq!(s.len(), 3);
        assert!(s[2].ends_with("M-UD-Q4-00003-of-00003.gguf"));
        assert_eq!(shards(&d.join("single.gguf")).len(), 1);
        let one = vec![d.join("single.gguf")];
        let _ = std::fs::read(&one[0]).unwrap();
        let (c, t) = cached(&one);
        assert_eq!((c, t), (1 << 20, 1 << 20));
        let kept = if in_memory(&d) { 1 << 20 } else { 0 };
        if kept > 0 {
            eprintln!("{} is in memory: eviction must keep the file", d.display());
        }
        let left = evicted(&one, kept);
        assert_eq!(left, kept, "cached after evict in {}", d.display());
        let r = warm(&one, 0, &AtomicBool::new(false));
        assert_eq!((r.read, r.total), ((1 << 20) - kept, 1 << 20));
        assert_eq!(cached(&one).0, 1 << 20);
        let r = warm(&one, 0, &AtomicBool::new(false));
        assert_eq!((r.read, r.cached_before), (0, 1 << 20));
        assert_eq!(evicted(&one, kept), kept);
        let r = warm(&one, u64::MAX, &AtomicBool::new(false));
        assert_eq!((r.low_memory, r.read), (kept == 0, 0));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Ten days later the old counts weigh 0.9^10.
    #[test]
    fn habits_decay_and_pick_the_hours_models() {
        let mut h = Habits::default();
        let t0 = 1_800_000_000i64;
        let hour = local_hour(t0);
        for _ in 0..8 {
            h.record("model-a", t0);
        }
        for _ in 0..2 {
            h.record("model-b", t0);
        }
        h.record("model-c", t0);
        assert_eq!(
            h.likely(hour, 0.15),
            vec!["model-a".to_string(), "model-b".to_string()]
        );
        assert_eq!(h.likely(hour, 0.5), vec!["model-a".to_string()]);
        assert!(h.likely(hour + 1, 0.1).is_empty());
        h.record("model-b", t0 + 10 * 86_400);
        let v = &h.counts["model-a"];
        assert!((v[hour] - 8.0 * 0.9f64.powi(10)).abs() < 1e-9);
    }
}
