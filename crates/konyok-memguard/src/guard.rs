// SPDX-License-Identifier: Apache-2.0

//! [`MemGuard`]: the process-wide admission control in front of every big allocation.

use crate::admit::{self, Budget};
use crate::ledger::{self, Ledger, Row};
use crate::pressure::{self, PressureLevel};
use crate::sys::{OsProbe, SystemMemory, SystemProbe};
use konyok_core::{Bytes, Error, ErrorKind, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Every refusal of the guard starts with this (the registry tells a system shortage from a pool
/// budget shortage by it: the former may be solved by evicting models of any RAM pool).
pub const SYSTEM_SHORTAGE: &str = "system memory guard";

/// Whether allocations in `pool` take the machine's RAM: `host` (every CPU backend) and Metal
/// (unified memory). A discrete GPU's VRAM (`cuda:0`) is the pool budget's business.
pub fn counts_against_ram(pool: &str) -> bool {
    pool == "host" || pool == "cpu" || pool == "flex" || pool.starts_with("metal")
}

fn is_gpu(pool: &str) -> bool {
    pool.starts_with("metal")
}

/// This process's Metal working set: `recommendedMaxWorkingSetSize` and `currentAllocatedSize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuWorkingSet {
    pub recommended_max: Bytes,
    pub allocated: Bytes,
}

static GPU_PROBE: OnceLock<fn() -> Option<GpuWorkingSet>> = OnceLock::new();

/// Install the Metal working-set query (the native Metal backend does, at device open).
pub fn set_gpu_probe(f: fn() -> Option<GpuWorkingSet>) {
    let _ = GPU_PROBE.set(f);
}

fn gpu_working_set() -> Option<(Bytes, Bytes)> {
    GPU_PROBE
        .get()
        .and_then(|f| f())
        .map(|w| (w.recommended_max, w.allocated))
}

/// How much RAM is kept free for the OS and other apps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reserve {
    Fixed(Bytes),
    /// A share of physical RAM (0..=100).
    Percent(f64),
}

impl Reserve {
    pub fn resolve(self, total: Bytes) -> Bytes {
        match self {
            Reserve::Fixed(b) => b,
            Reserve::Percent(p) => Bytes((total.0 as f64 * (p / 100.0)).round() as u64),
        }
    }
}

/// Parse a reserve: `16G` / `16GiB` / `16GB`, `8192M` / `8192MiB`, `12%`, `0`; a bare number is
/// GiB.
pub fn parse_reserve(s: &str) -> Result<Reserve> {
    let t = s.trim();
    let bad = || {
        Error::InvalidInput(format!(
            "memory reserve {s:?}: expected e.g. 16G, 8192M, 12% or 0"
        ))
    };
    if let Some(p) = t.strip_suffix('%') {
        let v: f64 = p.trim().parse().map_err(|_| bad())?;
        if !(0.0..=90.0).contains(&v) {
            return Err(bad());
        }
        return Ok(Reserve::Percent(v));
    }
    let lower = t.to_ascii_lowercase();
    let split = lower
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(lower.len());
    let (num, unit) = lower.split_at(split);
    let v: f64 = num.parse().map_err(|_| bad())?;
    if !v.is_finite() || v < 0.0 {
        return Err(bad());
    }
    let mul: f64 = match unit.trim() {
        "" | "g" | "gb" | "gib" => (1u64 << 30) as f64,
        "m" | "mb" | "mib" => (1u64 << 20) as f64,
        "t" | "tb" | "tib" => (1u64 << 40) as f64,
        _ => return Err(bad()),
    };
    Ok(Reserve::Fixed(Bytes((v * mul).round() as u64)))
}

/// The guard's configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardConfig {
    /// `KONYOK_MEM_GUARD=off` turns admission off (allocations are still recorded in the ledger).
    pub enabled: bool,
    /// `None`: `max(8 GiB, 10 % of RAM)`.
    pub reserve: Option<Reserve>,
    /// Allocations below this are recorded but not checked (default 64 MiB): KV pages and
    /// checkpoints must not pay a syscall and a file lock each.
    pub min_check: Bytes,
    /// The ledger file; `None` = this process only.
    pub ledger: Option<PathBuf>,
    /// This process in the ledger.
    pub label: String,
}

fn default_label() -> String {
    let mut args = std::env::args();
    let exe = args
        .next()
        .map(|a| {
            std::path::Path::new(&a)
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or(a)
        })
        .unwrap_or_else(|| "?".into());
    match args.next().filter(|a| !a.starts_with('-')) {
        Some(sub) => format!("{exe}:{sub}"),
        None => exe,
    }
}

impl Default for GuardConfig {
    fn default() -> Self {
        GuardConfig {
            enabled: true,
            reserve: None,
            min_check: Bytes::mib(64),
            ledger: ledger::default_path(),
            label: default_label(),
        }
    }
}

impl GuardConfig {
    /// The defaults with `KONYOK_MEM_GUARD`, `KONYOK_MEM_RESERVE`, `KONYOK_MEM_GUARD_MIN_MIB`
    /// and `KONYOK_MEM_LEDGER` (`off` = no ledger) applied. A malformed value is an error.
    pub fn from_env() -> Result<GuardConfig> {
        let mut c = GuardConfig::default();
        let m = konyok_config::section::<konyok_config::fixed::Mem>();
        let set = |v: &Option<String>| v.clone().filter(|v| !v.trim().is_empty());
        c.enabled = m.guard;
        if let Some(v) = set(&m.reserve) {
            c.reserve = Some(parse_reserve(&v)?);
        }
        if let Some(v) = m.guard_min_mib {
            c.min_check = Bytes::mib(v);
        }
        if set(&m.ledger).is_some_and(|v| v.eq_ignore_ascii_case("off")) {
            c.ledger = None;
        }
        Ok(c)
    }
}

#[derive(Debug)]
struct Held {
    owner: String,
    pool: String,
    bytes: Bytes,
    /// The bytes still to come: all of them at first, none once the allocation finished.
    coming: Bytes,
    /// What the machine had available when the bytes were admitted. `None`: it was not asked.
    before: Option<Bytes>,
}

#[derive(Debug, Default)]
struct Own {
    tickets: BTreeMap<u64, Held>,
    next: u64,
    /// What the ledger row says now (planned, in flight).
    published: (Bytes, Bytes),
}

impl Own {
    fn planned(&self) -> Bytes {
        self.tickets
            .values()
            .fold(Bytes::ZERO, |a, h| a.saturating_add(h.bytes))
    }
    fn inflight(&self) -> Bytes {
        self.tickets
            .values()
            .fold(Bytes::ZERO, |a, h| a.saturating_add(h.coming))
    }
}

/// A process's pending: what it planned and the OS does not show, at most what is still loading.
fn pending_of(planned: Bytes, inflight: Bytes, footprint: Option<Bytes>) -> Bytes {
    admit::pending(planned, footprint).min(inflight)
}

/// The process-wide guard (see the crate docs). Cheap to share (`Arc`).
pub struct MemGuard {
    cfg: GuardConfig,
    probe: Arc<dyn SystemProbe>,
    ledger: Option<Ledger>,
    pid: u32,
    start: u64,
    own: Mutex<Own>,
    ledger_warned: AtomicBool,
}

impl fmt::Debug for MemGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemGuard")
            .field("cfg", &self.cfg)
            .field("probe", &self.probe)
            .finish()
    }
}

/// A process in the ledger, for `/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerRow {
    pub pid: u32,
    pub label: String,
    pub planned: Bytes,
    #[serde(default)]
    pub footprint: Option<Bytes>,
    /// Planned but not yet visible to the OS.
    pub pending: Bytes,
}

/// The guard as `/status` shows it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardStatus {
    pub enabled: bool,
    pub reserve: Bytes,
    pub min_check: Bytes,
    pub pressure: PressureLevel,
    /// This process's planned footprint.
    pub planned: Bytes,
    /// The budget a new host allocation would see now.
    #[serde(default)]
    pub budget: Option<Budget>,
    #[serde(default)]
    pub ledger: Option<String>,
    #[serde(default)]
    pub processes: Vec<LedgerRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn shortage(msg: String) -> Error {
    Error::OutOfMemory(format!("{SYSTEM_SHORTAGE}: {msg}"))
}

static GLOBAL: OnceLock<Arc<MemGuard>> = OnceLock::new();

impl MemGuard {
    /// A guard over `probe` (tests pass a simulated machine).
    pub fn new(cfg: GuardConfig, probe: Arc<dyn SystemProbe>) -> Arc<MemGuard> {
        let pid = probe.own_pid();
        let start = probe.process(pid).and_then(|p| p.start).unwrap_or(0);
        let ledger = cfg.ledger.clone().map(Ledger::at);
        Arc::new(MemGuard {
            cfg,
            probe,
            ledger,
            pid,
            start,
            own: Mutex::new(Own::default()),
            ledger_warned: AtomicBool::new(false),
        })
    }

    /// The process's guard: the one [`install_global`](Self::install_global) set, else one from
    /// the environment over the real OS (a malformed environment value is logged and the
    /// default used, the CLI validates it before).
    pub fn global() -> Arc<MemGuard> {
        GLOBAL
            .get_or_init(|| {
                let cfg = GuardConfig::from_env().unwrap_or_else(|e| {
                    tracing::warn!(%e, "memory guard: bad environment, using the defaults");
                    GuardConfig::default()
                });
                MemGuard::new(cfg, Arc::new(OsProbe))
            })
            .clone()
    }

    /// Make `cfg` the process's guard (the CLI does, from `--mem-reserve` and the environment,
    /// before any load). A second call keeps the first guard.
    pub fn install_global(cfg: GuardConfig) -> Arc<MemGuard> {
        let mut fresh = Some(cfg);
        let g = GLOBAL
            .get_or_init(|| MemGuard::new(fresh.take().unwrap_or_default(), Arc::new(OsProbe)))
            .clone();
        if let Some(c) = fresh
            && c != g.cfg
        {
            tracing::warn!("memory guard already installed; keeping its configuration");
        }
        g
    }

    pub fn config(&self) -> &GuardConfig {
        &self.cfg
    }

    fn own(&self) -> MutexGuard<'_, Own> {
        self.own.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn warn_ledger(&self, e: &Error) {
        if !self.ledger_warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(%e, "memory guard: the ledger is not usable; other konyok processes are not seen");
        }
    }

    fn reserve_for(&self, total: Bytes) -> Bytes {
        self.cfg
            .reserve
            .map(|r| r.resolve(total))
            .unwrap_or_else(|| admit::default_reserve(total))
    }

    /// Whether a ledger row's process still exists (and is the same process).
    fn alive(&self, r: &Row) -> bool {
        if r.pid == self.pid {
            return true;
        }
        match self.probe.process(r.pid) {
            None => false,
            Some(p) => match p.start {
                Some(s) if r.start != 0 => s == r.start,
                _ => true,
            },
        }
    }

    /// Σ pending of the other processes in `rows` (after dropping the stale ones).
    fn others_pending(&self, rows: &mut Vec<Row>) -> (Bytes, bool) {
        let before = rows.len();
        rows.retain(|r| self.alive(r));
        let pending = rows
            .iter()
            .filter(|r| r.pid != self.pid)
            .fold(Bytes::ZERO, |a, r| {
                let fp = self.probe.process(r.pid).and_then(|p| p.footprint);
                a.saturating_add(pending_of(r.planned, r.inflight, fp))
            });
        (pending, rows.len() != before)
    }

    fn set_row(&self, rows: &mut Vec<Row>, planned: Bytes, inflight: Bytes) {
        rows.retain(|r| r.pid != self.pid);
        if planned > Bytes::ZERO {
            rows.push(Row {
                pid: self.pid,
                start: self.start,
                planned,
                inflight,
                label: self.cfg.label.clone(),
            });
        }
    }

    /// Admit `delta` more bytes for `owner` in `pool` on top of what this process holds;
    /// the caller holds `own` and records the bytes when this returns `Ok`.
    fn check(&self, own: &mut Own, owner: &str, pool: &str, delta: Bytes) -> Result<()> {
        if pressure::level() == PressureLevel::Critical {
            return Err(shortage(format!(
                "{owner} needs {delta}, refused while memory pressure is critical (the OS is \
                 short of memory); retry when it eases"
            )));
        }
        let mem = match self.probe.memory() {
            Ok(m) => m,
            Err(e) if e.kind() == ErrorKind::Unsupported => return Ok(()),
            Err(e) => {
                return Err(shortage(format!(
                    "cannot read the system's memory, refusing to allocate {delta} blind: {e}"
                )));
            }
        };
        let planned = own.planned();
        let inflight = own.inflight();
        let fp = self.probe.process(self.pid).and_then(|p| p.footprint);
        let pending_own = pending_of(planned, inflight, fp);
        let reserve = self.reserve_for(mem.total);
        let ws = if is_gpu(pool) {
            gpu_working_set()
        } else {
            None
        };
        let decide = |others: Bytes| {
            Budget::compute(&mem, reserve, others, pending_own, is_gpu(pool), ws)
                .check(owner, delta)
        };
        let after = planned.saturating_add(delta);
        let after_inflight = inflight.saturating_add(delta);
        let verdict = match &self.ledger {
            Some(l) => match l.update(|rows| {
                let (others, cleaned) = self.others_pending(rows);
                match decide(others) {
                    Ok(()) => {
                        self.set_row(rows, after, after_inflight);
                        (Ok(()), true)
                    }
                    Err(m) => (Err(m), cleaned),
                }
            }) {
                Ok(v) => {
                    if v.is_ok() {
                        own.published = (after, after_inflight);
                    }
                    v
                }
                Err(e) => {
                    self.warn_ledger(&e);
                    decide(Bytes::ZERO)
                }
            },
            None => decide(Bytes::ZERO),
        };
        verdict.map_err(|m| {
            tracing::warn!(%owner, %pool, need = %delta, "memory guard refused: {m}");
            shortage(m)
        })
    }

    /// Bring the ledger row up to date after a shrink, when it moved by `min_check` or more (or
    /// to zero).
    fn publish(&self, own: &mut Own) {
        let Some(l) = &self.ledger else { return };
        let (planned, inflight) = (own.planned(), own.inflight());
        let moved = Bytes(
            planned
                .0
                .abs_diff(own.published.0.0)
                .max(inflight.0.abs_diff(own.published.1.0)),
        );
        if moved == Bytes::ZERO || (moved < self.cfg.min_check && planned > Bytes::ZERO) {
            return;
        }
        match l.update(|rows| {
            self.others_pending(rows);
            self.set_row(rows, planned, inflight);
            ((), true)
        }) {
            Ok(()) => own.published = (planned, inflight),
            Err(e) => self.warn_ledger(&e),
        }
    }

    /// Admit `bytes` for `owner` in `pool` (`host`, `metal:0`, `cuda:0`, ...). Pools that do not
    /// take system RAM get an untracked ticket; allocations under `min_check` (or with the guard
    /// off) are recorded without a check. Refusals are `OutOfMemory` errors starting with
    /// [`SYSTEM_SHORTAGE`] that say what is needed, what is free and what is reserved.
    pub fn admit(self: &Arc<Self>, owner: &str, pool: &str, bytes: Bytes) -> Result<Ticket> {
        if !counts_against_ram(pool) {
            return Ok(Ticket::untracked(bytes));
        }
        let mut own = self.own();
        let mut before = None;
        if self.cfg.enabled && bytes >= self.cfg.min_check {
            before = self.probe.memory().ok().map(|memory| memory.available);
            self.check(&mut own, owner, pool, bytes)?;
        }
        own.next += 1;
        let id = own.next;
        own.tickets.insert(
            id,
            Held {
                owner: owner.to_string(),
                pool: pool.to_string(),
                bytes,
                coming: bytes,
                before,
            },
        );
        self.publish(&mut own);
        Ok(Ticket {
            guard: Some(self.clone()),
            id,
            bytes,
        })
    }

    fn resize(&self, id: u64, bytes: Bytes) -> Result<()> {
        let mut own = self.own();
        let (owner, pool, held) = match own.tickets.get(&id) {
            Some(h) => (h.owner.clone(), h.pool.clone(), h.bytes),
            None => return Ok(()),
        };
        if bytes > held {
            let delta = Bytes(bytes.0 - held.0);
            if self.cfg.enabled && delta >= self.cfg.min_check {
                self.check(&mut own, &owner, &pool, delta)?;
            }
        }
        if let Some(h) = own.tickets.get_mut(&id) {
            if h.coming > Bytes::ZERO || held == Bytes::ZERO {
                h.coming = h.coming.saturating_add(bytes.saturating_sub(held));
            }
            h.coming = h.coming.min(bytes);
            h.bytes = bytes;
        }
        self.publish(&mut own);
        Ok(())
    }

    fn settle(&self, id: u64) {
        let now = self.probe.memory().ok().map(|memory| memory.available);
        let mut own = self.own();
        if let Some(h) = own.tickets.get_mut(&id)
            && let (Some(before), Some(now)) = (h.before, now)
        {
            let shown = before.saturating_sub(now);
            h.coming = h.coming.min(h.bytes.saturating_sub(shown));
        }
        self.publish(&mut own);
    }

    fn materialize(&self, id: u64) {
        let mut own = self.own();
        if let Some(h) = own.tickets.get_mut(&id) {
            h.coming = Bytes::ZERO;
        }
        self.publish(&mut own);
    }

    fn release(&self, id: u64) {
        let mut own = self.own();
        own.tickets.remove(&id);
        self.publish(&mut own);
    }

    fn merge(&self, into: u64, from: u64) {
        let mut own = self.own();
        if let Some(h) = own.tickets.remove(&from)
            && let Some(t) = own.tickets.get_mut(&into)
        {
            t.bytes = t.bytes.saturating_add(h.bytes);
            t.coming = t.coming.saturating_add(h.coming);
        }
    }

    /// Whether `bytes` would be admitted in `pool` now, without recording them: for transient
    /// allocations inside memory already admitted elsewhere (a prompt-cache snapshot read back
    /// from disk into a model's own reservation). Always `Ok` with the guard off or for pools
    /// that do not take RAM.
    pub fn fits(&self, owner: &str, pool: &str, bytes: Bytes) -> Result<()> {
        if !self.cfg.enabled || !counts_against_ram(pool) {
            return Ok(());
        }
        if pressure::level() == PressureLevel::Critical {
            return Err(shortage(format!(
                "{owner} needs {bytes}, refused while memory pressure is critical"
            )));
        }
        match self.budget(pool) {
            Ok(b) => b.check(owner, bytes).map_err(shortage),
            Err(e) if e.kind() == ErrorKind::Unsupported => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// What this process has planned in RAM pools.
    pub fn planned(&self) -> Bytes {
        self.own().planned()
    }

    /// The budget a new allocation in `pool` would see now (no ledger write).
    pub fn budget(&self, pool: &str) -> Result<Budget> {
        let mem: SystemMemory = self.probe.memory()?;
        let (planned, inflight) = {
            let o = self.own();
            (o.planned(), o.inflight())
        };
        let fp = self.probe.process(self.pid).and_then(|p| p.footprint);
        let others = match &self.ledger {
            Some(l) => l
                .update(|rows| (self.others_pending(rows).0, false))
                .unwrap_or(Bytes::ZERO),
            None => Bytes::ZERO,
        };
        let ws = if is_gpu(pool) {
            gpu_working_set()
        } else {
            None
        };
        Ok(Budget::compute(
            &mem,
            self.reserve_for(mem.total),
            others,
            pending_of(planned, inflight, fp),
            is_gpu(pool),
            ws,
        ))
    }

    /// For `/status`.
    pub fn status(&self) -> GuardStatus {
        let planned = self.planned();
        let mut st = GuardStatus {
            enabled: self.cfg.enabled,
            reserve: Bytes::ZERO,
            min_check: self.cfg.min_check,
            pressure: pressure::level(),
            planned,
            budget: None,
            ledger: self.ledger.as_ref().map(|l| l.path().display().to_string()),
            processes: Vec::new(),
            error: None,
        };
        match self.budget("host") {
            Ok(b) => {
                st.reserve = b.reserve;
                st.budget = Some(b);
            }
            Err(e) => st.error = Some(e.to_string()),
        }
        if let Some(l) = &self.ledger
            && let Ok(rows) = l.rows()
        {
            st.processes = rows
                .iter()
                .filter(|r| self.alive(r))
                .map(|r| {
                    let fp = self.probe.process(r.pid).and_then(|p| p.footprint);
                    LedgerRow {
                        pid: r.pid,
                        label: r.label.clone(),
                        planned: r.planned,
                        footprint: fp,
                        pending: pending_of(r.planned, r.inflight, fp),
                    }
                })
                .collect();
        }
        st
    }
}

/// Admitted bytes; released (and the ledger updated) on drop.
pub struct Ticket {
    guard: Option<Arc<MemGuard>>,
    id: u64,
    bytes: Bytes,
}

impl fmt::Debug for Ticket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ticket")
            .field("id", &self.id)
            .field("bytes", &self.bytes)
            .field("tracked", &self.guard.is_some())
            .finish()
    }
}

impl Ticket {
    /// A ticket the guard does not track (VRAM pools, tests).
    pub fn untracked(bytes: Bytes) -> Ticket {
        Ticket {
            guard: None,
            id: 0,
            bytes,
        }
    }

    pub fn bytes(&self) -> Bytes {
        self.bytes
    }

    /// Change the admitted amount: shrinking always succeeds, growing by `min_check` or more is
    /// checked like a new admission (the ticket is unchanged on refusal).
    pub fn resize(&mut self, bytes: Bytes) -> Result<()> {
        if let Some(g) = &self.guard {
            g.resize(self.id, bytes)?;
        }
        self.bytes = bytes;
        Ok(())
    }

    /// The allocation should be in memory: from now on only the bytes by which the machine's
    /// available memory has not fallen since they were admitted count as `pending`. A machine that
    /// shows mapped pages late keeps them pending.
    pub fn settle(&mut self) {
        if let Some(g) = &self.guard {
            g.settle(self.id);
        }
    }

    /// The allocation finished (the model is loaded): from now on the OS shows these bytes,
    /// however it counts them (wired, footprint, or mmapped pages it may reclaim), and they are
    /// never `pending` again. Without this a model loaded from mmapped weights, whose clean pages
    /// are not in the footprint, would be counted twice for as long as it stays loaded.
    pub fn materialize(&mut self) {
        if let Some(g) = &self.guard {
            g.materialize(self.id);
        }
    }

    /// Take over `other`'s bytes (no check: they were admitted already).
    pub fn absorb(&mut self, mut other: Ticket) {
        if let (Some(g), Some(og)) = (&self.guard, &other.guard)
            && Arc::ptr_eq(g, og)
        {
            g.merge(self.id, other.id);
            other.guard = None;
        }
        self.bytes = self.bytes.saturating_add(other.bytes);
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if let Some(g) = self.guard.take() {
            g.release(self.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sys::ProcInfo;
    use std::sync::atomic::AtomicU64;

    /// A simulated machine: RAM, what is available, and processes by pid.
    #[derive(Debug)]
    pub(crate) struct Sim {
        pub total: Bytes,
        pub available: AtomicU64,
        pub pid: u32,
        pub procs: Mutex<BTreeMap<u32, ProcInfo>>,
    }

    impl Sim {
        fn new(total_gib: u64, avail_gib: u64, pid: u32) -> Arc<Sim> {
            let s = Arc::new(Sim {
                total: Bytes::gib(total_gib),
                available: AtomicU64::new(Bytes::gib(avail_gib).0),
                pid,
                procs: Mutex::new(BTreeMap::new()),
            });
            s.spawn(pid, 1, Bytes::ZERO);
            s
        }
        fn spawn(&self, pid: u32, start: u64, footprint: Bytes) {
            self.procs.lock().unwrap().insert(
                pid,
                ProcInfo {
                    start: Some(start),
                    footprint: Some(footprint),
                },
            );
        }
        fn kill(&self, pid: u32) {
            self.procs.lock().unwrap().remove(&pid);
        }
        fn set_avail(&self, gib: u64) {
            self.available.store(Bytes::gib(gib).0, Ordering::SeqCst);
        }
    }

    impl SystemProbe for Sim {
        fn memory(&self) -> Result<SystemMemory> {
            let a = Bytes(self.available.load(Ordering::SeqCst));
            Ok(SystemMemory {
                total: self.total,
                available: a,
                free: a,
                wired: Bytes::ZERO,
                compressed: Bytes::ZERO,
                wire_limit: None,
            })
        }
        fn process(&self, pid: u32) -> Option<ProcInfo> {
            self.procs.lock().unwrap().get(&pid).copied()
        }
        fn own_pid(&self) -> u32 {
            self.pid
        }
    }

    fn ledger_path(name: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "konyok-memguard-{name}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ))
    }

    fn cfg(reserve_gib: u64, ledger: Option<PathBuf>) -> GuardConfig {
        GuardConfig {
            enabled: true,
            reserve: Some(Reserve::Fixed(Bytes::gib(reserve_gib))),
            min_check: Bytes::mib(64),
            ledger,
            label: "test".into(),
        }
    }

    #[test]
    fn reserve_strings_parse() {
        assert_eq!(
            parse_reserve("16G").unwrap(),
            Reserve::Fixed(Bytes::gib(16))
        );
        assert_eq!(
            parse_reserve("16 GiB").unwrap(),
            Reserve::Fixed(Bytes::gib(16))
        );
        assert_eq!(
            parse_reserve("8192M").unwrap(),
            Reserve::Fixed(Bytes::gib(8))
        );
        assert_eq!(parse_reserve("12").unwrap(), Reserve::Fixed(Bytes::gib(12)));
        assert_eq!(parse_reserve("0").unwrap(), Reserve::Fixed(Bytes::ZERO));
        assert_eq!(
            parse_reserve("1.5g").unwrap(),
            Reserve::Fixed(Bytes::mib(1536))
        );
        assert_eq!(parse_reserve("12%").unwrap(), Reserve::Percent(12.0));
        assert_eq!(
            Reserve::Percent(10.0).resolve(Bytes::gib(500)),
            Bytes::gib(50)
        );
        for bad in ["", "x", "-1G", "12q", "95%", "G"] {
            assert!(parse_reserve(bad).is_err(), "{bad}");
        }
    }

    /// The room is available − reserve − pending (GiB), where pending is what our tickets in flight
    /// have not materialized yet:
    /// - 30 − 8 = 22 at first; after `a` (12, nothing materialized) 10 are left;
    /// - once the footprint shows the 12 and 18 are available, still 10 are left;
    /// - `b` stops counting once materialized, even when the footprint does not show it (mmapped
    ///   weights), but `a` is in flight until it is too: 18 − 8 − 12 < 0.
    ///
    /// Small allocations are recorded but never refused, and VRAM pools are not the guard's
    /// business.
    #[test]
    fn admission_keeps_the_reserve_and_counts_own_pending() {
        let _g = pressure::test_lock();
        let sim = Sim::new(48, 30, 100);
        let g = MemGuard::new(cfg(8, None), sim.clone());
        let a = g.admit("bonsai", "metal:0", Bytes::gib(12)).unwrap();
        let e = g.admit("qwen", "host", Bytes::gib(11)).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::OutOfMemory);
        let msg = e.to_string();
        assert!(msg.contains(SYSTEM_SHORTAGE), "{msg}");
        assert!(msg.contains("qwen needs 11.00 GiB"), "{msg}");
        assert!(msg.contains("8.00 GiB kept in reserve"), "{msg}");
        sim.spawn(100, 1, Bytes::gib(12));
        sim.set_avail(18);
        assert!(g.admit("qwen", "host", Bytes::gib(11)).is_err());
        let b = g.admit("qwen", "host", Bytes::gib(10)).unwrap();
        assert_eq!(g.planned(), Bytes::gib(22));
        sim.spawn(100, 1, Bytes::ZERO);
        let mut b = b;
        assert!(g.admit("x", "host", Bytes::gib(1)).is_err());
        b.materialize();
        assert!(g.admit("x", "host", Bytes::gib(1)).is_err());
        let mut a = a;
        a.materialize();
        let x = g.admit("x", "host", Bytes::gib(10)).unwrap();
        drop(x);
        let small = g.admit("kv-page", "host", Bytes::mib(32)).unwrap();
        assert_eq!(g.planned(), Bytes::gib(22).saturating_add(Bytes::mib(32)));
        drop((a, b, small));
        assert_eq!(g.planned(), Bytes::ZERO);
        let v = g.admit("big", "cuda:0", Bytes::gib(4000)).unwrap();
        assert_eq!(v.bytes(), Bytes::gib(4000));
        assert_eq!(g.planned(), Bytes::ZERO);
    }

    /// 40 available, 8 in reserve, 20 admitted. What the machine shows of the 20 no longer counts as
    /// pending, the rest does: either way 12 are left for others.
    #[test]
    fn a_settled_allocation_counts_what_the_machine_does_not_show() {
        let _g = pressure::test_lock();
        for shown in [0, 5, 20] {
            let sim = Sim::new(64, 40, 7);
            let g = MemGuard::new(cfg(8, None), sim.clone());
            let mut model = g.admit("m", "host", Bytes::gib(20)).unwrap();
            sim.set_avail(40 - shown);
            model.settle();
            assert!(g.fits("m", "host", Bytes::gib(13)).is_err(), "{shown}");
            g.fits("m", "host", Bytes::gib(12)).unwrap();
        }
    }

    /// Shrinking to the measured size frees the rest of the estimate; growing past the headroom is
    /// refused and leaves the ticket alone.
    #[test]
    fn resize_and_absorb() {
        let _g = pressure::test_lock();
        let sim = Sim::new(64, 40, 7);
        let g = MemGuard::new(cfg(8, None), sim.clone());
        let mut t = g.admit("m", "host", Bytes::gib(10)).unwrap();
        t.resize(Bytes::gib(4)).unwrap();
        assert_eq!(g.planned(), Bytes::gib(4));
        assert!(t.resize(Bytes::gib(40)).is_err());
        assert_eq!(t.bytes(), Bytes::gib(4));
        t.resize(Bytes::gib(20)).unwrap();
        let extra = g.admit("m", "host", Bytes::gib(2)).unwrap();
        t.absorb(extra);
        assert_eq!(t.bytes(), Bytes::gib(22));
        assert_eq!(g.planned(), Bytes::gib(22));
        drop(t);
        assert_eq!(g.planned(), Bytes::ZERO);
    }

    /// One machine, two engine processes sharing the ledger file: serve (pid 1) and bench (pid 2),
    /// in GiB:
    /// - serve starts a load of 20 that the OS does not show yet; bench sees it pending: 36 − 8 −
    ///   20 = 8;
    /// - 15 of it become resident: 21 − 8 − 5 pending = 8;
    /// - serve's next load sees the bench's 8 pending (its footprint is still 0);
    /// - serve crashes (its tickets are never dropped): its row is stale and dropped by the next
    ///   taker.
    #[test]
    fn the_ledger_makes_processes_see_each_other() {
        let _g = pressure::test_lock();
        let path = ledger_path("cross");
        let sim1 = Sim::new(48, 36, 1);
        let g1 = MemGuard::new(cfg(8, Some(path.clone())), sim1.clone());
        let sim2 = Arc::new(Sim {
            total: sim1.total,
            available: AtomicU64::new(sim1.available.load(Ordering::SeqCst)),
            pid: 2,
            procs: Mutex::new(BTreeMap::new()),
        });
        sim2.spawn(2, 5, Bytes::ZERO);
        sim2.spawn(1, 1, Bytes::ZERO);
        sim1.spawn(2, 5, Bytes::ZERO);
        let g2 = MemGuard::new(cfg(8, Some(path.clone())), sim2.clone());
        let serve = g1.admit("deepseek", "host", Bytes::gib(20)).unwrap();
        let e = g2.admit("bench", "metal:0", Bytes::gib(9)).unwrap_err();
        assert!(e.to_string().contains("by other konyok processes"), "{e}");
        let st = g2.status();
        assert_eq!(st.processes.len(), 1);
        assert_eq!(st.processes[0].pid, 1);
        assert_eq!(st.processes[0].pending, Bytes::gib(20));
        sim2.spawn(1, 1, Bytes::gib(15));
        sim2.set_avail(21);
        assert!(g2.admit("bench", "metal:0", Bytes::gib(9)).is_err());
        let b = g2.admit("bench", "metal:0", Bytes::gib(8)).unwrap();
        sim1.set_avail(21);
        sim1.spawn(1, 1, Bytes::gib(15));
        assert!(g1.admit("kv", "host", Bytes::gib(1)).is_err());
        drop(b);
        let kv = g1.admit("kv", "host", Bytes::gib(1)).unwrap();
        sim2.kill(1);
        sim2.set_avail(36);
        let b = g2.admit("bench", "metal:0", Bytes::gib(27)).unwrap();
        let rows = Ledger::at(&path).rows().unwrap();
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0].pid, 2);
        assert_eq!(rows[0].planned, Bytes::gib(27));
        drop(b);
        std::mem::forget((serve, kv));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn critical_pressure_refuses_big_allocations() {
        let _g = pressure::test_lock();
        let sim = Sim::new(48, 40, 3);
        let g = MemGuard::new(cfg(8, None), sim);
        pressure::publish(
            PressureLevel::Critical,
            std::time::Duration::from_secs(3600),
        );
        let e = g.admit("m", "host", Bytes::gib(1)).unwrap_err();
        assert!(e.to_string().contains("pressure is critical"), "{e}");
        assert!(g.admit("page", "host", Bytes::mib(1)).is_ok());
        pressure::publish(PressureLevel::Normal, std::time::Duration::from_secs(3600));
        assert!(g.admit("m", "host", Bytes::gib(1)).is_ok());
    }

    #[test]
    fn a_disabled_guard_records_but_never_refuses() {
        let _g = pressure::test_lock();
        let sim = Sim::new(16, 2, 9);
        let g = MemGuard::new(
            GuardConfig {
                enabled: false,
                ..cfg(8, None)
            },
            sim,
        );
        let t = g.admit("m", "host", Bytes::gib(100)).unwrap();
        assert_eq!(g.planned(), Bytes::gib(100));
        drop(t);
    }

    /// Also refuses more than the machine has. Skipped on an OS without a memory query.
    #[test]
    fn the_real_os_admits_a_small_load() {
        let _g = pressure::test_lock();
        let g = MemGuard::new(
            GuardConfig {
                reserve: Some(Reserve::Fixed(Bytes::ZERO)),
                ledger: None,
                ..GuardConfig::default()
            },
            Arc::new(OsProbe),
        );
        if g.budget("host").is_err() {
            return;
        }
        let t = g.admit("tiny", "host", Bytes::mib(100)).unwrap();
        g.fits("restore", "host", Bytes::mib(100)).unwrap();
        assert!(g.fits("restore", "host", Bytes::gib(1 << 20)).is_err());
        assert!(g.fits("vram", "cuda:0", Bytes::gib(1 << 20)).is_ok());
        assert!(g.status().budget.unwrap().total.0 > 0);
        drop(t);
        let e = g.admit("huge", "host", Bytes::gib(1 << 20)).unwrap_err();
        assert!(e.to_string().contains("needs"), "{e}");
    }
}
