// SPDX-License-Identifier: Apache-2.0

//! Memory budgets and reservations (ARCHITECTURE.md §8.1).
//!
//! Every allocation site **reserves before allocating**: [`MemoryManager::reserve`] either returns
//! a [`Reservation`] (released on drop) or fails with `OutOfMemory`; the caller (the model registry)
//! then asks the configured [`MemoryPolicy`] plugin whether to refuse or to evict idle models.
//!
//! A pool's limit at the moment of a reservation is
//!
//! ```text
//! cap = min(budget, probe.free + probe.ours − reserve)      (pools with a live probe, e.g. cuda:0)
//! cap = budget                                             (pools without one: host, metal:0)
//! ```
//!
//! where `probe.free` is the device-wide free memory (`cuMemGetInfo`: other processes' allocations,
//! such as the llama-swap backbone, are not free) and `probe.ours` what this process's allocator
//! already holds on the device (it is not free, but it is ours to account). A reservation fits when
//! `held + bytes <= cap`. The probe is read at **every** reservation, so a foreign process that
//! grows makes the next reservation refuse instead of the allocator hitting OOM.
//!
//! A manager built [`with_guard`](MemoryManager::with_guard) also asks the system memory guard
//! ([`konyok_memguard::MemGuard`], docs/memory-guard.md) for every reservation in a pool that takes
//! the machine's RAM (`host`, `metal:*`): the pool budgets are what *this* engine may use, the
//! guard is what the *machine* can still give (real OS headroom, minus what other konyok processes
//! have planned, minus the reserve for the OS and the GUI). The reservation carries the guard's
//! ticket, so resizing and dropping it keep the cross-process ledger right.

use konyok_backend::DeviceMemory;
use konyok_core::{Bytes, Error, ErrorKind, Plugin, Result, declare_registry, register};
use konyok_memguard::{GuardStatus, MemGuard, Ticket};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// A memory pool: `host` or `<backend>:<index>` (e.g. `cuda:0`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PoolId(pub String);

impl PoolId {
    pub fn host() -> Self {
        PoolId("host".into())
    }
}

impl fmt::Display for PoolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A live view of a pool's device memory (the CUDA plugin's `cuMemGetInfo` plus the allocator
/// usage of the device this process opened). Tests substitute a fake to simulate other processes.
pub trait PoolProbe: Send + Sync + fmt::Debug {
    /// `free`: device-wide free bytes now; `allocator_reserved`: what this process's allocator
    /// holds on the device; `total`: device size.
    fn probe(&self) -> Result<DeviceMemory>;
}

/// How a pool is limited.
#[derive(Debug, Clone, Default)]
pub struct PoolConfig {
    /// Static budget (configured, or the device total minus `reserve`).
    pub budget: Bytes,
    /// Headroom kept free on the device (desktop, CUDA context, fragmentation); applied to the
    /// live probe.
    pub reserve: Bytes,
    /// Live device memory, read at every reservation.
    pub probe: Option<Arc<dyn PoolProbe>>,
}

#[derive(Debug, Default)]
struct PoolState {
    cfg: PoolConfig,
    /// owner -> bytes held
    held: BTreeMap<String, Bytes>,
}

impl PoolState {
    fn used(&self) -> Bytes {
        self.held
            .values()
            .fold(Bytes::ZERO, |a, b| a.saturating_add(*b))
    }

    /// The pool's limit right now (see the module docs) and the live reading it used.
    fn cap(&self, pool: &PoolId) -> Result<(Bytes, Option<DeviceMemory>)> {
        let Some(probe) = &self.cfg.probe else {
            return Ok((self.cfg.budget, None));
        };
        let live = probe.probe().map_err(|e| {
            Error::OutOfMemory(format!(
                "{pool}: live memory query failed, refusing to allocate blind: {e}"
            ))
        })?;
        let live_cap = live
            .free
            .saturating_add(live.allocator_reserved)
            .saturating_sub(self.cfg.reserve);
        Ok((self.cfg.budget.min(live_cap), Some(live)))
    }
}

#[derive(Debug, Default)]
struct Inner {
    pools: BTreeMap<PoolId, PoolState>,
    guard: Option<Arc<MemGuard>>,
}

/// Tracks budgets and holdings per pool. Cheap to clone (shared).
#[derive(Debug, Clone, Default)]
pub struct MemoryManager {
    inner: Arc<Mutex<Inner>>,
}

/// A held amount; released on drop.
#[derive(Debug)]
pub struct Reservation {
    mm: MemoryManager,
    pool: PoolId,
    owner: String,
    bytes: Bytes,
    /// The system guard's admission (managers with a guard, RAM pools).
    ticket: Option<Ticket>,
}

impl Reservation {
    pub fn bytes(&self) -> Bytes {
        self.bytes
    }
    pub fn pool(&self) -> &PoolId {
        &self.pool
    }
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// Change the held amount: shrinking always succeeds; growing is a reservation of the
    /// difference (`OutOfMemory` when it does not fit; the reservation is then unchanged).
    pub fn resize(&mut self, bytes: Bytes) -> Result<()> {
        let mut g = self.mm.lock()?;
        let p = g
            .pools
            .get_mut(&self.pool)
            .ok_or_else(|| Error::Internal(format!("memory pool {} vanished", self.pool)))?;
        if bytes > self.bytes {
            let extra = Bytes(bytes.0 - self.bytes.0);
            MemoryManager::check_fits(&self.pool, p, &self.owner, extra)?;
            if let Some(t) = self.ticket.as_mut() {
                t.resize(bytes)?;
            }
            let h = p.held.entry(self.owner.clone()).or_default();
            *h = h.saturating_add(extra);
        } else {
            if let Some(t) = self.ticket.as_mut() {
                t.resize(bytes)?;
            }
            let less = Bytes(self.bytes.0 - bytes.0);
            if let Some(h) = p.held.get_mut(&self.owner) {
                *h = h.saturating_sub(less);
                if *h == Bytes::ZERO {
                    p.held.remove(&self.owner);
                }
            }
        }
        self.bytes = bytes;
        Ok(())
    }

    /// Stop counting these bytes against this process's plan in the system memory guard (the
    /// pool accounting stays): for memory another process holds once it is up (a supervised
    /// llama.cpp child, a model inside a router peer), whose footprint is that process's.
    pub fn release_guard(&mut self) {
        self.ticket = None;
    }

    /// The allocation behind this reservation finished (a model is loaded): the system memory
    /// guard stops counting it as pending ([`konyok_memguard::Ticket::materialize`]).
    pub fn materialize(&mut self) {
        if let Some(t) = self.ticket.as_mut() {
            t.materialize();
        }
    }

    /// The allocation behind this reservation should be in memory: the system memory guard counts
    /// only what the machine does not show yet ([`konyok_memguard::Ticket::settle`]).
    pub fn settle(&mut self) {
        if let Some(t) = self.ticket.as_mut() {
            t.settle();
        }
    }

    /// Merge `other` (same pool and owner) into this reservation.
    /// The bytes stay held under the same owner: `other` no longer releases them.
    pub fn absorb(&mut self, mut other: Reservation) -> Result<()> {
        if other.pool != self.pool || other.owner != self.owner {
            return Err(Error::Internal(format!(
                "cannot merge reservation {}/{} into {}/{}",
                other.pool, other.owner, self.pool, self.owner
            )));
        }
        self.bytes = self.bytes.saturating_add(other.bytes);
        other.bytes = Bytes::ZERO;
        match (self.ticket.as_mut(), other.ticket.take()) {
            (Some(t), Some(o)) => t.absorb(o),
            (None, Some(o)) => self.ticket = Some(o),
            _ => {}
        }
        Ok(())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.bytes == Bytes::ZERO {
            return;
        }
        if let Ok(mut g) = self.mm.inner.lock()
            && let Some(p) = g.pools.get_mut(&self.pool)
            && let Some(h) = p.held.get_mut(&self.owner)
        {
            *h = h.saturating_sub(self.bytes);
            if *h == Bytes::ZERO {
                p.held.remove(&self.owner);
            }
        }
    }
}

/// A live reading of a pool's device, for `/status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveMemory {
    pub total: Bytes,
    /// Device-wide free memory.
    pub free: Bytes,
    /// This process's allocator holdings on the device.
    pub ours: Bytes,
}

/// Usage of one pool, for `/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolUsage {
    pub pool: PoolId,
    /// Static budget.
    pub budget: Bytes,
    /// Headroom kept free on the device.
    #[serde(default)]
    pub reserve: Bytes,
    /// The limit right now (budget, or less when the live device has less room).
    #[serde(default)]
    pub cap: Bytes,
    /// Reserved by this engine.
    pub used: Bytes,
    pub by_owner: BTreeMap<String, Bytes>,
    /// The live device reading, for pools with a probe.
    #[serde(default)]
    pub live: Option<LiveMemory>,
    /// Why the live reading failed, if it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_error: Option<String>,
}

impl MemoryManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// A manager whose RAM-pool reservations also go through the system memory guard.
    pub fn with_guard(guard: Arc<MemGuard>) -> Self {
        let mm = Self::default();
        if let Ok(mut g) = mm.inner.lock() {
            g.guard = Some(guard);
        }
        mm
    }

    /// The system memory guard, if this manager has one.
    pub fn guard(&self) -> Option<Arc<MemGuard>> {
        self.inner.lock().ok().and_then(|g| g.guard.clone())
    }

    /// The guard's view for `/status`.
    pub fn guard_status(&self) -> Option<GuardStatus> {
        self.guard().map(|g| g.status())
    }

    fn lock(&self) -> Result<MutexGuard<'_, Inner>> {
        self.inner
            .lock()
            .map_err(|_| Error::Internal("memory manager mutex poisoned".into()))
    }

    /// Set (or change) a pool's static budget, keeping its reserve and probe.
    pub fn set_budget(&self, pool: PoolId, budget: Bytes) -> Result<()> {
        self.lock()?.pools.entry(pool).or_default().cfg.budget = budget;
        Ok(())
    }

    /// Set (or replace) a pool's whole configuration; holdings are kept.
    pub fn configure_pool(&self, pool: PoolId, cfg: PoolConfig) -> Result<()> {
        self.lock()?.pools.entry(pool).or_default().cfg = cfg;
        Ok(())
    }

    /// Attach (or replace) a pool's live probe.
    pub fn set_probe(&self, pool: PoolId, probe: Arc<dyn PoolProbe>) -> Result<()> {
        self.lock()?.pools.entry(pool).or_default().cfg.probe = Some(probe);
        Ok(())
    }

    pub fn has_pool(&self, pool: &PoolId) -> Result<bool> {
        Ok(self.lock()?.pools.contains_key(pool))
    }

    fn check_fits(pool: &PoolId, p: &PoolState, owner: &str, bytes: Bytes) -> Result<()> {
        let used = p.used();
        let after = used
            .checked_add(bytes)
            .ok_or_else(|| Error::InvalidInput("reservation size overflows".into()))?;
        let (cap, live) = p.cap(pool)?;
        if after > cap {
            let why = match live {
                Some(l) if cap < p.cfg.budget => format!(
                    " (live: {} free on the device, {} of it ours, {} kept in reserve)",
                    l.free, l.allocator_reserved, p.cfg.reserve
                ),
                _ => String::new(),
            };
            return Err(Error::OutOfMemory(format!(
                "{owner} needs {bytes} in {pool}: {used} of {cap} reserved{why}"
            )));
        }
        Ok(())
    }

    /// Reserve `bytes` in `pool` for `owner` (a model id, `"<model>/kv"`, ...). Fails with
    /// `OutOfMemory` when it does not fit; the caller (registry) applies the [`MemoryPolicy`] and
    /// retries. Atomic: two concurrent reservations never together exceed the cap.
    pub fn reserve(&self, pool: &PoolId, owner: &str, bytes: Bytes) -> Result<Reservation> {
        self.reserve_opt(pool, owner, bytes, true)
    }

    /// [`reserve`](Self::reserve) against the pool budget only, without the system guard: for
    /// memory that is already resident elsewhere (a model a router peer reports loaded).
    pub fn reserve_unguarded(
        &self,
        pool: &PoolId,
        owner: &str,
        bytes: Bytes,
    ) -> Result<Reservation> {
        self.reserve_opt(pool, owner, bytes, false)
    }

    fn reserve_opt(
        &self,
        pool: &PoolId,
        owner: &str,
        bytes: Bytes,
        guarded: bool,
    ) -> Result<Reservation> {
        let mut g = self.lock()?;
        let p = g
            .pools
            .get_mut(pool)
            .ok_or_else(|| Error::NotFound(format!("memory pool {:?}", pool.0)))?;
        Self::check_fits(pool, p, owner, bytes)?;
        let ticket = match &g.guard {
            Some(guard) if guarded => Some(guard.admit(owner, &pool.0, bytes)?),
            _ => None,
        };
        let p = g
            .pools
            .get_mut(pool)
            .ok_or_else(|| Error::NotFound(format!("memory pool {:?}", pool.0)))?;
        let h = p.held.entry(owner.to_string()).or_default();
        *h = h.saturating_add(bytes);
        drop(g);
        Ok(Reservation {
            mm: self.clone(),
            pool: pool.clone(),
            owner: owner.to_string(),
            bytes,
            ticket,
        })
    }

    /// What could still be reserved in `pool` right now (`cap − held`).
    pub fn headroom(&self, pool: &PoolId) -> Result<Bytes> {
        let g = self.lock()?;
        let p = g
            .pools
            .get(pool)
            .ok_or_else(|| Error::NotFound(format!("memory pool {:?}", pool.0)))?;
        match p.cap(pool) {
            Ok((cap, _)) => Ok(cap.saturating_sub(p.used())),
            Err(e) if e.kind() == ErrorKind::OutOfMemory => Ok(Bytes::ZERO),
            Err(e) => Err(e),
        }
    }

    /// Bytes `model` holds in `pool`: the reservation under its own id plus every cache
    /// reservation made under `<model>/...` (e.g. `<model>/kv`, `<model>/prompt_cache`). An owner
    /// that only shares a prefix with `model` (the model `ab` for the model `a`) does not count.
    /// `Bytes::ZERO` when the model holds nothing; `Error::NotFound` for an unknown pool. The
    /// pool's probe is not read: this is the plan's accounting, not the device's.
    pub fn held_by_model(&self, pool: &PoolId, model: &str) -> Result<Bytes> {
        let state = self.lock()?;
        let pool_state = state
            .pools
            .get(pool)
            .ok_or_else(|| Error::NotFound(format!("memory pool {:?}", pool.0)))?;
        let prefix = format!("{model}/");
        Ok(pool_state
            .held
            .iter()
            .filter(|(owner, _)| owner.as_str() == model || owner.starts_with(&prefix))
            .map(|(_, bytes)| *bytes)
            .fold(Bytes::ZERO, |total, held| total.saturating_add(held)))
    }

    /// Snapshot of every pool (reads the live probes).
    pub fn usage(&self) -> Result<Vec<PoolUsage>> {
        let g = self.lock()?;
        Ok(g.pools
            .iter()
            .map(|(id, p)| {
                let (cap, live, live_error) = match p.cap(id) {
                    Ok((cap, live)) => (cap, live, None),
                    Err(e) => (Bytes::ZERO, None, Some(e.to_string())),
                };
                PoolUsage {
                    pool: id.clone(),
                    budget: p.cfg.budget,
                    reserve: p.cfg.reserve,
                    cap,
                    used: p.used(),
                    by_owner: p.held.clone(),
                    live: live.map(|l| LiveMemory {
                        total: l.total,
                        free: l.free,
                        ours: l.allocator_reserved,
                    }),
                    live_error,
                }
            })
            .collect())
    }
}

/// What to do when a reservation does not fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShortageAction {
    /// Fail the request (`OutOfMemory`, HTTP 503).
    Refuse,
    /// Unload these idle models (in order), then retry.
    Evict(Vec<String>),
}

/// A loaded model as the policy sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub model: String,
    pub bytes: Bytes,
    /// Active leases; models in use are never evicted.
    pub leases: usize,
    /// llama-swap `evict_costs` (backbone 100, others 1).
    pub evict_cost: u32,
    /// Monotonic tick of last use.
    pub last_used: u64,
}

/// Shortage policy plugin. Contract (checked by the conformance suite for every registered
/// policy): it never names a candidate with leases, never names a model twice, and an `Evict`
/// list frees at least `need − free` bytes.
pub trait MemoryPolicy: Plugin {
    fn on_shortage(&self, need: Bytes, free: Bytes, candidates: &[Candidate]) -> ShortageAction;
}

declare_registry!(
    /// Every compiled-in memory policy.
    pub MemoryPolicyRegistry => dyn MemoryPolicy
);

/// Never evict.
#[derive(Debug)]
pub struct Refuse;

impl Plugin for Refuse {
    fn id(&self) -> &'static str {
        "refuse"
    }
    fn description(&self) -> &'static str {
        "fail with out_of_memory instead of evicting"
    }
}

impl MemoryPolicy for Refuse {
    fn on_shortage(&self, _: Bytes, _: Bytes, _: &[Candidate]) -> ShortageAction {
        ShortageAction::Refuse
    }
}

register!(MemoryPolicyRegistry, Refuse);

/// Evict idle models, cheapest evict cost first, then least recently used, until it fits.
#[derive(Debug)]
pub struct EvictIdle;

impl Plugin for EvictIdle {
    fn id(&self) -> &'static str {
        "evict_idle"
    }
    fn description(&self) -> &'static str {
        "unload idle models by (evict cost, LRU) until the request fits"
    }
}

impl MemoryPolicy for EvictIdle {
    fn on_shortage(&self, need: Bytes, free: Bytes, candidates: &[Candidate]) -> ShortageAction {
        let mut idle: Vec<&Candidate> = candidates.iter().filter(|c| c.leases == 0).collect();
        idle.sort_by(|a, b| {
            a.evict_cost
                .cmp(&b.evict_cost)
                .then(a.last_used.cmp(&b.last_used))
                .then(a.model.cmp(&b.model))
        });
        let mut freed = free;
        let mut pick: Vec<String> = Vec::new();
        for c in idle {
            if freed >= need {
                break;
            }
            if pick.contains(&c.model) {
                continue;
            }
            freed = freed.saturating_add(c.bytes);
            pick.push(c.model.clone());
        }
        if freed >= need && !pick.is_empty() {
            ShortageAction::Evict(pick)
        } else {
            ShortageAction::Refuse
        }
    }
}

register!(MemoryPolicyRegistry, EvictIdle);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn reserve_release_and_refuse() {
        let mm = MemoryManager::new();
        let gpu = PoolId("cuda:0".into());
        mm.set_budget(gpu.clone(), Bytes::gib(24)).unwrap();
        let r = mm.reserve(&gpu, "bonsai", Bytes::gib(17)).unwrap();
        let err = mm.reserve(&gpu, "qwen", Bytes::gib(10)).unwrap_err();
        assert_eq!(err.kind(), konyok_core::ErrorKind::OutOfMemory);
        drop(r);
        let _r2 = mm.reserve(&gpu, "qwen", Bytes::gib(10)).unwrap();
        let u = mm.usage().unwrap();
        assert_eq!(u[0].used, Bytes::gib(10));
        assert!(mm.reserve(&PoolId::host(), "x", Bytes(1)).is_err());
    }

    #[test]
    fn resize_and_absorb() {
        let mm = MemoryManager::new();
        let p = PoolId::host();
        mm.set_budget(p.clone(), Bytes::mib(100)).unwrap();
        let mut r = mm.reserve(&p, "m", Bytes::mib(40)).unwrap();
        r.resize(Bytes::mib(90)).unwrap();
        assert_eq!(mm.headroom(&p).unwrap(), Bytes::mib(10));
        assert_eq!(
            r.resize(Bytes::mib(101)).unwrap_err().kind(),
            ErrorKind::OutOfMemory
        );
        assert_eq!(r.bytes(), Bytes::mib(90));
        r.resize(Bytes::mib(30)).unwrap();
        let extra = mm.reserve(&p, "m", Bytes::mib(20)).unwrap();
        r.absorb(extra).unwrap();
        assert_eq!(r.bytes(), Bytes::mib(50));
        assert_eq!(mm.usage().unwrap()[0].used, Bytes::mib(50));
        let other = mm.reserve(&p, "n", Bytes::mib(1)).unwrap();
        assert!(r.absorb(other).is_err());
        drop(r);
        assert_eq!(mm.usage().unwrap()[0].used, Bytes::ZERO);
    }

    #[derive(Debug)]
    struct Fake {
        free_mib: AtomicU64,
        ours_mib: AtomicU64,
    }
    impl PoolProbe for Fake {
        fn probe(&self) -> Result<DeviceMemory> {
            Ok(DeviceMemory {
                total: Bytes::gib(24),
                free: Bytes::mib(self.free_mib.load(Ordering::SeqCst)),
                allocator_reserved: Bytes::mib(self.ours_mib.load(Ordering::SeqCst)),
            })
        }
    }

    /// The cap is min(budget, free + ours − reserve), in MiB:
    /// - min(22000, 20000 + 0 − 1000) = 19000;
    /// - the 8000 of `a` get allocated: free drops and ours grows, the cap stays 19000;
    /// - a foreign process takes 10 GB: 2000 + 8000 − 1000 = 9000, less than 8000 + 6000.
    #[test]
    fn live_probe_caps_every_reservation() {
        let mm = MemoryManager::new();
        let gpu = PoolId("cuda:0".into());
        let fake = Arc::new(Fake {
            free_mib: AtomicU64::new(20_000),
            ours_mib: AtomicU64::new(0),
        });
        mm.configure_pool(
            gpu.clone(),
            PoolConfig {
                budget: Bytes::mib(22_000),
                reserve: Bytes::mib(1_000),
                probe: Some(fake.clone()),
            },
        )
        .unwrap();
        let _a = mm.reserve(&gpu, "a", Bytes::mib(8_000)).unwrap();
        fake.free_mib.store(12_000, Ordering::SeqCst);
        fake.ours_mib.store(8_000, Ordering::SeqCst);
        assert_eq!(mm.headroom(&gpu).unwrap(), Bytes::mib(11_000));
        fake.free_mib.store(2_000, Ordering::SeqCst);
        let e = mm.reserve(&gpu, "b", Bytes::mib(6_000)).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::OutOfMemory);
        assert!(e.to_string().contains("live"), "{e}");
        let _c = mm.reserve(&gpu, "c", Bytes::mib(1_000)).unwrap();
        let u = &mm.usage().unwrap()[0];
        assert_eq!(u.cap, Bytes::mib(9_000));
        assert_eq!(u.live.unwrap().free, Bytes::mib(2_000));
    }

    #[test]
    fn failing_probe_refuses() {
        #[derive(Debug)]
        struct Broken;
        impl PoolProbe for Broken {
            fn probe(&self) -> Result<DeviceMemory> {
                Err(Error::Backend("driver gone".into()))
            }
        }
        let mm = MemoryManager::new();
        let gpu = PoolId("cuda:0".into());
        mm.configure_pool(
            gpu.clone(),
            PoolConfig {
                budget: Bytes::gib(1),
                reserve: Bytes::ZERO,
                probe: Some(Arc::new(Broken)),
            },
        )
        .unwrap();
        assert_eq!(
            mm.reserve(&gpu, "x", Bytes(1)).unwrap_err().kind(),
            ErrorKind::OutOfMemory
        );
        assert_eq!(mm.headroom(&gpu).unwrap(), Bytes::ZERO);
        assert!(mm.usage().unwrap()[0].live_error.is_some());
    }

    #[test]
    fn evict_idle_prefers_cheap_then_old() {
        let c = |m: &str, gib, leases, cost, last| Candidate {
            model: m.into(),
            bytes: Bytes::gib(gib),
            leases,
            evict_cost: cost,
            last_used: last,
        };
        let cands = [
            c("backbone", 17, 0, 100, 1),
            c("tts", 3, 0, 1, 5),
            c("stt", 1, 0, 1, 2),
            c("busy", 8, 1, 1, 0),
        ];
        let p = MemoryPolicyRegistry::require("evict_idle").unwrap();
        assert_eq!(
            p.on_shortage(Bytes::gib(4), Bytes::gib(1), &cands),
            ShortageAction::Evict(vec!["stt".into(), "tts".into()])
        );
        assert_eq!(
            p.on_shortage(Bytes::gib(20), Bytes::gib(1), &cands),
            ShortageAction::Evict(vec!["stt".into(), "tts".into(), "backbone".into()])
        );
        assert_eq!(
            p.on_shortage(Bytes::gib(30), Bytes::ZERO, &cands),
            ShortageAction::Refuse
        );
    }

    /// A model's caches live in the same pool under `<model>/...` owners and count towards the
    /// model; a model that only shares the prefix (`ab` for `a`) does not.
    #[test]
    fn model_caches_add_up_per_model() {
        let mm = MemoryManager::new();
        let host = PoolId::host();
        let gpu = PoolId("cuda:0".into());
        mm.set_budget(host.clone(), Bytes::mib(1000)).unwrap();
        mm.set_budget(gpu.clone(), Bytes::mib(1000)).unwrap();
        let held = [
            mm.reserve(&host, "a", Bytes::mib(100)).unwrap(),
            mm.reserve(&host, "a/kv", Bytes::mib(150)).unwrap(),
            mm.reserve(&host, "a/prompt_cache", Bytes::mib(50)).unwrap(),
            mm.reserve(&host, "ab", Bytes::mib(10)).unwrap(),
            mm.reserve(&host, "ab/kv", Bytes::mib(20)).unwrap(),
            mm.reserve(&gpu, "a/kv", Bytes::mib(500)).unwrap(),
        ];
        assert_eq!(mm.held_by_model(&host, "a").unwrap(), Bytes::mib(300));
        assert_eq!(mm.held_by_model(&host, "ab").unwrap(), Bytes::mib(30));
        assert_eq!(mm.held_by_model(&host, "none").unwrap(), Bytes::ZERO);
        assert_eq!(mm.held_by_model(&gpu, "a").unwrap(), Bytes::mib(500));
        let error = mm.held_by_model(&PoolId("absent".into()), "a").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotFound);
        drop(held);
    }
}
