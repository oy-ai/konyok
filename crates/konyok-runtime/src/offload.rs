// SPDX-License-Identifier: Apache-2.0

//! Offload policies: where a model's weights live and move (ARCHITECTURE.md §8.5).
//!
//! * `resident`: everything on the compute device (M1 default).
//! * `expert_lru`: the Strata-style MoE hook. Expert FFN weights stay in (pinned) host RAM or
//!   mmapped from disk; [`ExpertLru`] keeps a device-resident LRU of hot experts sized from a
//!   memory-manager [`Reservation`], with hot-expert pinning and router-lookahead prefetch hints,
//!   and implements `konyok_graph::expert::ExpertProvider`, which a MoE block asks for the experts its
//!   router selected. Reference: Strata's measured win on Flash Next (prefill x31, decode +52 % vs
//!   llama.cpp `--n-cpu-moe`, engines-2026-10.md §3) came from exactly this residency management,
//!   not from different math. M1 models are dense, so nothing calls it yet; the M4 MoE plugin
//!   supplies an [`ExpertStore`] (host copy + upload) and gets residency for free.
//! * later: layer offload (`n_gpu_layers`-style split), KV offload to host for long contexts.

use crate::memory::Reservation;
use konyok_core::{Bytes, Error, Plugin, Result, declare_registry, register};
use konyok_graph::expert::{ExpertProvider, ExpertWeights};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::{Mutex, MutexGuard};

/// Placement decision for one weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Placement {
    Device,
    HostPinned,
    /// Stay mmapped; stream on use.
    Disk,
}

/// An offload policy plugin.
pub trait OffloadPolicy: Plugin {
    /// Where `tensor` (logical name) of `model` goes, given the device budget left.
    fn place(&self, model: &str, tensor: &str, bytes: u64, device_left: u64) -> Placement;
}

declare_registry!(
    /// Every compiled-in offload policy.
    pub OffloadRegistry => dyn OffloadPolicy
);

/// Everything on the device.
#[derive(Debug)]
pub struct Resident;

impl Plugin for Resident {
    fn id(&self) -> &'static str {
        "resident"
    }
    fn description(&self) -> &'static str {
        "all weights on the compute device"
    }
}

impl OffloadPolicy for Resident {
    fn place(&self, _: &str, _: &str, _: u64, _: u64) -> Placement {
        Placement::Device
    }
}

register!(OffloadRegistry, Resident);

/// True for MoE expert tensors (GGUF `blk.N.ffn_{gate,up,down}_exps.weight`, HF
/// `...experts.N...`).
pub fn is_expert_tensor(name: &str) -> bool {
    name.contains("_exps") || name.contains(".experts.")
}

/// Experts in host RAM, everything else on the device; the device copy of hot experts is managed
/// by [`ExpertLru`].
#[derive(Debug)]
pub struct ExpertLruPolicy;

impl Plugin for ExpertLruPolicy {
    fn id(&self) -> &'static str {
        "expert_lru"
    }
    fn description(&self) -> &'static str {
        "MoE experts in pinned host RAM with a device LRU of hot experts (Strata-style); dense \
         tensors on the device"
    }
}

impl OffloadPolicy for ExpertLruPolicy {
    fn place(&self, _: &str, tensor: &str, bytes: u64, device_left: u64) -> Placement {
        if is_expert_tensor(tensor) {
            Placement::HostPinned
        } else if bytes <= device_left {
            Placement::Device
        } else {
            Placement::HostPinned
        }
    }
}

register!(OffloadRegistry, ExpertLruPolicy);

/// Where expert weights come from (the MoE architecture plugin implements it: host copy in pinned
/// RAM or mmap, upload to the compute device).
pub trait ExpertStore: Send + Sync {
    /// Device bytes expert `expert` of `layer` takes once uploaded.
    fn bytes(&self, layer: usize, expert: usize) -> Result<Bytes>;

    /// Upload expert `expert` of `layer` to the compute device (blocking I/O).
    fn fetch(&self, layer: usize, expert: usize) -> Result<ExpertWeights>;
}

/// Counters, for `/status` and the M4 benchmarks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetched: u64,
    pub resident: usize,
    pub resident_bytes: Bytes,
    pub capacity: Bytes,
}

type Key = (usize, usize);

struct Resident1 {
    weights: ExpertWeights,
    bytes: Bytes,
    last_used: u64,
}

#[derive(Default)]
struct LruState {
    resident: BTreeMap<Key, Resident1>,
    pinned: BTreeSet<Key>,
    hints: VecDeque<Key>,
    used: Bytes,
    clock: u64,
    stats: ExpertStats,
}

/// Device LRU of hot experts over an [`ExpertStore`] (the `expert_lru` offload policy's runtime
/// half). Capacity is the bytes of a memory-manager reservation, so the expert cache is budgeted
/// like every other holder.
pub struct ExpertLru<S: ExpertStore> {
    store: S,
    capacity: Bytes,
    _reservation: Option<Reservation>,
    max_hints: usize,
    state: Mutex<LruState>,
}

impl<S: ExpertStore> fmt::Debug for ExpertLru<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpertLru")
            .field("capacity", &self.capacity)
            .finish()
    }
}

impl<S: ExpertStore> ExpertLru<S> {
    /// A cache of `capacity` bytes (tests; production uses [`Self::with_reservation`]).
    pub fn new(store: S, capacity: Bytes) -> Self {
        ExpertLru {
            store,
            capacity,
            _reservation: None,
            max_hints: 256,
            state: Mutex::new(LruState::default()),
        }
    }

    /// A cache sized by (and holding) `reservation`.
    pub fn with_reservation(store: S, reservation: Reservation) -> Self {
        let mut s = Self::new(store, reservation.bytes());
        s._reservation = Some(reservation);
        s
    }

    fn lock(&self) -> Result<MutexGuard<'_, LruState>> {
        self.state
            .lock()
            .map_err(|_| Error::Internal("expert cache mutex poisoned".into()))
    }

    /// Keep `expert` of `layer` resident (never evicted until [`Self::unpin`]); loads it now.
    pub fn pin(&self, layer: usize, expert: usize) -> Result<()> {
        self.ensure(layer, &[expert])?;
        self.lock()?.pinned.insert((layer, expert));
        Ok(())
    }

    pub fn unpin(&self, layer: usize, expert: usize) -> Result<()> {
        self.lock()?.pinned.remove(&(layer, expert));
        Ok(())
    }

    pub fn is_resident(&self, layer: usize, expert: usize) -> bool {
        self.lock()
            .map(|g| g.resident.contains_key(&(layer, expert)))
            .unwrap_or(false)
    }

    pub fn stats(&self) -> ExpertStats {
        self.lock()
            .map(|g| ExpertStats {
                resident: g.resident.len(),
                resident_bytes: g.used,
                capacity: self.capacity,
                ..g.stats
            })
            .unwrap_or_default()
    }

    /// Fetch up to `max` hinted experts that are not resident (called by a background worker
    /// between steps; evicts LRU experts like a miss). Returns how many were fetched.
    pub fn run_prefetch(&self, max: usize) -> Result<usize> {
        let mut done = 0;
        while done < max {
            let next = {
                let mut g = self.lock()?;
                loop {
                    match g.hints.pop_front() {
                        Some(k) if g.resident.contains_key(&k) => continue,
                        other => break other,
                    }
                }
            };
            let Some((layer, expert)) = next else { break };
            let mut g = self.lock()?;
            self.load_into(&mut g, (layer, expert), &[])?;
            g.stats.prefetched += 1;
            done += 1;
        }
        Ok(done)
    }

    /// Make `key` resident, evicting least-recently-used unpinned experts not in `keep`.
    fn load_into(&self, g: &mut LruState, key: Key, keep: &[Key]) -> Result<()> {
        if g.resident.contains_key(&key) {
            return Ok(());
        }
        let bytes = self.store.bytes(key.0, key.1)?;
        if bytes > self.capacity {
            return Err(Error::OutOfMemory(format!(
                "expert {}/{} needs {bytes}, the expert cache holds {}",
                key.0, key.1, self.capacity
            )));
        }
        while g.used.saturating_add(bytes) > self.capacity {
            let victim = g
                .resident
                .iter()
                .filter(|(k, _)| !g.pinned.contains(k) && !keep.contains(k))
                .min_by_key(|(_, r)| r.last_used)
                .map(|(k, _)| *k);
            let Some(v) = victim else {
                return Err(Error::OutOfMemory(format!(
                    "expert {}/{}: the expert cache ({}) is full of pinned or in-use experts",
                    key.0, key.1, self.capacity
                )));
            };
            if let Some(r) = g.resident.remove(&v) {
                g.used = g.used.saturating_sub(r.bytes);
                g.stats.evictions += 1;
            }
        }
        let weights = self.store.fetch(key.0, key.1)?;
        g.clock += 1;
        let last_used = g.clock;
        g.used = g.used.saturating_add(bytes);
        g.resident.insert(
            key,
            Resident1 {
                weights,
                bytes,
                last_used,
            },
        );
        Ok(())
    }
}

impl<S: ExpertStore> ExpertProvider for ExpertLru<S> {
    fn ensure(&self, layer: usize, experts: &[usize]) -> Result<Vec<ExpertWeights>> {
        let keys: Vec<Key> = experts.iter().map(|&e| (layer, e)).collect();
        let mut g = self.lock()?;
        let mut out = Vec::with_capacity(keys.len());
        for &k in &keys {
            if g.resident.contains_key(&k) {
                g.stats.hits += 1;
            } else {
                g.stats.misses += 1;
                self.load_into(&mut g, k, &keys)?;
            }
            g.clock += 1;
            let now = g.clock;
            let r = g
                .resident
                .get_mut(&k)
                .ok_or_else(|| Error::Internal("expert vanished from the cache".into()))?;
            r.last_used = now;
            out.push(r.weights.clone());
        }
        Ok(out)
    }

    fn prefetch(&self, layer: usize, experts: &[usize]) {
        if let Ok(mut g) = self.state.try_lock() {
            for &e in experts {
                if g.hints.len() >= self.max_hints {
                    g.hints.pop_front();
                }
                g.hints.push_back((layer, e));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_core::SharedBytes;
    use konyok_quant::{QWeight, QuantRegistry};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Store {
        fetches: AtomicUsize,
    }

    fn w(name: String) -> QWeight {
        QWeight {
            name,
            format: QuantRegistry::require("f32").unwrap(),
            rows: 1,
            cols: 1,
            host: SharedBytes::from_vec(vec![0; 4]),
            device: None,
            ternary: false,
        }
    }

    impl ExpertStore for Store {
        fn bytes(&self, _: usize, expert: usize) -> Result<Bytes> {
            Ok(Bytes::mib(if expert == 99 { 1000 } else { 10 }))
        }
        fn fetch(&self, layer: usize, expert: usize) -> Result<ExpertWeights> {
            self.fetches.fetch_add(1, Ordering::SeqCst);
            let n = |p: &str| w(format!("blk.{layer}.ffn_{p}_exps.{expert}"));
            Ok(ExpertWeights {
                gate: n("gate"),
                up: n("up"),
                down: n("down"),
            })
        }
    }

    fn lru(cap_mib: u64) -> ExpertLru<Store> {
        ExpertLru::new(
            Store {
                fetches: AtomicUsize::new(0),
            },
            Bytes::mib(cap_mib),
        )
    }

    /// Room for three experts of 10 MiB: using 1 again makes 2 the least recent, 3 still fits, 4
    /// evicts 2.
    #[test]
    fn hits_misses_and_lru_eviction() {
        let c = lru(30);
        let got = c.ensure(0, &[1, 2]).unwrap();
        assert_eq!(got[1].gate.name, "blk.0.ffn_gate_exps.2");
        c.ensure(0, &[1]).unwrap();
        c.ensure(0, &[3]).unwrap();
        c.ensure(0, &[4]).unwrap();
        assert!(!c.is_resident(0, 2));
        assert!(c.is_resident(0, 1) && c.is_resident(0, 3) && c.is_resident(0, 4));
        let s = c.stats();
        assert_eq!((s.hits, s.misses, s.evictions), (1, 4, 1));
        assert_eq!(s.resident_bytes, Bytes::mib(30));
        assert_eq!(c.store.fetches.load(Ordering::SeqCst), 4);
    }

    /// A request for three new experts can evict neither the pinned one nor its own experts.
    #[test]
    fn pinned_and_in_use_experts_are_never_evicted() {
        let c = lru(30);
        c.pin(1, 0).unwrap();
        c.ensure(1, &[1, 2]).unwrap();
        assert!(c.ensure(1, &[3, 4, 5]).is_err());
        assert!(c.is_resident(1, 0));
        c.unpin(1, 0).unwrap();
        c.ensure(1, &[3]).unwrap();
        assert!(c.ensure(0, &[99]).is_err(), "larger than the cache");
        assert!(c.stats().resident_bytes <= Bytes::mib(30));
    }

    #[test]
    fn prefetch_hints_fetch_ahead() {
        let c = lru(100);
        c.prefetch(2, &[7, 8]);
        assert!(!c.is_resident(2, 7), "prefetch never blocks or fetches");
        assert_eq!(c.run_prefetch(8).unwrap(), 2);
        c.ensure(2, &[7, 8]).unwrap();
        let s = c.stats();
        assert_eq!((s.prefetched, s.hits, s.misses), (2, 2, 0));
    }

    #[test]
    fn policies_place_tensors() {
        let r = OffloadRegistry::require("resident").unwrap();
        assert_eq!(
            r.place("m", "blk.0.ffn_up_exps.weight", 1, 0),
            Placement::Device
        );
        let e = OffloadRegistry::require("expert_lru").unwrap();
        assert_eq!(
            e.place("m", "blk.0.ffn_up_exps.weight", 1, 1 << 40),
            Placement::HostPinned
        );
        assert_eq!(
            e.place("m", "blk.0.attn_q.weight", 1, 10),
            Placement::Device
        );
        assert_eq!(
            e.place("m", "output.weight", 100, 10),
            Placement::HostPinned
        );
    }
}
