// SPDX-License-Identifier: Apache-2.0

//! The tiered expert bank every backend shares: expert weights move between the device slot
//! pools, the host tier and the SSD under the byte budget of [`ExpertTiers`]; eviction is CLOCK
//! with a use counter and a two-generation protection for just-prefetched slots.

use std::collections::VecDeque;
use std::fs::File;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use konyok_core::{Error, Result};
use konyok_memguard::ExpertTiers;

/// Absent marker of a dense remap entry.
pub const ABSENT: u32 = u32::MAX;
/// Use-counter ceiling of the CLOCK eviction; `1` is plain CLOCK.
const REF_MAX: u8 = 3;

/// Where one expert's bytes live in a shard file: `offset` points at expert 0, each expert
/// occupies `stride` bytes.
#[derive(Debug, Clone)]
pub struct ExpertSrc {
    pub file: PathBuf,
    pub offset: u64,
    pub stride: u64,
}
/// A slot class: the (ggml type, bytes per expert) key of one projection's pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotClass {
    pub ggml_type: u32,
    pub bytes_per_expert: u64,
}
/// One projection of one MoE layer.
#[derive(Debug, Clone)]
pub struct ProjectionLayout {
    pub class: SlotClass,
    pub src: ExpertSrc,
}
/// One MoE layer.
#[derive(Debug, Clone)]
pub struct LayerLayout {
    pub expert_count: u32,
    pub projections: Vec<ProjectionLayout>,
}
/// The bank layout: one entry per MoE layer, one per projection inside it.
#[derive(Debug, Clone)]
pub struct BankLayout {
    pub layers: Vec<LayerLayout>,
}
/// A slot pool handed out by a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolId(pub u32);
/// A ticket of an in-flight expert copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ticket(pub u32);
/// Slots ready now and tickets of experts still reading; join the tickets before using slots.
#[derive(Debug, Clone, Default)]
pub struct Demand {
    pub ready: Vec<u32>,
    pub loading: Vec<Ticket>,
}
/// Bytes moved per link into the bank.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BytesIn {
    pub ssd_to_host: u64,
    pub host_to_device: u64,
}
/// Cumulative bank counters.
#[derive(Debug, Clone, Default)]
pub struct BankStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetch_hits: u64,
    pub prefetch_late: u64,
    pub prefetch_wasted: u64,
    pub evictions: u64,
    pub bytes_in: BytesIn,
    pub stall_ns: u64,
    pub busy_ns: u64,
}

/// A storage backend: pools of expert slots and asynchronous copies into them; thread-safe.
pub trait BankBackend: Send + Sync {
    fn allocate_pool(&self, class: &SlotClass, slots: u32) -> Result<PoolId>;
    fn copy_in(&self, pool: PoolId, slot: u32, src: &ExpertSrc, expert: u32) -> Result<Ticket>;
    fn poll(&self, ticket: Ticket) -> bool;
    fn wait(&self, ticket: Ticket) -> Result<()>;
}

#[derive(Debug)]
struct InFlight {
    layer: usize,
    expert: u32,
    slot: u32,
    tickets: Vec<Ticket>,
    prefetched: bool,
    bytes: u64,
}
#[derive(Debug)]
struct LayerState {
    expert_slot: Vec<u32>,
    slot_expert: Vec<u32>,
    use_count: Vec<u8>,
    pf_until: Vec<u64>,
    used: Vec<bool>,
    pins: Vec<bool>,
    projections: Vec<(PoolId, ExpertSrc)>,
    hand: u32,
}
#[derive(Debug, Default)]
struct Inner {
    layers: Vec<LayerState>,
    in_flight: Vec<InFlight>,
    generation: u64,
    stats: BankStats,
}

/// The bank: slot state, eviction and statistics over one backend. Thread-safe: every entry
/// point takes the inner lock and reconciles finished copies before answering.
#[derive(Debug)]
pub struct ExpertBank<Backend: BankBackend> {
    backend: Backend,
    inner: Mutex<Inner>,
}

fn reconcile<Backend: BankBackend>(backend: &Backend, inner: &mut Inner) {
    let pending = std::mem::take(&mut inner.in_flight);
    for entry in pending {
        if !entry.tickets.iter().all(|ticket| backend.poll(*ticket)) {
            inner.in_flight.push(entry);
            continue;
        }
        let failed = entry
            .tickets
            .iter()
            .any(|ticket| backend.wait(*ticket).is_err());
        let state = &mut inner.layers[entry.layer];
        if failed {
            state.slot_expert[entry.slot as usize] = ABSENT;
            state.pf_until[entry.slot as usize] = 0;
            state.used[entry.slot as usize] = false;
        } else {
            state.expert_slot[entry.expert as usize] = entry.slot;
            inner.stats.bytes_in.ssd_to_host += entry.bytes;
        }
    }
}

fn free_slot(state: &LayerState) -> Option<u32> {
    (0..state.slot_expert.len() as u32).find(|slot| state.slot_expert[*slot as usize] == ABSENT)
}

fn loading_entry(inner: &Inner, layer: usize, expert: u32) -> Option<&InFlight> {
    inner
        .in_flight
        .iter()
        .find(|entry| entry.layer == layer && entry.expert == expert)
}

fn evict_one(inner: &mut Inner, layer: usize, demanded: &[u32]) -> Option<u32> {
    let state = &mut inner.layers[layer];
    let slots = state.slot_expert.len() as u32;
    if slots == 0 {
        return None;
    }
    for _ in 0..slots as usize * (REF_MAX as usize + 1) + 1 {
        let slot = state.hand;
        state.hand = (state.hand + 1) % slots;
        let expert = state.slot_expert[slot as usize];
        let skip = expert == ABSENT
            || demanded.contains(&expert)
            || inner
                .in_flight
                .iter()
                .any(|entry| entry.layer == layer && entry.expert == expert)
            || state.pins[expert as usize]
            || state.pf_until[slot as usize] > inner.generation;
        if skip {
            continue;
        }
        if state.use_count[slot as usize] > 0 {
            state.use_count[slot as usize] -= 1;
            continue;
        }
        if state.pf_until[slot as usize] != 0 && !state.used[slot as usize] {
            inner.stats.prefetch_wasted += 1;
        }
        inner.stats.evictions += 1;
        state.slot_expert[slot as usize] = ABSENT;
        state.expert_slot[expert as usize] = ABSENT;
        return Some(slot);
    }
    None
}

fn layer_of(inner: &mut Inner, layer: usize) -> Result<&mut LayerState> {
    inner
        .layers
        .get_mut(layer)
        .ok_or_else(|| Error::Internal(format!("layer {layer} out of range")))
}

impl<Backend: BankBackend> ExpertBank<Backend> {
    /// A bank over `layout` under the `tiers` byte budget through `backend`; the device budget
    /// is split evenly over the layers.
    pub fn new(layout: BankLayout, tiers: ExpertTiers, backend: Backend) -> Result<Self> {
        let share = tiers.device_bytes.0 / layout.layers.len().max(1) as u64;
        let mut layers = Vec::new();
        for plan in &layout.layers {
            let per_expert: u64 = plan
                .projections
                .iter()
                .map(|item| item.class.bytes_per_expert)
                .sum();
            let slots = (share / per_expert.max(1)).min(u64::from(plan.expert_count)) as u32;
            let mut projections = Vec::new();
            for projection in &plan.projections {
                let pool = backend.allocate_pool(&projection.class, slots)?;
                projections.push((pool, projection.src.clone()));
            }
            let experts = plan.expert_count as usize;
            layers.push(LayerState {
                expert_slot: vec![ABSENT; experts],
                slot_expert: vec![ABSENT; slots as usize],
                use_count: vec![0; slots as usize],
                pf_until: vec![0; slots as usize],
                used: vec![false; slots as usize],
                pins: vec![false; experts],
                projections,
                hand: 0,
            });
        }
        let inner = Mutex::new(Inner {
            layers,
            ..Inner::default()
        });
        Ok(Self { backend, inner })
    }

    /// The slot of a resident expert; `None` when the expert is absent or out of range.
    pub fn slot_of(&self, layer: usize, expert: u32) -> Option<u32> {
        let Ok(mut inner) = self.inner.lock() else {
            return None;
        };
        reconcile(&self.backend, &mut inner);
        let state = inner.layers.get(layer)?;
        state
            .expert_slot
            .get(expert as usize)
            .copied()
            .filter(|slot| *slot != ABSENT)
    }

    /// The number of slots of one layer.
    pub fn slot_count(&self, layer: usize) -> Result<usize> {
        let mut inner = self.lock_inner()?;
        let state = layer_of(&mut inner, layer)?;
        Ok(state.slot_expert.len())
    }

    /// The dense remap table of one layer (`expert_count` entries, [`ABSENT`] when not resident)
    /// that the executor uploads to the kernels.
    pub fn remap(&self, layer: usize) -> Result<Vec<u32>> {
        let mut inner = self.lock_inner()?;
        reconcile(&self.backend, &mut inner);
        let state = layer_of(&mut inner, layer)?;
        Ok(state.expert_slot.clone())
    }

    /// Ensure `experts` of one layer are resident; never evicts an expert of the same demand or
    /// one in flight, and errors when the demand runs out of slots.
    pub fn demand(&self, layer: usize, experts: &[u32]) -> Result<Demand> {
        let mut inner = self.lock_inner()?;
        reconcile(&self.backend, &mut inner);
        layer_of(&mut inner, layer)?;
        let mut demand = Demand::default();
        for expert in experts {
            if let Some(entry) = loading_entry(&inner, layer, *expert) {
                let (tickets, prefetched) = (entry.tickets.clone(), entry.prefetched);
                demand.loading.extend(tickets.iter().copied());
                if prefetched {
                    inner.stats.prefetch_late += 1;
                }
                continue;
            }
            if *expert as usize >= inner.layers[layer].expert_slot.len() {
                return Err(Error::Internal(format!("expert {expert} out of range")));
            }
            let slot = inner.layers[layer].expert_slot[*expert as usize];
            if slot != ABSENT {
                demand.ready.push(slot);
                inner.stats.hits += 1;
                if inner.layers[layer].pf_until[slot as usize] != 0 {
                    inner.stats.prefetch_hits += 1;
                }
                inner.layers[layer].used[slot as usize] = true;
                inner.layers[layer].use_count[slot as usize] =
                    (inner.layers[layer].use_count[slot as usize] + 1).min(REF_MAX);
                continue;
            }
            inner.stats.misses += 1;
            let slot = free_slot(&inner.layers[layer])
                .or_else(|| evict_one(&mut inner, layer, experts))
                .ok_or_else(|| Error::Internal(format!("no evictable slot in layer {layer}")))?;
            let tickets = self.issue(&mut inner, layer, *expert, slot, false)?;
            demand.loading.extend(tickets.iter().copied());
        }
        Ok(demand)
    }

    /// Queue reads of the hinted experts of one layer, highest probability first, within
    /// `deadline` (checked, never blocking); hints drop when no slot is evictable. Every call
    /// advances the generation, so a prefetched slot is protected for two of them.
    pub fn prefetch(
        &self,
        layer: usize,
        hints: &[(u32, f32)],
        deadline: Option<Instant>,
    ) -> Result<Vec<Ticket>> {
        let mut inner = self.lock_inner()?;
        reconcile(&self.backend, &mut inner);
        layer_of(&mut inner, layer)?;
        let mut ordered: Vec<(u32, f32)> = hints.to_vec();
        ordered.sort_by(|first, second| second.1.total_cmp(&first.1));
        let mut tickets = Vec::new();
        for (expert, _) in ordered {
            if deadline.is_some_and(|limit| Instant::now() > limit) {
                break;
            }
            if expert as usize >= inner.layers[layer].expert_slot.len() {
                return Err(Error::Internal(format!("expert {expert} out of range")));
            }
            if inner.layers[layer].expert_slot[expert as usize] != ABSENT
                || loading_entry(&inner, layer, expert).is_some()
            {
                continue;
            }
            let Some(slot) =
                free_slot(&inner.layers[layer]).or_else(|| evict_one(&mut inner, layer, &[]))
            else {
                continue;
            };
            let queued = self.issue(&mut inner, layer, expert, slot, true)?;
            tickets.extend(queued.iter().copied());
        }
        inner.generation += 1;
        Ok(tickets)
    }

    /// Block until every ticket finishes, then make finished copies visible; the wait time
    /// accumulates in `stall_ns`.
    pub fn join(&self, tickets: &[Ticket]) -> Result<()> {
        let started = Instant::now();
        for ticket in tickets {
            self.backend.wait(*ticket)?;
        }
        let mut inner = self.lock_inner()?;
        reconcile(&self.backend, &mut inner);
        inner.stats.stall_ns += started.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Protect `expert` of one layer from eviction until the matching [`ExpertBank::unpin`].
    pub fn pin(&self, layer: usize, expert: u32) -> Result<()> {
        self.adjust_pin(layer, expert, true)
    }

    /// Release the pin of `expert`; an error when the expert is not pinned.
    pub fn unpin(&self, layer: usize, expert: u32) -> Result<()> {
        self.adjust_pin(layer, expert, false)
    }

    /// A snapshot of the cumulative counters.
    pub fn stats(&self) -> Result<BankStats> {
        Ok(self.lock_inner()?.stats.clone())
    }

    fn adjust_pin(&self, layer: usize, expert: u32, pinned: bool) -> Result<()> {
        let mut inner = self.lock_inner()?;
        let state = layer_of(&mut inner, layer)?;
        if expert as usize >= state.expert_slot.len() {
            return Err(Error::Internal(format!("expert {expert} out of range")));
        }
        if state.pins[expert as usize] == pinned {
            return Err(Error::Internal(
                "the expert pin state already matches".into(),
            ));
        }
        state.pins[expert as usize] = pinned;
        Ok(())
    }

    fn issue(
        &self,
        inner: &mut Inner,
        layer: usize,
        expert: u32,
        slot: u32,
        prefetched: bool,
    ) -> Result<Vec<Ticket>> {
        let issued = Instant::now();
        let mut tickets = Vec::new();
        let mut bytes = 0u64;
        for (pool, src) in &inner.layers[layer].projections {
            tickets.push(self.backend.copy_in(*pool, slot, src, expert)?);
            bytes += src.stride;
        }
        inner.stats.busy_ns += issued.elapsed().as_nanos() as u64;
        let state = &mut inner.layers[layer];
        state.slot_expert[slot as usize] = expert;
        state.pf_until[slot as usize] = if prefetched { inner.generation + 2 } else { 0 };
        state.used[slot as usize] = false;
        state.use_count[slot as usize] = 0;
        inner.in_flight.push(InFlight {
            layer,
            expert,
            slot,
            tickets: tickets.clone(),
            prefetched,
            bytes,
        });
        Ok(tickets)
    }

    fn lock_inner(&self) -> Result<MutexGuard<'_, Inner>> {
        Ok(self.inner.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[derive(Debug)]
struct HostJob {
    pool: PoolId,
    slot: u32,
    src: ExpertSrc,
    expert: u32,
    ticket: Ticket,
}
#[derive(Debug)]
struct HostState {
    pools: Vec<Vec<u8>>,
    outcomes: Vec<Option<bool>>,
    queue: VecDeque<HostJob>,
    next_ticket: u32,
}

/// A host backend: `Vec<u8>` slot pools and `workers` reader threads over shard files; zero
/// workers leave every copy queued.
#[derive(Debug)]
pub struct HostBackend {
    state: Arc<Mutex<HostState>>,
    wake: Arc<Condvar>,
}

impl HostBackend {
    /// A host backend whose reads run on `workers` threads.
    pub fn new(workers: usize) -> Self {
        let state = Arc::new(Mutex::new(HostState {
            pools: Vec::new(),
            outcomes: Vec::new(),
            queue: VecDeque::new(),
            next_ticket: 0,
        }));
        let wake = Arc::new(Condvar::new());
        for _ in 0..workers {
            let state = Arc::clone(&state);
            let wake = Arc::clone(&wake);
            std::thread::spawn(move || {
                loop {
                    let job = {
                        let mut guard = state.lock().unwrap_or_else(PoisonError::into_inner);
                        while guard.queue.is_empty() {
                            guard = wake.wait(guard).unwrap_or_else(PoisonError::into_inner);
                        }
                        guard.queue.pop_front()
                    };
                    let Some(job) = job else {
                        continue;
                    };
                    let ok = copy_job(&job, &state);
                    let mut guard = state.lock().unwrap_or_else(PoisonError::into_inner);
                    guard.outcomes[job.ticket.0 as usize] = Some(ok);
                    wake.notify_all();
                }
            });
        }
        Self { state, wake }
    }
}

/// Positional read of the whole buffer (no shared file cursor): `pread` on unix, `ReadFile` with an offset on Windows.
fn read_exact_at(file: &File, buffer: &mut [u8], offset: u64) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buffer, offset).is_ok()
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buffer.len() {
            match file.seek_read(&mut buffer[done..], offset + done as u64) {
                Ok(0) | Err(_) => return false,
                Ok(n) => done += n,
            }
        }
        true
    }
}

fn copy_job(job: &HostJob, state: &Arc<Mutex<HostState>>) -> bool {
    let Ok(file) = File::open(&job.src.file) else {
        return false;
    };
    let mut buffer = vec![0u8; job.src.stride as usize];
    let start = job.src.offset + u64::from(job.expert) * job.src.stride;
    let read = read_exact_at(&file, &mut buffer, start);
    let mut host = state.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(pool) = host.pools.get_mut(job.pool.0 as usize) else {
        return false;
    };
    let first = job.slot as usize * job.src.stride as usize;
    if read && first + buffer.len() <= pool.len() {
        pool[first..first + buffer.len()].copy_from_slice(&buffer);
        return true;
    }
    false
}

impl BankBackend for HostBackend {
    fn allocate_pool(&self, class: &SlotClass, slots: u32) -> Result<PoolId> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes = u64::from(slots)
            .checked_mul(class.bytes_per_expert)
            .ok_or_else(|| Error::Internal("the pool size overflowed".into()))?;
        state.pools.push(vec![0u8; bytes as usize]);
        Ok(PoolId(state.pools.len() as u32 - 1))
    }
    fn copy_in(&self, pool: PoolId, slot: u32, src: &ExpertSrc, expert: u32) -> Result<Ticket> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let pool_len = state.pools.get(pool.0 as usize).map(Vec::len).unwrap_or(0);
        if (slot as usize + 1) * src.stride as usize > pool_len {
            return Err(Error::Internal("the slot is out of range".into()));
        }
        let ticket = Ticket(state.next_ticket);
        state.next_ticket = state.next_ticket.wrapping_add(1);
        state.outcomes.push(None);
        state.queue.push_back(HostJob {
            pool,
            slot,
            src: src.clone(),
            expert,
            ticket,
        });
        self.wake.notify_one();
        Ok(ticket)
    }
    fn poll(&self, ticket: Ticket) -> bool {
        let Ok(state) = self.state.lock() else {
            return false;
        };
        state.outcomes.get(ticket.0 as usize).is_some()
    }
    fn wait(&self, ticket: Ticket) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while !matches!(state.outcomes.get(ticket.0 as usize), Some(Some(_))) {
            state = self
                .wake
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if matches!(state.outcomes.get(ticket.0 as usize), Some(Some(true))) {
            return Ok(());
        }
        Err(Error::Internal(format!(
            "the expert copy did not succeed: ticket {}",
            ticket.0
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use konyok_core::Bytes;

    use super::*;

    fn fixture(tag: &str, experts: u32, slots: u32) -> Result<ExpertBank<HostBackend>> {
        let stride: u64 = 64;
        let path = std::env::temp_dir().join(format!("bank_{tag}_{}.bin", std::process::id()));
        std::fs::write(&path, vec![9u8; experts as usize * stride as usize]).ok();
        let layout = BankLayout {
            layers: vec![LayerLayout {
                expert_count: experts,
                projections: vec![ProjectionLayout {
                    class: SlotClass {
                        ggml_type: 0,
                        bytes_per_expert: stride,
                    },
                    src: ExpertSrc {
                        file: path,
                        offset: 0,
                        stride,
                    },
                }],
            }],
        };
        let tiers = ExpertTiers {
            resident_all: slots >= experts,
            device_bytes: Bytes(slots as u64 * stride),
            host_bytes: Bytes(0),
            disk_bytes: Bytes(0),
            min_pool_bytes: Bytes(0),
        };
        ExpertBank::new(layout, tiers, HostBackend::new(2))
    }

    #[test]
    fn demand_hit_miss_evict_accounting() -> Result<(), Error> {
        let bank = fixture("hits", 8, 4)?;
        let first = bank.demand(0, &[0, 1, 2, 3])?;
        bank.join(&first.loading)?;
        assert_eq!(bank.stats()?.misses, 4);
        assert_eq!(bank.stats()?.evictions, 0);
        assert_eq!(bank.demand(0, &[0, 1, 2, 3])?.ready.len(), 4);
        assert_eq!(bank.stats()?.hits, 4);
        let third = bank.demand(0, &[4, 5, 6, 7])?;
        bank.join(&third.loading)?;
        assert_eq!(bank.stats()?.evictions, 4);
        assert!(bank.slot_of(0, 0).is_none());
        assert!(bank.slot_of(0, 4).is_some());
        Ok(())
    }

    #[test]
    fn prefetch_then_demand_counts_prefetch_hits() -> Result<(), Error> {
        let bank = fixture("pf", 8, 2)?;
        let tickets = bank.prefetch(0, &[(6, 0.9), (5, 0.4)], None)?;
        bank.join(&tickets)?;
        assert!(bank.slot_of(0, 6).is_some());
        assert_eq!(bank.demand(0, &[6])?.ready.len(), 1);
        let stats = bank.stats()?;
        assert_eq!(stats.prefetch_hits, 1);
        assert_eq!(stats.hits, 1);
        Ok(())
    }

    #[test]
    fn prefetch_protection_lastes_two_generations_then_wastes() -> Result<(), Error> {
        let bank = fixture("prot", 8, 2)?;
        let demand = bank.demand(0, &[0])?;
        bank.join(&demand.loading)?;
        bank.pin(0, 0)?;
        bank.join(&bank.prefetch(0, &[(2, 0.8)], None)?)?;
        assert!(bank.prefetch(0, &[(3, 0.7)], None)?.is_empty());
        assert_eq!(bank.stats()?.evictions, 0);
        let tickets = bank.prefetch(0, &[(4, 0.6)], None)?;
        bank.join(&tickets)?;
        let stats = bank.stats()?;
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.prefetch_wasted, 1);
        assert!(bank.slot_of(0, 2).is_none());
        assert!(bank.slot_of(0, 4).is_some());
        Ok(())
    }

    #[test]
    fn pinned_experts_are_never_evicted() -> Result<(), Error> {
        let bank = fixture("pin", 8, 2)?;
        let demand = bank.demand(0, &[0, 1])?;
        bank.join(&demand.loading)?;
        bank.pin(0, 0)?;
        let demand = bank.demand(0, &[2])?;
        bank.join(&demand.loading)?;
        assert!(bank.slot_of(0, 0).is_some());
        assert!(bank.slot_of(0, 1).is_none());
        assert_eq!(bank.stats()?.evictions, 1);
        bank.unpin(0, 0)?;
        let demand = bank.demand(0, &[3])?;
        bank.join(&demand.loading)?;
        assert!(bank.slot_of(0, 0).is_none());
        assert!(bank.slot_of(0, 2).is_some());
        Ok(())
    }

    #[test]
    fn demand_larger_than_the_pool_is_an_error() -> Result<(), Error> {
        let bank = fixture("over", 4, 2)?;
        assert!(bank.demand(0, &[0, 1, 2, 3]).is_err());
        assert_eq!(bank.stats()?.evictions, 0);
        Ok(())
    }

    #[test]
    fn demand_never_evicts_an_expert_of_the_same_demand() -> Result<(), Error> {
        let bank = fixture("same", 8, 1)?;
        let demand = bank.demand(0, &[0])?;
        bank.join(&demand.loading)?;
        assert!(bank.demand(0, &[0, 1]).is_err());
        assert!(bank.slot_of(0, 0).is_some());
        assert!(bank.slot_of(0, 1).is_none());
        Ok(())
    }

    #[test]
    fn remap_table_matches_slot_of() -> Result<(), Error> {
        let bank = fixture("remap", 8, 4)?;
        let demand = bank.demand(0, &[0, 1, 2, 3])?;
        bank.join(&demand.loading)?;
        let remap = bank.remap(0)?;
        assert_eq!(remap.len(), 8);
        for expert in 0..8u32 {
            assert_eq!(
                remap[expert as usize],
                bank.slot_of(0, expert).unwrap_or(ABSENT)
            );
        }
        let demand = bank.demand(0, &[4, 5])?;
        bank.join(&demand.loading)?;
        let remap = bank.remap(0)?;
        assert_eq!(remap[0], ABSENT);
        assert_ne!(remap[4], ABSENT);
        for expert in 0..8u32 {
            assert_eq!(
                remap[expert as usize],
                bank.slot_of(0, expert).unwrap_or(ABSENT)
            );
        }
        Ok(())
    }

    #[test]
    fn bytes_read_match_the_misses_and_prefetches() -> Result<(), Error> {
        let bank = fixture("bytes", 8, 4)?;
        let demand = bank.demand(0, &[0, 1])?;
        bank.join(&demand.loading)?;
        bank.join(&bank.prefetch(0, &[(2, 0.6)], None)?)?;
        let stats = bank.stats()?;
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.bytes_in.ssd_to_host, 3 * 64);
        assert_eq!(stats.bytes_in.host_to_device, 0);
        assert_eq!(bank.demand(0, &[0])?.ready.len(), 1);
        assert_eq!(bank.stats()?.bytes_in.ssd_to_host, 3 * 64);
        Ok(())
    }

    #[test]
    fn concurrent_demand_and_prefetch_stress() -> Result<(), Error> {
        let bank = Arc::new(fixture("stress", 64, 8)?);
        let mut handles = Vec::new();
        for thread in 0..4u64 {
            let bank = Arc::clone(&bank);
            handles.push(std::thread::spawn(move || {
                let mut step = 0u64;
                while step < 60 {
                    let expert = ((step + thread) % 64) as u32;
                    if let Ok(demand) = bank.demand(0, &[expert, (expert + 1) % 64]) {
                        bank.join(&demand.loading)?;
                    }
                    if step.is_multiple_of(3) {
                        let _ = bank.prefetch(0, &[((expert + 7) % 64, 0.5)], None);
                    }
                    step += 1;
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| Error::Internal("a stress thread failed".into()))??;
        }
        let stats = bank.stats()?;
        assert!(stats.bytes_in.ssd_to_host > 0);
        assert!(stats.misses > 0);
        Ok(())
    }
}
