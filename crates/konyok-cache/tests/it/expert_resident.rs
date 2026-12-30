// SPDX-License-Identifier: Apache-2.0

//! Routed ids through `resident_slots` over a backend that copies at once: repeated ids share
//! a slot, resident experts are not copied again, evicted slots are reused and bad inputs are
//! refused before any copy starts.

use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use konyok_cache::experts::bank::{
    BankBackend, BankLayout, ExpertBank, ExpertSrc, LayerLayout, PoolId, ProjectionLayout,
    SlotClass, Ticket,
};
use konyok_cache::experts::resident::resident_slots;
use konyok_core::{Bytes, Error, Result};
use konyok_memguard::ExpertTiers;

const EXPERTS: u32 = 8;
const FIRST_STRIDE: u64 = 64;
const SECOND_STRIDE: u64 = 32;
const SLOTS: u32 = 4;

#[derive(Clone, Debug)]
struct CopyingBackend {
    pools: Arc<Mutex<Vec<Vec<Vec<u8>>>>>,
    copies: Arc<AtomicUsize>,
    next_ticket: Arc<AtomicUsize>,
}

impl CopyingBackend {
    fn new() -> Self {
        Self {
            pools: Arc::new(Mutex::new(Vec::new())),
            copies: Arc::new(AtomicUsize::new(0)),
            next_ticket: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn copy_count(&self) -> usize {
        self.copies.load(Ordering::SeqCst)
    }
}

impl BankBackend for CopyingBackend {
    fn allocate_pool(&self, class: &SlotClass, slots: u32) -> Result<PoolId> {
        let mut pools = self
            .pools
            .lock()
            .map_err(|err| Error::Internal(format!("the pool lock is poisoned: {err}")))?;
        pools.push(vec![
            vec![0u8; class.bytes_per_expert as usize];
            slots as usize
        ]);
        Ok(PoolId(pools.len() as u32 - 1))
    }

    fn copy_in(&self, pool: PoolId, slot: u32, src: &ExpertSrc, expert: u32) -> Result<Ticket> {
        let start = src.offset + u64::from(expert) * src.stride;
        let mut bytes = vec![0u8; src.stride as usize];
        let mut file = std::fs::File::open(&src.file)
            .map_err(|err| Error::Internal(format!("cannot open {}: {err}", src.file.display())))?;
        file.seek(SeekFrom::Start(start))
            .map_err(|err| Error::Internal(format!("the seek failed: {err}")))?;
        file.read_exact(&mut bytes)
            .map_err(|err| Error::Internal(format!("the read failed: {err}")))?;
        let mut pools = self
            .pools
            .lock()
            .map_err(|err| Error::Internal(format!("the pool lock is poisoned: {err}")))?;
        let entry = &mut pools[pool.0 as usize][slot as usize];
        entry.clear();
        entry.extend_from_slice(&bytes);
        drop(pools);
        self.copies.fetch_add(1, Ordering::SeqCst);
        let ticket = self.next_ticket.fetch_add(1, Ordering::SeqCst);
        Ok(Ticket(ticket as u32))
    }

    fn poll(&self, _ticket: Ticket) -> bool {
        true
    }

    fn wait(&self, _ticket: Ticket) -> Result<()> {
        Ok(())
    }
}

fn source_file(tag: &str) -> Result<PathBuf> {
    let path =
        std::env::temp_dir().join(format!("expert_resident_{tag}_{}.bin", std::process::id()));
    let mut bytes = vec![0u8; EXPERTS as usize * (FIRST_STRIDE + SECOND_STRIDE) as usize];
    for expert in 0..EXPERTS {
        bytes[expert as usize * FIRST_STRIDE as usize] = expert as u8 + 1;
        let second = EXPERTS as u64 * FIRST_STRIDE + u64::from(expert) * SECOND_STRIDE;
        bytes[second as usize] = expert as u8 + 101;
    }
    std::fs::write(&path, &bytes)
        .map_err(|err| Error::Internal(format!("cannot write {}: {err}", path.display())))?;
    Ok(path)
}

fn fixture(tag: &str, backend: CopyingBackend) -> Result<ExpertBank<CopyingBackend>> {
    let file = source_file(tag)?;
    let layout = BankLayout {
        layers: vec![LayerLayout {
            expert_count: EXPERTS,
            projections: vec![
                ProjectionLayout {
                    class: SlotClass {
                        ggml_type: 0,
                        bytes_per_expert: FIRST_STRIDE,
                    },
                    src: ExpertSrc {
                        file: file.clone(),
                        offset: 0,
                        stride: FIRST_STRIDE,
                    },
                },
                ProjectionLayout {
                    class: SlotClass {
                        ggml_type: 1,
                        bytes_per_expert: SECOND_STRIDE,
                    },
                    src: ExpertSrc {
                        file,
                        offset: EXPERTS as u64 * FIRST_STRIDE,
                        stride: SECOND_STRIDE,
                    },
                },
            ],
        }],
    };
    let tiers = ExpertTiers {
        resident_all: false,
        device_bytes: Bytes(SLOTS as u64 * (FIRST_STRIDE + SECOND_STRIDE)),
        host_bytes: Bytes(0),
        disk_bytes: Bytes(0),
        min_pool_bytes: Bytes(0),
    };
    ExpertBank::new(layout, tiers, backend)
}

fn assert_bytes(backend: &CopyingBackend, slots: &[i32], experts: &[i32]) -> Result<()> {
    let pools = backend
        .pools
        .lock()
        .map_err(|err| Error::Internal(format!("the pool lock is poisoned: {err}")))?;
    for (position, expert) in experts.iter().enumerate() {
        let slot = slots[position] as usize;
        assert_eq!(pools[0][slot][0], *expert as u8 + 1);
        assert_eq!(pools[1][slot][0], *expert as u8 + 101);
    }
    Ok(())
}

#[test]
fn repeated_experts_share_a_slot() -> Result<(), Error> {
    let backend = CopyingBackend::new();
    let bank = fixture("repeated", backend.clone())?;
    let ids = [5, 2, 5, 7, 2, 0];
    let slots = resident_slots(&bank, 0, &ids)?;
    assert_eq!(slots.len(), ids.len());
    for slot in &slots {
        assert!(*slot < SLOTS as i32);
    }
    assert_eq!(slots[0], slots[2]);
    assert_eq!(slots[1], slots[4]);
    let distinct: BTreeSet<i32> = slots.iter().copied().collect();
    assert_eq!(distinct.len(), 4);
    assert_bytes(&backend, &slots, &ids)?;
    let stats = bank.stats()?;
    assert_eq!(stats.misses, 4);
    assert_eq!(stats.hits, 0);
    Ok(())
}

#[test]
fn resident_experts_are_not_copied_again() -> Result<(), Error> {
    let backend = CopyingBackend::new();
    let bank = fixture("resident", backend.clone())?;
    let first = resident_slots(&bank, 0, &[5, 2, 5, 7, 2, 0])?;
    let again = resident_slots(&bank, 0, &[0, 7])?;
    assert_eq!(again, vec![first[5], first[3]]);
    let stats = bank.stats()?;
    assert_eq!(stats.misses, 4);
    assert_eq!(stats.hits, 2);
    assert_eq!(backend.copy_count(), 8);
    Ok(())
}

#[test]
fn slots_are_reused() -> Result<(), Error> {
    let backend = CopyingBackend::new();
    let bank = fixture("reused", backend.clone())?;
    resident_slots(&bank, 0, &[5, 2, 7, 0])?;
    let reused = resident_slots(&bank, 0, &[1, 3])?;
    assert_bytes(&backend, &reused, &[1, 3])?;
    assert_eq!(bank.stats()?.evictions, 2);
    let back = resident_slots(&bank, 0, &[5, 2, 7, 0])?;
    assert_bytes(&backend, &back, &[5, 2, 7, 0])?;
    Ok(())
}

#[test]
fn too_many_experts_are_refused() -> Result<(), Error> {
    let backend = CopyingBackend::new();
    let bank = fixture("too_many", backend.clone())?;
    let error = resident_slots(&bank, 0, &[0, 1, 2, 3, 4]).unwrap_err();
    let Error::InvalidInput(message) = &error else {
        panic!("expected InvalidInput, got {error:?}");
    };
    assert!(message.contains('5'));
    assert!(message.contains('4'));
    let stats = bank.stats()?;
    assert_eq!(stats.misses, 0);
    assert_eq!(backend.copy_count(), 0);
    Ok(())
}

#[test]
fn bad_input_is_refused() -> Result<(), Error> {
    let backend = CopyingBackend::new();
    let bank = fixture("bad", backend.clone())?;
    assert!(matches!(
        resident_slots(&bank, 0, &[-1]),
        Err(Error::InvalidInput(_))
    ));
    assert!(resident_slots(&bank, 0, &[8]).is_err());
    assert!(resident_slots(&bank, 1, &[0]).is_err());
    assert!(resident_slots(&bank, 0, &[])?.is_empty());
    let stats = bank.stats()?;
    assert_eq!(stats.misses, 0);
    assert_eq!(stats.hits, 0);
    assert_eq!(backend.copy_count(), 0);
    Ok(())
}
