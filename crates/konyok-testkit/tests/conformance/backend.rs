// SPDX-License-Identifier: Apache-2.0

//! Backend plugins and runtime policies (owner: task runtime).
//!
//! * every `BackendPlugin`: counting and memory queries never panic (a compiled-in runtime without
//!   its driver reports zero devices or an error); CPU backends open device 0, refuse an index past
//!   the count, report host memory (Linux, macOS) and map to the `host` pool;
//! * every `MemoryPolicy`: the policy contract on random candidate sets (never a leased model,
//!   never a stranger, no duplicates, an eviction list that covers the shortage);
//! * every `OffloadPolicy`: total over its inputs.

#![allow(clippy::unwrap_used, clippy::panic)]

use super::linked;
use konyok_backend::{BackendRegistry, DeviceKind};
use konyok_core::{Bytes, ErrorKind};
use konyok_runtime::{Candidate, MemoryPolicyRegistry, OffloadRegistry, PoolId, ShortageAction};
use proptest::prelude::*;

#[test]
fn every_backend_without_hardware_requirements_opens() {
    let _ = linked();
    for b in BackendRegistry::all() {
        if b.kind() == DeviceKind::Cpu {
            b.open(0).unwrap();
        }
    }
}

#[test]
fn every_backend_counts_and_reports_memory_without_panicking() {
    let _ = linked();
    for b in BackendRegistry::all() {
        let n = b.device_count();
        for i in 0..n.max(1) + 1 {
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                b.memory(i).map(|m| (m.free, m.total))
            }));
            let r = caught.unwrap_or_else(|_| panic!("{}: memory({i}) panicked", b.id()));
            if let Ok((free, total)) = r {
                assert!(free <= total, "{}: free {free} > total {total}", b.id());
            }
        }
        if b.kind() == DeviceKind::Cpu {
            assert_eq!(n, 1, "{}", b.id());
            assert!(b.open(n).is_err(), "{}: opened index {n}", b.id());
            let spec = format!("{}:0", b.id()).parse().unwrap();
            assert_eq!(konyok_runtime::pool_of(&spec).unwrap(), PoolId::host());
            let (_, caps) = konyok_backend::open_with_caps(&spec).unwrap();
            assert!(caps.unified_memory, "{}: CPU memory is host memory", b.id());
            match b.memory(0) {
                Ok(m) => assert!(m.total > Bytes::ZERO),
                Err(e) => {
                    let reports = cfg!(any(target_os = "linux", target_os = "macos"));
                    assert!(!reports, "{}: {e}", b.id());
                    assert_eq!(e.kind(), ErrorKind::Unsupported);
                }
            }
        } else if n == 0 {
            let caught =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.open(0).is_err()));
            assert!(caught.is_ok(), "{}: open(0) panicked", b.id());
        } else {
            let spec = format!("{}:0", b.id()).parse().unwrap();
            assert_eq!(
                konyok_runtime::pool_of(&spec).unwrap(),
                PoolId(format!("{}:0", b.id()))
            );
        }
    }
}

fn candidates() -> impl Strategy<Value = Vec<Candidate>> {
    prop::collection::vec(
        (
            0u64..64,
            0usize..3,
            prop::sample::select(vec![1u32, 1, 5, 100]),
            0u64..1000,
        ),
        0..10,
    )
    .prop_map(|v| {
        v.into_iter()
            .enumerate()
            .map(|(i, (gib, leases, cost, last))| Candidate {
                model: format!("m{i}"),
                bytes: Bytes::gib(gib),
                leases,
                evict_cost: cost,
                last_used: last,
            })
            .collect()
    })
}

proptest! {
    #[test]
    fn every_memory_policy_keeps_its_contract(
        cands in candidates(),
        need in 1u64..200,
        free in 0u64..50,
    ) {
        let (need, free) = (Bytes::gib(need), Bytes::gib(free.min(need - 1)));
        for p in MemoryPolicyRegistry::all() {
            match p.on_shortage(need, free, &cands) {
                ShortageAction::Refuse => {}
                ShortageAction::Evict(ids) => {
                    prop_assert!(!ids.is_empty(), "{}: empty eviction list", p.id());
                    let mut freed = free;
                    for (k, id) in ids.iter().enumerate() {
                        prop_assert!(!ids[..k].contains(id), "{}: {id} twice", p.id());
                        let c = cands.iter().find(|c| &c.model == id);
                        prop_assert!(c.is_some(), "{}: {id} is not a candidate", p.id());
                        let c = c.unwrap();
                        prop_assert_eq!(c.leases, 0, "{}: evicts leased {}", p.id(), id);
                        freed = freed.saturating_add(c.bytes);
                    }
                    prop_assert!(freed >= need, "{}: frees {freed} < {need}", p.id());
                }
            }
        }
    }

    #[test]
    fn evict_idle_never_evicts_a_costlier_model_before_a_cheaper_idle_one(
        cands in candidates(),
        need in 1u64..200,
    ) {
        let p = MemoryPolicyRegistry::require("evict_idle").unwrap();
        if let ShortageAction::Evict(ids) = p.on_shortage(Bytes::gib(need), Bytes::ZERO, &cands) {
            let max_cost = ids
                .iter()
                .filter_map(|id| cands.iter().find(|c| &c.model == id))
                .map(|c| c.evict_cost)
                .max()
                .unwrap_or(0);
            for c in cands.iter().filter(|c| c.leases == 0 && c.evict_cost < max_cost) {
                prop_assert!(ids.contains(&c.model), "kept cheaper {} but evicted cost {max_cost}", c.model);
            }
        }
    }
}

#[test]
fn every_offload_policy_is_total() {
    let _ = linked();
    let names = [
        "blk.0.attn_q.weight",
        "blk.3.ffn_up_exps.weight",
        "",
        "output.weight",
    ];
    for p in OffloadRegistry::all() {
        for n in names {
            for (bytes, left) in [(0, 0), (1, 0), (u64::MAX, u64::MAX), (10, 1 << 40)] {
                let a = p.place("m", n, bytes, left);
                assert_eq!(
                    a,
                    p.place("m", n, bytes, left),
                    "{}: not deterministic",
                    p.id()
                );
            }
        }
    }
    assert!(OffloadRegistry::get("resident").is_some());
    assert!(OffloadRegistry::get("expert_lru").is_some());
}
