// SPDX-License-Identifier: Apache-2.0

//! The admission math, kept pure so it is tested without an OS:
//!
//! ```text
//! pending(p)  = min(in_flight(p), max(0, planned(p) − footprint(p)))   per process p (and us)
//! headroom    = available − Σ pending − reserve
//! wire_room   = wire_limit − wired − Σ pending           (GPU pools only: Metal buffers are wired)
//! gpu_room    = recommended_max − allocated              (GPU pools only: this process's Metal set)
//! admit(need) ⇔ need ≤ headroom ∧ need ≤ wire_room ∧ need ≤ gpu_room
//! ```
//!
//! `pending` is what a process promised itself but the OS does not show yet: a load in progress
//! (planned 400 GB, 30 GB copied so far) or mmapped weights whose clean pages the OS still counts
//! as reclaimable while they load. Only allocations still in flight can be pending: once a load
//! finished (the registry calls `Ticket::materialize`), the OS shows it however it counts it.
//! Subtracting it is what stops two loads from both fitting into the same free
//! memory, and a new load from counting a resident model's page cache as free.

use konyok_core::Bytes;
use serde::{Deserialize, Serialize};

use crate::sys::SystemMemory;

/// The default reserve kept for the OS, the GUI and everything that is not konyok:
/// 12.5 % of RAM clamped to [1.5 GiB, 8 GiB] up to 80 GiB of RAM, 10 % above that
/// (16 GB laptop: 2 GiB; 48 GB Mac: 6 GiB; 512 GB Mac Studio: 51.2 GiB).
pub fn default_reserve(total: Bytes) -> Bytes {
    if total <= Bytes::gib(80) {
        Bytes((total.0 / 8).clamp(Bytes::mib(1536).0, Bytes::gib(8).0))
    } else {
        Bytes(total.0 / 10)
    }
}

/// What a process has planned but the OS does not show yet. An unknown footprint counts the whole
/// plan (conservative).
pub fn pending(planned: Bytes, footprint: Option<Bytes>) -> Bytes {
    match footprint {
        Some(f) => planned.saturating_sub(f),
        None => planned,
    }
}

/// One admission decision's inputs and result, also reported by `/status`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    pub total: Bytes,
    pub available: Bytes,
    pub reserve: Bytes,
    /// Σ pending of the other konyok processes.
    pub pending_others: Bytes,
    /// This process's pending.
    pub pending_own: Bytes,
    /// `available − pending − reserve`: what a new allocation may take.
    pub headroom: Bytes,
    /// Room under the system wired ceiling (GPU pools).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_room: Option<Bytes>,
    /// Room in this process's Metal working set (GPU pools).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_room: Option<Bytes>,
}

impl Budget {
    /// The budget for an allocation in a RAM pool (`gpu`: it is wired for the GPU), with the
    /// optional Metal working set `(recommended_max, allocated)`.
    pub fn compute(
        mem: &SystemMemory,
        reserve: Bytes,
        pending_others: Bytes,
        pending_own: Bytes,
        gpu: bool,
        working_set: Option<(Bytes, Bytes)>,
    ) -> Budget {
        let pending = pending_others.saturating_add(pending_own);
        let headroom = mem
            .available
            .saturating_sub(pending)
            .saturating_sub(reserve);
        let wire_room = if gpu {
            mem.wire_limit
                .map(|l| l.saturating_sub(mem.wired).saturating_sub(pending))
        } else {
            None
        };
        let gpu_room = if gpu {
            working_set.map(|(max, used)| max.saturating_sub(used))
        } else {
            None
        };
        Budget {
            total: mem.total,
            available: mem.available,
            reserve,
            pending_others,
            pending_own,
            headroom,
            wire_room,
            gpu_room,
        }
    }

    /// The most a single allocation may take now.
    pub fn room(&self) -> Bytes {
        let mut r = self.headroom;
        if let Some(w) = self.wire_room {
            r = r.min(w);
        }
        if let Some(g) = self.gpu_room {
            r = r.min(g);
        }
        r
    }

    /// `Ok` when `need` fits; else the reason, in words a user can act on.
    pub fn check(&self, owner: &str, need: Bytes) -> Result<(), String> {
        if need <= self.room() {
            return Ok(());
        }
        let pending = self.pending_others.saturating_add(self.pending_own);
        let os_name = if cfg!(target_vendor = "apple") {
            "macOS"
        } else {
            "the OS"
        };
        let mut why = format!(
            "{owner} needs {need}, the system has {} available ({} RAM), {} kept in reserve for \
             {os_name} and other apps",
            self.available, self.total, self.reserve
        );
        if pending > Bytes::ZERO {
            why.push_str(&format!(
                ", {pending} promised to loads in progress ({} by other konyok processes)",
                self.pending_others
            ));
        }
        if need > self.headroom {
            why.push_str(&format!(": {} free for konyok", self.headroom));
        } else if let Some(w) = self.wire_room.filter(|w| need > *w) {
            why.push_str(&format!(": only {w} left under the GPU wired limit"));
        } else if let Some(g) = self.gpu_room.filter(|g| need > *g) {
            why.push_str(&format!(
                ": only {g} left in the Metal working set (recommendedMaxWorkingSetSize)"
            ));
        }
        why.push_str(
            ". Free memory (quit apps, unload models), use a smaller model or context, or lower \
             the reserve with --mem-reserve / KONYOK_MEM_RESERVE",
        );
        Err(why)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem(total_gib: u64, avail_gib: u64) -> SystemMemory {
        SystemMemory {
            total: Bytes::gib(total_gib),
            available: Bytes::gib(avail_gib),
            free: Bytes::gib(avail_gib),
            wired: Bytes::gib(4),
            compressed: Bytes::ZERO,
            wire_limit: Some(Bytes::gib(total_gib * 3 / 4)),
        }
    }

    /// The clamp rule at its points: 12.5 % of RAM within [1.5 GiB, 8 GiB] up to 80 GiB of
    /// RAM, 10 % above it; 80 GiB itself hits the 8 GiB cap in either branch.
    #[test]
    fn default_reserve_clamps_the_share() {
        let table = [
            (8, Bytes::mib(1536)),
            (16, Bytes::gib(2)),
            (32, Bytes::gib(4)),
            (48, Bytes::gib(6)),
            (64, Bytes::gib(8)),
            (80, Bytes::gib(8)),
            (512, Bytes(Bytes::gib(512).0 / 10)),
        ];
        for (total_gib, reserve) in table {
            assert_eq!(default_reserve(Bytes::gib(total_gib)), reserve);
        }
    }

    #[test]
    fn pending_is_plan_minus_footprint() {
        assert_eq!(pending(Bytes::gib(10), Some(Bytes::gib(3))), Bytes::gib(7));
        assert_eq!(pending(Bytes::gib(10), Some(Bytes::gib(30))), Bytes::ZERO);
        assert_eq!(pending(Bytes::gib(10), None), Bytes::gib(10));
    }

    #[test]
    fn headroom_subtracts_pending_and_reserve() {
        let b = Budget::compute(
            &mem(48, 30),
            Bytes::gib(8),
            Bytes::gib(6),
            Bytes::ZERO,
            false,
            None,
        );
        assert_eq!(b.headroom, Bytes::gib(16));
        assert!(b.check("qwen", Bytes::gib(16)).is_ok());
        let e = b.check("qwen", Bytes::gib(17)).unwrap_err();
        assert!(e.contains("needs 17.00 GiB"), "{e}");
        assert!(e.contains("8.00 GiB kept in reserve"), "{e}");
        assert!(e.contains("6.00 GiB promised"), "{e}");
        assert!(e.contains("--mem-reserve"), "{e}");
        let b = Budget::compute(
            &mem(48, 30),
            Bytes::gib(8),
            Bytes::ZERO,
            Bytes::gib(20),
            false,
            None,
        );
        assert_eq!(b.headroom, Bytes::gib(2));
        let b = Budget::compute(
            &mem(48, 5),
            Bytes::gib(8),
            Bytes::ZERO,
            Bytes::ZERO,
            false,
            None,
        );
        assert_eq!(b.headroom, Bytes::ZERO);
        assert!(b.check("x", Bytes(1)).is_err());
        assert!(b.check("x", Bytes::ZERO).is_ok());
    }

    #[test]
    fn the_art_panic_would_have_been_refused() {
        let m = SystemMemory {
            total: Bytes::gib(512),
            available: Bytes::gib(60),
            free: Bytes::gib(10),
            wired: Bytes::gib(420),
            compressed: Bytes::gib(8),
            wire_limit: Some(Bytes::gib(480)),
        };
        let reserve = default_reserve(m.total);
        let b = Budget::compute(&m, reserve, Bytes::ZERO, Bytes::ZERO, true, None);
        let e = b
            .check("konyok-engine-qwen4fd", Bytes::gib(67))
            .unwrap_err();
        assert!(e.contains("needs 67.00 GiB"), "{e}");
        assert_eq!(b.wire_room, Some(Bytes::gib(60)));
        assert_eq!(b.room(), b.headroom.min(Bytes::gib(60)));
    }

    #[test]
    fn gpu_pools_respect_wire_limit_and_working_set() {
        let mut m = mem(48, 40);
        m.wired = Bytes::gib(30);
        m.wire_limit = Some(Bytes::gib(36));
        let b = Budget::compute(
            &m,
            Bytes::gib(8),
            Bytes::ZERO,
            Bytes::ZERO,
            true,
            Some((Bytes::gib(36), Bytes::gib(33))),
        );
        assert_eq!(b.headroom, Bytes::gib(32));
        assert_eq!(b.wire_room, Some(Bytes::gib(6)));
        assert_eq!(b.gpu_room, Some(Bytes::gib(3)));
        let e = b.check("m", Bytes::gib(4)).unwrap_err();
        assert!(e.contains("Metal working set"), "{e}");
        let e = Budget {
            gpu_room: None,
            ..b
        }
        .check("m", Bytes::gib(7))
        .unwrap_err();
        assert!(e.contains("wired limit"), "{e}");
        let h = Budget::compute(&m, Bytes::gib(8), Bytes::ZERO, Bytes::ZERO, false, None);
        assert!(h.check("m", Bytes::gib(30)).is_ok());
    }
}

/// Kani bounded proofs (`cargo kani`, nightly): the admission arithmetic over ledger rows is total
/// and every room or pending it reports obeys its contract on arbitrary u64 inputs.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Error messages are not proved: formatting them symbolically only costs solver time.
    fn no_format(_: std::fmt::Arguments<'_>) -> String {
        String::new()
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::unwind(4)]
    fn admission_arithmetic_is_total() {
        let total = Bytes(kani::any::<u64>());
        let reserve = default_reserve(total);
        assert!(reserve.0 >= Bytes::mib(1536).0);
        if total <= Bytes::gib(80) {
            assert!(reserve.0 <= Bytes::gib(8).0);
        }
        let planned = Bytes(kani::any::<u64>());
        let footprint = if kani::any::<bool>() {
            Some(Bytes(kani::any::<u64>()))
        } else {
            None
        };
        let pending_value = pending(planned, footprint);
        assert!(pending_value.0 <= planned.0);
        if let Some(finished) = footprint
            && finished.0 <= planned.0
        {
            assert!(pending_value.0 + finished.0 == planned.0);
        }
        let mut budget = Budget::default();
        budget.headroom = Bytes(kani::any::<u64>());
        budget.wire_room = if kani::any::<bool>() {
            Some(Bytes(kani::any::<u64>()))
        } else {
            None
        };
        budget.gpu_room = if kani::any::<bool>() {
            Some(Bytes(kani::any::<u64>()))
        } else {
            None
        };
        let room = budget.room();
        assert!(room.0 <= budget.headroom.0);
        let need = Bytes(kani::any::<u64>());
        if let Ok(()) = budget.check("konyok serve", need) {
            assert!(need.0 <= room.0);
        }
    }
}
