// SPDX-License-Identifier: Apache-2.0

//! The memory-reservation hook (ARCHITECTURE.md §8.1: every holder reserves before allocating).
//!
//! `konyok-cache` sits below `konyok-runtime` (which owns the [`MemoryManager`] and its policies), so it
//! cannot name the manager (`konyok_runtime::MemoryManager`). It asks for memory through
//! [`MemoryReservation`] instead (dependency
//! inversion, like [`TokenSelector`](crate::TokenSelector)): the runtime implements the trait over
//! its manager (owner strings `"<model>/kv"`, `"<model>/prompt_cache"`), tests and bring-up use
//! [`Budget`] or [`Unlimited`].
//!
//! Who reserves here:
//! * the paged KV pool — once, at creation, for all of its pages (`n_slots × n_ctx` plus the
//!   prompt-cache headroom): admission control by construction, no allocation per token;
//! * every recurrent-state checkpoint (bonsai: ≈ 151 MB each) — at the moment it is taken;
//!   a refused checkpoint first makes the prompt cache evict by its policy, then is skipped.
//!
//! KV pages pinned by prompt-cache entries live *inside* the pool's reservation (they are pool
//! pages), so they are not reserved twice.

use konyok_core::{Bytes, Error, Result};
use std::any::Any;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Something that hands out memory. Implementations must be cheap to call and thread-safe.
pub trait MemoryReservation: Send + Sync + fmt::Debug {
    /// Reserve `bytes` for `owner`; `Err` with kind `OutOfMemory` when it does not fit. The
    /// returned [`Hold`] releases the amount when dropped.
    fn reserve(&self, owner: &str, bytes: Bytes) -> Result<Hold>;

    /// [`MemoryReservation::reserve`] of memory that is free as things stand: nothing is unloaded
    /// for it. Default: the same.
    fn reserve_free(&self, owner: &str, bytes: Bytes) -> Result<Hold> {
        self.reserve(owner, bytes)
    }
}

/// A reserved amount; released when dropped (the guard of the implementation is dropped).
pub struct Hold {
    bytes: Bytes,
    _guard: Option<Box<dyn Any + Send + Sync>>,
}

impl Hold {
    /// A hold backed by `guard` (e.g. `konyok_runtime::Reservation`), released when the hold drops.
    pub fn new(bytes: Bytes, guard: impl Any + Send + Sync) -> Hold {
        Hold {
            bytes,
            _guard: Some(Box::new(guard)),
        }
    }

    /// A hold that releases nothing (for [`Unlimited`]).
    pub fn untracked(bytes: Bytes) -> Hold {
        Hold {
            bytes,
            _guard: None,
        }
    }

    pub fn bytes(&self) -> Bytes {
        self.bytes
    }
}

impl fmt::Debug for Hold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hold").field("bytes", &self.bytes).finish()
    }
}

/// Never refuses (tests, golden runs).
#[derive(Debug, Clone, Copy, Default)]
pub struct Unlimited;

impl MemoryReservation for Unlimited {
    fn reserve(&self, _owner: &str, bytes: Bytes) -> Result<Hold> {
        Ok(Hold::untracked(bytes))
    }
}

#[derive(Debug, Default)]
struct BudgetState {
    budget: Bytes,
    used: Bytes,
    refused: u64,
}

/// A fixed budget shared by its clones (tests and single-model setups). The runtime's
/// `MemoryManager` plays this role in the engine.
#[derive(Debug, Clone, Default)]
pub struct Budget {
    inner: Arc<Mutex<BudgetState>>,
}

struct BudgetGuard {
    inner: Arc<Mutex<BudgetState>>,
    bytes: Bytes,
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        g.used = g.used.saturating_sub(self.bytes);
    }
}

impl Budget {
    pub fn new(budget: Bytes) -> Budget {
        Budget {
            inner: Arc::new(Mutex::new(BudgetState {
                budget,
                ..Default::default()
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, BudgetState> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Bytes currently held.
    pub fn used(&self) -> Bytes {
        self.lock().used
    }

    pub fn budget(&self) -> Bytes {
        self.lock().budget
    }

    /// Reservations refused so far.
    pub fn refused(&self) -> u64 {
        self.lock().refused
    }

    pub fn set_budget(&self, budget: Bytes) {
        self.lock().budget = budget;
    }
}

impl MemoryReservation for Budget {
    fn reserve(&self, owner: &str, bytes: Bytes) -> Result<Hold> {
        let mut g = self.lock();
        let after = g
            .used
            .checked_add(bytes)
            .ok_or_else(|| Error::InvalidInput(format!("{owner}: reservation size overflows")))?;
        if after > g.budget {
            g.refused += 1;
            return Err(Error::OutOfMemory(format!(
                "{owner} needs {bytes}: {} of {} used",
                g.used, g.budget
            )));
        }
        g.used = after;
        drop(g);
        Ok(Hold::new(
            bytes,
            BudgetGuard {
                inner: self.inner.clone(),
                bytes,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_reserves_releases_and_refuses() {
        let b = Budget::new(Bytes(100));
        let h = b.reserve("a", Bytes(60)).unwrap();
        assert_eq!(b.used(), Bytes(60));
        let e = b.reserve("b", Bytes(41)).unwrap_err();
        assert_eq!(e.kind(), konyok_core::ErrorKind::OutOfMemory);
        assert_eq!(b.refused(), 1);
        drop(h);
        assert_eq!(b.used(), Bytes::ZERO);
        let _h2 = b.reserve("b", Bytes(100)).unwrap();
        assert!(b.reserve("c", Bytes(u64::MAX)).is_err());
        assert_eq!(Unlimited.reserve("x", Bytes(5)).unwrap().bytes(), Bytes(5));
    }
}
