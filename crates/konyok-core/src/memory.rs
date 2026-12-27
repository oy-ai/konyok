// SPDX-License-Identifier: Apache-2.0

//! Byte accounting shared by every allocation site and the L4 memory manager.

use serde::{Deserialize, Serialize};
use std::fmt;

/// A byte count.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Bytes(pub u64);

impl Bytes {
    pub const ZERO: Bytes = Bytes(0);

    pub const fn mib(n: u64) -> Bytes {
        Bytes(n << 20)
    }

    pub const fn gib(n: u64) -> Bytes {
        Bytes(n << 30)
    }

    pub const fn as_mib(self) -> u64 {
        self.0 >> 20
    }

    pub const fn saturating_add(self, o: Bytes) -> Bytes {
        Bytes(self.0.saturating_add(o.0))
    }

    pub const fn saturating_sub(self, o: Bytes) -> Bytes {
        Bytes(self.0.saturating_sub(o.0))
    }

    /// `None` on overflow (use for sizes computed from untrusted shapes).
    pub const fn checked_add(self, o: Bytes) -> Option<Bytes> {
        match self.0.checked_add(o.0) {
            Some(v) => Some(Bytes(v)),
            None => None,
        }
    }
}

impl fmt::Display for Bytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 >= 1 << 30 {
            write!(f, "{:.2} GiB", self.0 as f64 / (1u64 << 30) as f64)
        } else {
            write!(f, "{} MiB", self.as_mib())
        }
    }
}

/// Where memory lives. `Device(i)` is the i-th device of the backend plugin named by the pool.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    /// Pageable host RAM (incl. mmapped weights once touched).
    Host,
    /// Pinned host RAM (staging for offload / expert streaming).
    HostPinned,
    /// Device memory of `backend` (plugin id) device `index`.
    Device { backend: String, index: usize },
}

/// What one owner (a model, a cache, a scratch pool) holds, by category. Reported on `/status`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryUsage {
    pub weights: Bytes,
    pub kv_cache: Bytes,
    pub recurrent_state: Bytes,
    pub prompt_cache: Bytes,
    pub scratch: Bytes,
    pub adapters: Bytes,
}

impl MemoryUsage {
    pub fn total(&self) -> Bytes {
        self.weights
            .saturating_add(self.kv_cache)
            .saturating_add(self.recurrent_state)
            .saturating_add(self.prompt_cache)
            .saturating_add(self.scratch)
            .saturating_add(self.adapters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals() {
        let u = MemoryUsage {
            weights: Bytes::gib(7),
            kv_cache: Bytes::mib(512),
            ..Default::default()
        };
        assert_eq!(u.total(), Bytes((7 << 30) + (512 << 20)));
        assert_eq!(Bytes::mib(3).to_string(), "3 MiB");
    }
}
