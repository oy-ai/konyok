// SPDX-License-Identifier: Apache-2.0

//! The system memory guard on the CLI paths (docs/memory-guard.md): `--mem-reserve` /
//! `KONYOK_MEM_RESERVE` install the process's [`MemGuard`]; `bench`, `dump` and `spec` admit their
//! weights and KV cache through it before allocating (`serve` does through the registry's memory
//! manager), so a bench beside a loaded server fails fast with a clear message instead of
//! pushing the machine into swap or a watchdog panic.

use konyok_core::{Bytes, DType, Result};
use konyok_graph::cache::{CacheLayout, LayerCacheKind};
use konyok_memguard::{GuardConfig, MemGuard, Ticket};

/// Install the process's guard from the environment and the `--mem-reserve` flag (which wins).
pub fn install(reserve: Option<&str>) -> Result<()> {
    let mut cfg = GuardConfig::from_env()?;
    if let Some(r) = reserve {
        cfg.reserve = Some(konyok_memguard::parse_reserve(r)?);
    }
    let g = MemGuard::install_global(cfg);
    if let Ok(b) = g.budget("host") {
        tracing::debug!(
            enabled = g.config().enabled,
            reserve = %b.reserve,
            available = %b.available,
            headroom = %b.headroom,
            "memory guard"
        );
    }
    Ok(())
}

/// The memory pool of a device selector (`metal:0`; every CPU backend is `host`).
fn pool(device: &str) -> String {
    device
        .parse()
        .ok()
        .and_then(|s| konyok_runtime::pool_of(&s).ok())
        .map(|p| p.0)
        .unwrap_or_else(|| device.to_string())
}

/// Admit `bytes` for `owner` on `device`; hold the ticket while the memory is.
pub fn admit(owner: &str, device: &str, bytes: Bytes) -> Result<Ticket> {
    MemGuard::global().admit(owner, &pool(device), bytes)
}

/// What a contiguous cache of `n_ctx` positions over `layout` takes (one sequence; quantised KV
/// counted as F16, an upper bound).
pub fn cache_bytes(layout: &CacheLayout, n_ctx: usize) -> Bytes {
    let n_ctx = n_ctx as u64;
    let b = layout.layers.iter().fold(0u64, |a, l| {
        a.saturating_add(match l {
            LayerCacheKind::Kv {
                n_head_kv,
                head_dim,
                dtype,
                ..
            } => {
                let elem = match dtype {
                    DType::F32 => 4,
                    _ => 2,
                };
                2u64.saturating_mul((*n_head_kv * *head_dim) as u64)
                    .saturating_mul(n_ctx)
                    .saturating_mul(elem)
            }
            LayerCacheKind::Recurrent {
                conv_elems,
                state_elems,
            } => ((*conv_elems + *state_elems) as u64).saturating_mul(4),
            LayerCacheKind::Rows { width, elem, .. } => (*width as u64)
                .saturating_mul(n_ctx)
                .saturating_mul(elem.element_size().unwrap_or(4) as u64),
            LayerCacheKind::None => 0,
        })
    });
    Bytes(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_graph::cache::RowsPlace;

    #[test]
    fn cache_bytes_counts_kv_and_states() {
        let l = CacheLayout::sequential(vec![
            LayerCacheKind::Kv {
                n_head_kv: 8,
                head_dim: 128,
                dtype: DType::F16,
                rotation: None,
            },
            LayerCacheKind::Recurrent {
                conv_elems: 100,
                state_elems: 900,
            },
            LayerCacheKind::None,
        ]);
        assert_eq!(cache_bytes(&l, 1024), Bytes(2 * 8 * 128 * 1024 * 2 + 4000));
        let rows = |width, elem, place| LayerCacheKind::Rows { width, elem, place };
        let l = CacheLayout::sequential(vec![
            rows(1, DType::U32, RowsPlace::Host),
            rows(96, DType::F16, RowsPlace::Device),
        ]);
        assert_eq!(cache_bytes(&l, 1024), Bytes(4 * 1024 + 96 * 2 * 1024));
        assert_eq!(pool("metal:0"), "metal:0");
        assert_eq!(pool("flex"), "host");
    }
}
