// SPDX-License-Identifier: Apache-2.0

//! The context a model runs at when its options leave it unset: the largest context whose KV
//! reservation fits the machine's room, as a pure function the model loader calls.

use konyok_cache::{PagedConfig, SchedulerConfig};
use konyok_core::Bytes;
use konyok_memguard::FLOOR_CTX;

/// The context length a model runs at, for the byte split it was trained at.
///
/// `most` is `trained`, or [`FLOOR_CTX`] when it is `None` or `Some(0)`. With `cfg.kv_pages`
/// set the pool is fixed: the smaller of `most` and `pages × cfg.page_tokens` is returned.
/// Otherwise a length fits when [`PagedConfig::for_sequences`] accepts
/// `cfg.page_tokens`, `cfg.slots.n_slots`, the length and `cfg.prompt_cache_pages`, and
/// its `n_pages × page_bytes` is at most three quarters of `room` (the rest is for scratch memory
/// and checkpoints). `most` is returned when it fits, else the largest power of two below `most`
/// that fits, but never less than the smaller of `most` and [`FLOOR_CTX`]; a length that fits
/// nowhere is returned anyway, and the KV reservation refuses it with its byte numbers.
pub fn fit_context(
    cfg: &SchedulerConfig,
    page_bytes: u64,
    room: Bytes,
    trained: Option<usize>,
) -> usize {
    let most = trained.filter(|&trained| trained > 0).unwrap_or(FLOOR_CTX);
    if let Some(pages) = cfg.kv_pages {
        return most.min(pages.saturating_mul(cfg.page_tokens));
    }
    let budget = room.0.saturating_mul(3) / 4;
    let fits = |length: usize| {
        PagedConfig::for_sequences(
            cfg.page_tokens,
            cfg.slots.n_slots,
            length,
            cfg.prompt_cache_pages,
        )
        .is_ok_and(|paged| (paged.n_pages as u64).saturating_mul(page_bytes) <= budget)
    };
    if fits(most) {
        return most;
    }
    let floor = most.min(FLOOR_CTX);
    let mut candidate = most.next_power_of_two() / 2;
    while candidate > floor && !fits(candidate) {
        candidate /= 2;
    }
    candidate.max(floor)
}
