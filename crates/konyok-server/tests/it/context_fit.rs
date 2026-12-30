// SPDX-License-Identifier: Apache-2.0

//! The context a model runs at is a pure fit of the scheduler config, the page bytes and the
//! machine's room: [`fit_context`].

use konyok_cache::{SchedulerConfig, SlotConfig};
use konyok_core::Bytes;
use konyok_server::ctx_auto::fit_context;

const PAGE_BYTES: u64 = 131_072;

/// Without room the floor stays: a trained 65536 runs at 4096, a trained 1000 keeps 1000, and no
/// trained length runs at 4096.
#[test]
fn without_room_the_floor_stays() {
    let cfg = SchedulerConfig::default();
    assert_eq!(
        fit_context(&cfg, PAGE_BYTES, Bytes::ZERO, Some(65_536)),
        4096
    );
    assert_eq!(fit_context(&cfg, PAGE_BYTES, Bytes::ZERO, Some(1000)), 1000);
    assert_eq!(fit_context(&cfg, PAGE_BYTES, Bytes::ZERO, None), 4096);
}

/// A fixed pool (`kv_pages`) sets the length: the smaller of the trained length and the pool.
#[test]
fn a_fixed_pool_sets_the_length() {
    let cfg = SchedulerConfig {
        kv_pages: Some(10),
        ..SchedulerConfig::default()
    };
    assert_eq!(
        fit_context(&cfg, PAGE_BYTES, Bytes::ZERO, Some(65_536)),
        2560
    );
}

/// The largest power of two that fits the room: 32768 of a trained 65536, a trained 10000 as it
/// is.
#[test]
fn the_greatest_power_of_two_that_fits() {
    let cfg = SchedulerConfig {
        slots: SlotConfig {
            n_slots: 1,
            ..SlotConfig::default()
        },
        ..SchedulerConfig::default()
    };
    let room = Bytes::mib(40);
    assert_eq!(fit_context(&cfg, PAGE_BYTES, room, Some(65_536)), 32_768);
    assert_eq!(fit_context(&cfg, PAGE_BYTES, room, Some(10_000)), 10_000);
}
