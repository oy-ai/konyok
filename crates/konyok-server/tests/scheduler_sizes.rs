// SPDX-License-Identifier: Apache-2.0

//! The scheduler sizes a server tries while memory is refused.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_server::config::{SchedulerOverride, ServerOptions};

fn sizes(options: &ServerOptions, max_running: Option<usize>) -> Vec<(usize, usize)> {
    options
        .scheduler_sizes("tiny", 4096, max_running)
        .iter()
        .map(|size| (size.slots.n_slots, size.prompt_cache_pages))
        .collect()
}

#[test]
fn defaults_shrink_in_two_steps() {
    let options = ServerOptions::default();
    assert_eq!(sizes(&options, None), [(2, 64), (2, 0), (1, 0)]);
    assert_eq!(sizes(&options, Some(1)), [(1, 64), (1, 0)]);
}

#[test]
fn set_values_stay() {
    let mut options = ServerOptions::default();
    options.scheduler.n_slots = Some(3);
    assert_eq!(sizes(&options, None), [(3, 64), (3, 0)]);
    options.scheduler_per_model.insert(
        "tiny".into(),
        SchedulerOverride {
            prompt_cache_pages: Some(32),
            ..SchedulerOverride::default()
        },
    );
    assert_eq!(sizes(&options, None), [(3, 32)]);
    let mut fixed = ServerOptions::default();
    fixed.scheduler.kv_pages = Some(40);
    assert_eq!(sizes(&fixed, None).len(), 1);
}

#[test]
fn first_entry_is_todays() {
    let options = ServerOptions::default();
    for max_running in [None, Some(1), Some(8)] {
        assert_eq!(
            options.scheduler_sizes("tiny", 4096, max_running)[0],
            options.scheduler_capped("tiny", 4096, max_running)
        );
    }
}
