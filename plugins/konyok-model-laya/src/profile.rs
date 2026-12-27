// SPDX-License-Identifier: Apache-2.0

//! Opt-in phase timing for performance work: with `KONYOK_LAYA_PROFILE=1` in the environment, the
//! forward pass accumulates wall time per phase and [`report`] returns it (Flex executes eagerly, so
//! wall time per phase is meaningful there). Disabled: one relaxed atomic load per phase.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

/// Whether profiling is on: 0 unknown, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);
static TOTALS: Mutex<BTreeMap<&'static str, (Duration, u64)>> = Mutex::new(BTreeMap::new());

fn on() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = crate::knobs::laya::get().profile;
            STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// Times its scope under `name` (when profiling is on).
#[derive(Debug)]
pub struct Span {
    name: &'static str,
    start: Option<Instant>,
}

pub fn span(name: &'static str) -> Span {
    Span {
        name,
        start: on().then(Instant::now),
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(s) = self.start
            && let Ok(mut t) = TOTALS.lock()
        {
            let e = t.entry(self.name).or_default();
            e.0 += s.elapsed();
            e.1 += 1;
        }
    }
}

/// `(phase, total seconds, count)`, then reset.
pub fn report() -> Vec<(&'static str, f64, u64)> {
    let Ok(mut t) = TOTALS.lock() else {
        return Vec::new();
    };
    let out = t
        .iter()
        .map(|(k, (d, n))| (*k, d.as_secs_f64(), *n))
        .collect();
    t.clear();
    out
}
