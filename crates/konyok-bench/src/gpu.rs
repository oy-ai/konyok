// SPDX-License-Identifier: Apache-2.0

//! Device time of a stream of launches, from per-dispatch GPU timestamps.

use crate::{Work, record};
use burn::tensor::Device;
use criterion::BenchmarkGroup;
use criterion::measurement::WallTime;
use std::time::{Duration, Instant};

/// Launches per stamped window: each window ends with a device sync that resolves the stamps, so
/// it stays well inside the runtime's query-set ring (4 × 2048 dispatches). The runtime encodes
/// queued launches lazily: the sync also flushes them while stamping is still on.
const WINDOW: u64 = 256;

/// Device time of `iters` calls of `launch(i)` (`i` = 0, 1, …): the sum over every dispatch the
/// calls make of `end − start` from the GPU's own timestamps. Also returns whether the time IS
/// device time (`false`: this runtime has no stamps, so the value is host wall time around a sync).
pub fn device_time(dev: &Device, iters: u64, mut launch: impl FnMut(u64)) -> (Duration, bool) {
    let mut total_ns = 0f64;
    let mut done = 0u64;
    while done < iters {
        let n = (iters - done).min(WINDOW);
        if !konyok_backend::stamps::begin() {
            let t0 = Instant::now();
            for i in done..iters {
                launch(i);
            }
            let _ = dev.sync();
            return (t0.elapsed(), false);
        }
        for i in done..done + n {
            launch(i);
        }
        let _ = dev.sync();
        let trace = konyok_backend::stamps::end(dev);
        if crate::knobs::bench::get().debug {
            eprintln!(
                "konyok-bench: window of {n}: {} stamps, {} unstamped, first {:?}",
                trace.stamps.len(),
                trace.unstamped,
                trace
                    .stamps
                    .first()
                    .map(|s| (s.kernel, s.start_ns, s.end_ns))
            );
        }
        if trace.unstamped > 0 {
            eprintln!(
                "konyok-bench: {} dispatches were not stamped (autotune window or query budget)",
                trace.unstamped
            );
        }
        total_ns += trace
            .stamps
            .iter()
            .filter(|s| s.start_ns > 0.0 && s.end_ns >= s.start_ns)
            .map(|s| s.end_ns - s.start_ns)
            .sum::<f64>();
        done += n;
    }
    (Duration::from_nanos(total_ns.round() as u64), true)
}

/// Runs `launch` a few times outside any measurement (pipeline compilation, autotune).
pub fn warm(dev: &Device, n: u64, mut launch: impl FnMut(u64)) {
    for i in 0..n {
        launch(i);
    }
    let _ = dev.sync();
}

/// One criterion bench `group/contender/case` timed on the device; the call is recorded for the
/// summary table and the JSON results.
pub fn bench(
    g: &mut BenchmarkGroup<'_, WallTime>,
    group: &str,
    case: &str,
    contender: &str,
    work: Work,
    dev: &Device,
    mut launch: impl FnMut(u64),
) {
    g.throughput(work.throughput());
    g.bench_function(criterion::BenchmarkId::new(contender, case), |b| {
        b.iter_custom(|iters| {
            let (d, timed) = device_time(dev, iters, &mut launch);
            record(
                group,
                case,
                contender,
                work,
                iters,
                d.as_nanos() as f64,
                timed,
            );
            d
        })
    });
}
