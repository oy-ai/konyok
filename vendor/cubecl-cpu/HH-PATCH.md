# cubecl-cpu 0.11.3, konyok patch

Upstream: crates.io `cubecl-cpu` 0.11.3, unchanged except the waits of the CPU worker pool and the
Linux thread pinning. To be offered upstream.

- `src/compute/threadpool/scheduler/mod.rs`: new `Backoff` (64 `spin_loop`s, then 64 `yield_now`s,
  then `park_timeout(50 µs)` per step; reset after progress).
- `scheduler/dispatcher.rs`, `scheduler/aside.rs`: a worker whose set-aside tasks are not ready
  waits through `Backoff` once per pass over them instead of one `spin_loop` per task, forever.
- `scheduler/naive.rs`: the wait for a not-ready task goes through `Backoff`.
- `src/compute/stream.rs` (`submit`): after the 1,000 spins and 1,000 yields, the wait parks
  50 µs per poll instead of yielding forever.
- `src/compute/affinity/linux.rs` (`pin_current`): no `setpriority(.., 0)` any more, so workers keep
  the process nice value (a niced test or bench no longer competes at nice 0).

Why: the pool has one worker per logical CPU (more for wide `sync_cube` kernels). With a pure spin,
waiting workers kept every core busy: an oversubscribed pool (several test processes, CI beside agent
builds) and niced runs starved the threads that would make the awaited task ready (PERF-13). Nothing
unparks a parked worker (readiness is an atomic other workers bump), so the park is a timed sleep and
bounds the added wake-up latency to ~50 µs, reached only after the spin and yield budget.

Results are unchanged: only when a worker runs changes, never what it computes. The `sync_cube`
barrier inside compiled kernels is emitted by cubecl-llvm (`vendor/cubecl-llvm`,
`src/cpu/synchronization.rs`) and still spins; not part of this patch.
