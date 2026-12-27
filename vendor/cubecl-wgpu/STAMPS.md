# Stamps: per-dispatch GPU timestamps for cubecl-wgpu

A measurement mode of the wgpu runtime: **stamps**, per-dispatch device timestamps of the ordinary
launch stream with no host sync. The code is `src/stamps.rs`; the launch path only
calls it through the hooks (`src/hooks.rs`, `HH-PATCH.md`), installed by `stamps::install()`. Off by default:
with stamps off a launch costs one relaxed atomic load (behind a hook call) more than upstream and the
encoding is upstream's (all of a submission's dispatches in one compute pass).

Why: CubeCL's own launch timing (`LaunchObserver` + `TimingRequest::Deferred`, konyok's
`--profile kernels`) opens a profiling window per launch; on Metal each window drains the queue first
and resolves only after completion, so every measured launch is a host round trip. A measured decode
(bonsai-27B tg128) took 5.8 s of "kernel time" for a 4 s run, and `--profile sync` 29.8 s.

What (all in `src/stamps.rs`, called from `src/compute/stream.rs`):

- `stamps::set_enabled(true)`: every dispatch is bracketed by two timestamps in a ring of 4 query sets
  per stream (2048 dispatches each; at most 4 sets process-wide, Metal caps counter sample buffers at 32
  per device and CubeCL budgets 28 for itself). Where the device can write timestamps inside a pass
  (`TIMESTAMP_QUERY_INSIDE_PASSES`) the pass is kept; otherwise (Apple GPUs sample counters only at
  stage boundaries) the dispatch gets a compute pass (= `MTLComputeCommandEncoder`) of its own whose
  begin/end are sampled.
- A full set is resolved when the ring comes back to it, after the submission that last wrote it has
  retired (Metal writes stage-boundary samples when the encoder retires; an earlier resolve reads
  zeros). `request_collect()` + a device sync resolves the rest; `take()` returns the records
  (kernel name, absolute device start/end in ns, dispatch order), the submissions (host time of each
  `Queue::submit`, in `mach_absolute_time` ns = the Apple GPU timestamp clock, and how many dispatches
  preceded it) and counters.
- A launch inside an open CubeCL profiling window (autotune) is not stamped (its pass carries the
  window's own timestamp writes), nor one past the query-set budget; both are counted (`unstamped`).
- The kernel name travels with the launch: `ScheduleTask::Execute::name`, `ReplayTask::name`.

Cost when on: one encoder per dispatch on Apple GPUs (a stamped bonsai decode runs ~20 % slower than
the unstamped one; the pass's own numbers stay self-consistent: busy <= span, host wall ~= span).

Consumers: `konyok_backend::stamps` (report: busy / idle / overlap, idle split into host-late,
after-submit and inside-a-submission, kernels by device time), `konyok bench --profile stamps`,
`tools/metal-perf/stamps-gaps.py`.

Dropping it: this module, `crates/konyok-backend/src/stamps.rs` (+ its use in
`crates/konyok/src/cmd/bench.rs`) and the stamp hunks of this crate (`HH-PATCH.md`).
