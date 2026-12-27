# Native Metal encoder for cubecl-wgpu (metal-perf r3-1)

Feature `native` of this crate (via konyok-wgpu-ext `native`: konyok-backend / konyok feature `metal-native`). Runtime switch:
`CUBECL_WGPU_NATIVE=0` keeps the upstream wgpu encoding path (A/B in one binary). Code:
`src/native.rs`, installed by `native::install()` into the hooks
(`src/hooks.rs`, called from `src/compute/{stream,storage,server}.rs`; every
hunk is listed in `HH-PATCH.md`).

Why: a `sample` of a bonsai-27B decode (tg128) put the device-server thread, which every launch and
allocation round-trips through, at ~50 % in wgpu encoding: `create_bind_group` per launch,
`CommandEncoder::finish` + `Queue::submit` (wgpu-core tracking), `queue.write_buffer` of the info
uniforms (a staging `MTLBuffer` per write). With the native encoder the server thread is parked
~60 % of a decode and the step is GPU-bound.

What:

- Buffers: every `WgpuStorage` buffer is a native `MTLBuffer` (`newBufferWithLength:options:`, the
  options wgpu-hal would pick) wrapped with `create_buffer_from_hal`; the resource keeps the raw
  pointer. wgpu still owns, maps and copies them. Hazard tracking stays on (Metal orders native
  command buffers against wgpu's copies/writes on the shared queue).
- Pipelines: the MSL cubecl generated is compiled again with wgpu-hal's passthrough settings
  (`MTLCompileOptions::new()`, pipeline descriptor, no options) — the same code. The kernel's
  `BufferIOAttr` gives per-binding read/write.
- Launch: `setComputePipelineState` (skipped when unchanged), `setBuffer:offset:atIndex:`
  (skipped / `setBufferOffset` when the slot holds it), info words with `setBytes`,
  `dispatchThreadgroups`. Encoder `MTLDispatchTypeConcurrent`; a `memoryBarrierWithScope:Buffers`
  only before a dispatch that reads a range written, or writes a range touched, since the last
  barrier (`CUBECL_WGPU_NATIVE_SERIAL=1`: serial encoder, no barriers).
- Host writes <= 64 KiB (`ScheduleTask::Write`, e.g. the embedding row): a 1-line copy kernel per
  4 KiB chunk with the bytes inline (`setBytes`), in the same encoder, instead of `submit` +
  `queue.write_buffer` (a staging `MTLBuffer` per write).
- Read-backs (`read_resources`, e.g. the logits every decode step): a copy kernel into a shared
  staging buffer of the stream, commit, `waitUntilCompleted`, memcpy; no wgpu copy encoder,
  `map_async` or poll-thread round trip.
- Scheduler: with the native encoder the cubecl scheduler hands launches to the stream in groups
  of `CUBECL_WGPU_NATIVE_SCHED` (32) instead of `tasks_max` (128): holding 128 kept the GPU idle
  for the first ~0.6 ms of each decode step (bonsai tg128 1/8/32/128: 65.5/68.9/70.0/67.9 t/s).
- Commit: every `CUBECL_WGPU_NATIVE_COMMIT` (128) dispatches, after `CUBECL_WGPU_NATIVE_COMMIT_IDLE`
  (4) when no native command buffer is running (start of a step), and on every stream flush. Pending
  `queue.write_buffer`s are submitted first, wgpu's encoder after: queue order = launch order.
  At most 16 command buffers in flight; cross-stream pins are released when theirs completes.
- Fallback to the wgpu path (counted): no native twin, a capture/recording, device-timing windows
  (autotune), stamps on, info > 4 KiB. A wgpu-path launch commits the native buffer first.
- Step start (r3-2): when a launch finds no native command buffer running (the start of a
  decode step, after the logits read-back) the scheduler groups restart at
  `CUBECL_WGPU_NATIVE_RAMP_FIRST` (4) launches and double up to the base 32 (4, 8, 16, 32;
  `CUBECL_WGPU_NATIVE_RAMP=0` off). A command buffer committed to an idle queue starts ~90-115 us
  after its commit, one committed behind a running one at once: the ramp pays that latency once
  per step instead of twice (the first group of 32 took ~170 us of host time to fill, and the
  GPU ran the first small buffer in ~14 us and went idle again).
- Read-back completion: the host waits with `waitUntilCompleted` for every command buffer up to
  the read-back's and checks their status, so it never reads the bytes of a failed one (a shared
  event was ~65-100 us faster, but says nothing about failure). Staged bytes of a 4-byte multiple come back as a `u32`
  allocation (`CUBECL_WGPU_NATIVE_COPY4=0` off), so the f32 logits leave `Bytes` without a
  second copy. A stream flush with nothing recorded on wgpu's side (every task native) no longer
  submits an empty wgpu command buffer (one wgpu-core submit per decode step before).
- `CUBECL_WGPU_NATIVE_STATS=<n>`: every n commits print dispatches, barriers, commits, fallbacks
  and the GPU busy / span of the native command buffers (`GPUStartTime`/`GPUEndTime`), plus the
  barrier causes (read-after-write, write-after-write only, write-after-read only) and the
  barriers by (cause, writer kernel, reader kernel).
  `CUBECL_WGPU_NATIVE_TRACE=<file>`: one CSV line per command buffer
  (`commit_s,gpu_start_s,gpu_end_s,dispatches,open_s`, host-uptime clock), plus `R` lines per
  native read-back (commit, host woke, bytes staged), `W`/`X` lines per wgpu submission and `L`
  lines for the first launches of a ramp. `konyok bench` with `KONYOK_BENCH_TRACE=<file>` writes
  `B,forward start,logits on host,next token` per tg step on the same clock.

Measured (bonsai-27B tg128): 88 % of dispatches need a barrier and 93 % of those are true
read-after-write: the decode step is a dependency chain, so concurrency buys little; the win is
host time (server thread ~60 % parked) and the step-start idle. GPU busy over the span of the
native command buffers ~93 %; the rest is the step boundary (read-back + host until the first
commit, ~0.25 ms) and command-buffer scheduling.
