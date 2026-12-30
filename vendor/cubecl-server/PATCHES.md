# cubecl-server 0.11.3, konyok patch

Upstream: crates.io `cubecl-server` 0.11.3, unchanged except the `Adaptive` dynamic memory's small
allocations (`src/memory_management/dynamic/adaptive.rs`, plus the helpers it needs in
`dynamic/exclusive.rs` and `memory_pool/exclusive_pool.rs`):

- allocations up to 256 KiB (upstream: 64 KiB) are served from exclusive pages in exponentially
  spaced size buckets (512 B .. 256 KiB, `ExclusivePools::with_range`, pool indices past the arena's)
  instead of a sliced pool of 8 MiB pages. Larger ones still go to the arena, unchanged.

Why: a decode step of bonsai 27B launches ~800 kernels with ~1,500 small outputs (hidden states,
gate/up, attention and GDN vectors: almost all ≤ 256 KiB). The sliced pool coalesces its pages on every reservation and walks them
on every cleanup — the cost `konyok_backend::configure_wgpu` avoids on Metal/Vulkan by running
`ExclusivePages` altogether. On CUDA (which always runs `Adaptive`) that bookkeeping on the device
thread, not the GPU, bound decode: RTX 3090, `KONYOK_UNIVERSAL=all` tg128 39.0 -> 47.6 t/s, GPU idle
time per token from ~8 ms to ~1 ms. Plain `ExclusivePages` gives the same decode speed but holds
pages of stale sizes for thousands of reservations, and a 256-token prefill beside the resident
llama-swap model (9.8 GB free) then ran out of device memory. So do bucket limits of 1 and 2 MiB
here (the arena's 324 MiB page growth no longer fits, intermittently at 1 MiB); at 256 KiB pp512
is unchanged (607-609 vs 607-617 t/s) and fits as before.

`SlicedPool::up_to_max_slice` is now unused (allowed dead code).

## Graph capture: the recorded run finds the pages its warmup run took

A capture's recorded run may allocate nothing: every reservation must be served from pages the
warmup run (after `graph_prepare`) left in the pools. Upstream that held only by luck for a bonsai
decode step on CUDA (`konyok`, `KONYOK_GRAPH=1`): the capture failed with "No room for 20480 /
24576 bytes … no page may be added" in most attempts. The changes:

- `StreamCapture::page_update` (`stream/capture.rs`): no page is released while the stream
  prepares a capture (`AddOnly` from `graph_prepare` on, not only while some stream records).
  Upstream's periodic deallocation ran during the warmup run, so a page the run used early and
  then left idle could be gone before the recording.
- `ExclusiveMemoryPool::with_fixed_pages` (`memory_pool/exclusive_pool.rs`), set for every size
  bucket of `ExclusivePools::with_range`: a bucket's pages are its maximum size, not a moving
  average of the sizes requested so far, so any free page of the bucket serves any request
  routed to it.
- `ExclusivePools::try_reserve` / `reserve` (`dynamic/exclusive.rs`), only while a capture is
  prepared or recorded (`set_strict`, set by `MemoryManagement::reserve` from the `PageUpdate`):
  reserve only in the smallest bucket that accepts the size, never on a free page of a larger
  bucket, and keep `SPARE_PAGES` (2) free pages in that bucket beyond what the reservation takes
  (which pages a run needs varies a little with when the host thread drops its handles relative
  to the device thread's reservations). Outside a capture upstream's rule stays: restricting it
  always made eager decode allocate ~68 pages per token (cuMemAlloc 0.46 ms / token).
- R03-g4alloc (2026-12-11): the spare room is a byte budget (`spare_pages`: 32 KiB per small
  bucket, 2–64 pages) — gemma4 Q8_0's MoE GLU temporaries left the recorded run 1–2 pages of the
  512 B bucket short with 2 spare pages.

Bits are unaffected (only which page backs an allocation). Measured: 27/27 captures (9 processes,
KONYOK_UNI_TUNE 0 and 1) where 2 of 3 failed before; eager decode cuMemAlloc 1.7 / token as upstream.

## The outdated arena pools are drained every 256 reservations, not on every one

`PoolArena::cleanup` (`dynamic/arena.rs`, called from `MemoryManagement::reserve`'s periodic
cleanup on every reservation outside a capture) walked the pages of every *outdated* sliced pool
(`drain` → `release_empty`) each time. An outdated pool keeps its slot until all its pages are
empty, and after a prefill grew the arena some of its pages hold allocations that live as long as
the sequence, so the walk never ends: in a bonsai decode step it cost ~9.5 µs of the device
thread per reservation (~600 reservations per token, ~5.7 ms of an eager token's ~20 ms; the
host-side `client.empty_tensors` / launch waited on it through the channel). Now the drain runs
when `DRAIN_PERIOD` (256) reservations passed since the last one, or on an explicit cleanup; an
emptied outdated page is returned that much later.

Measured (RTX 3090, bonsai PQ2_0, eager tg128, `KONYOK_GRAPH=0`): reservation 11.35 -> 1.59 µs on
the device thread, `kernel_output` 7.6 -> 1.55 µs and a Q8 GEMV launch 19 -> 7.5 µs on the
calling thread; eager decode 53.7 -> 80.1 t/s. Bits are unaffected.

## R03-pool: every pool cleanup flushes the storage's queued frees (2026-12-10)

`MemoryManagement::cleanup` (`src/memory_management/memory_manage.rs`) flushed the storage only for
`Cleanup::Explicit`. The pools only *queue* their page deallocations in the storage, and
cubecl-cuda's `GpuStorage` frees on `flush` alone, so every page a `Cleanup::Periodic` gave back
stayed allocated on the device. On konyok's decode (graph replay or eager) that was ~2.6 KiB
of device memory per decode step — the R03-why soak grew ~1.45 GB/min with the pool's own report
flat (12 MiB) — until the device was full; then the out-of-memory reclaim path flushed it all at
once (a sawtooth), and captures opened near the top were refused ("no page may be added", device
out-of-memory inside the window). Now `cleanup` always flushes. A periodic cleanup only runs from
`reserve` with `PageUpdate::Allow`, never inside a prepared or recording capture window, so the
driver frees never land inside one.

Guard: `crates/konyok-exec/tests/replay_pool.rs` (CUDA, `#[ignore]`d): 160 sequences x 60 decode
steps with changing prompt lengths and chunks; the driver's used bytes must not grow > 8 MiB after
warm-up (without this patch: +214 MiB; with it: +0).

## R03-pool diagnostic: who asked for a page inside a capture window

`MemoryManagement::reserve` with `PageUpdate::Forbidden`: when no held page has room and
`KONYOK_POOL_TRACE=1` is set, it prints the size and a backtrace before returning
`PageUpdateForbidden` (the server thread's stack: `initialize_memory` = an empty-tensor
allocation). It found the last refusals of the R03-pool soak (1024 B: pages the prepared runs freed
still sitting in the fenced drop queue; fixed in konyok's `konyok_ops::graph::start`, two flushes
before the window opens).

## R03-pool: no automatic drop-queue flush while a capture is prepared

`Command` launch path (`src/command/base.rs`): the drop queue's policy flush after a launch is
deferred while a capture is *active* (prepared or recording), not only while recording. A
mid-run flush during the prepared warm-up runs let them reuse pages the recording then could not
get back (nothing flushes inside the window): the capture occasionally needed one more page
("no page may be added", 1024 B in the soak; 1 refusal in 30 min after the leak fix). konyok
flushes explicitly (twice) right before opening the window (`konyok_ops::graph::start`); explicit
`flush_drops` still refuses only while recording. R03-why soak config, 30 min
endpoint: 0 refusals, device memory flat.
