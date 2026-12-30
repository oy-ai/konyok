# cubecl-wgpu 0.11.3: the konyok patch

Verbatim crates.io `cubecl-wgpu` 0.11.3 (commit cf617bb, "vendor: cubecl-wgpu 0.11.3 verbatim"),
wired in by `[patch.crates-io]` in the workspace `Cargo.toml`. `git diff cf617bb -- vendor/cubecl-wgpu`
is the whole patch; every hunk is listed here. Not meant for upstream: it is kept small so a CubeCL
update is a re-apply of these hunks.

The native Metal encoder (`src/native.rs`, feature `native`, `NATIVE.md`) and the per-dispatch
timestamps ("stamps", `src/stamps.rs`, `STAMPS.md`) are backend options of this crate: they reach the
launch path only through the hooks of `src/hooks.rs`, installed by their `install()` (konyok:
`konyok_wgpu_ext::install()` in konyok-backend `configure_wgpu`, which also registers the fairness
source of `src/fair.rs`). With nothing installed every hook is a no-op and the crate runs upstream's
code paths.

## Hooks (native encoder, stamps)

| File | What |
|---|---|
| `src/hooks.rs` (new) | The hook surface: `NativeEncoder` + `NativeStream` (native encoding), `StampHooks` + `StampStream` (timestamps), `NativeBuffer` / `NativePipeline` / `NativeCount` / `StampSlot`, the `OnceLock` setters `set_native_encoder` / `set_stamp_hooks`. |
| `src/lib.rs` | `pub mod hooks`, `fair`, `stamps`, `native` (feature `native`, macOS). |
| `Cargo.toml` | Feature `native` (= `msl`): the native Metal encoder. |
| `src/native.rs` (new) | The native Metal encoder (`NATIVE.md`): objc2-metal buffers, pipelines, a concurrent compute encoder per command buffer, inline writes, native read-backs; `install()` sets it as the `NativeEncoder` when `CUBECL_WGPU_NATIVE` is not `0`. |
| `src/stamps.rs` (new) | Per-dispatch GPU timestamps (`STAMPS.md`), Metal and Vulkan; `install()` sets the `StampHooks`. |
| `src/fair.rs` (new) | GPU fairness of the native encoder (command-buffer time bound, in-flight cap, polite mode): `configure`, `set_source` (the embedder's knobs), `get`. |
| `src/compute/storage.rs` | `native: Option<NativeBuffer>` on `WgpuMemory` / `WgpuResource` (pub on the resource: the encoder reads it); `create_buffer` lets the encoder allocate (it wraps a raw `MTLBuffer` into wgpu). |
| `src/backend/vulkan.rs` | `native: None` in the Vulkan allocation literal. |
| `src/compute/schedule.rs` | `ScheduleTask::Execute` carries the kernel `name` (stamps) and its `native` pipeline. |
| `src/compute/graph.rs` | `ReplayTask.name` (stamps of replayed graphs). |
| `src/compute/server.rs` | `native_pipelines` (native twin per wgpu pipeline, compiled after `create_pipeline` for Metal kernels), `kernel.name()` + the twin into `Execute`; `scheduler_tasks` (the encoder's scheduler group) and `native_ramp_step` (group ramp after a starved GPU). |
| `src/compute/server.rs` (vk-moe) | `read_ramp` / `read_ramp_step`: submission ramp after a host read on Vulkan (groups of 4, 8, 16, 32 launches; `CUBECL_WGPU_READ_RAMP=0` off, `CUBECL_WGPU_READ_RAMP_STEPS`); skipped when the native encoder is installed. |
| `src/compute/stream.rs` | Stream state: `native` (`Box<dyn NativeStream>`), `stamps` (`Box<dyn StampStream>`), `stamps_refused`, `wgpu_tasks` (tasks on wgpu's encoder; a submit with none skips the empty wgpu submission). Native path: `try_native` (encode a launch natively, else fall back to wgpu), inline small writes, `read_native` (read-back through the native command buffer), `native_flush` (commit after pending queue writes, before wgpu work), waits in `relocate` / `sync` / `write_mapped`, `native_starved`, trace events `Q`/`X`/`W`/`R`. Stamps path: `stamp_slot`, `stamp_pass` / `stamp_end` around every wgpu-encoded dispatch (launch and graph replay), `submitted` after each submit, `collect` at sync when requested. |
| `src/compute/stream.rs` + `src/hooks.rs` (mem-guard) | `NativeEncoder::after_wgpu_submit` (default no-op), called after each wgpu task submission: polite GPU mode pauses there too (konyok `docs/memory-guard.md`). |
| `src/hooks.rs` + `src/compute/server.rs` (M4-C3b) | `LaunchTap` / `set_launch_tap`: one call where the launch builds its `ScheduleTask::Execute` (after `prepare_bindings`, native or wgpu alike): kernel name, static count (dynamic → `[0; 3]`), resource byte sizes, info words. konyok-backend's launch recorder (`ltrace.rs`) installs it in `configure_wgpu`. |
| `src/hooks.rs` (plane size) | `PlaneSizeRequest` / `set_plane_size` / `plane_size`: the plane size the Vulkan sizer below asks for (`Widest`, upstream's choice and the default; `Exact(n)`; `Driver`: no request). konyok-backend's `KONYOK_VK_WAVE` pin sets `Exact(32)` / `Exact(64)` and `Driver` otherwise (`auto`, the exact preset), before the first device is opened. |
| `src/compute/timings.rs` | `QueryProfiler::is_live`: a CubeCL profiling window is open (such launches stay on wgpu and unstamped). |

## Vulkan plane size (backport of upstream tracel-ai/cubecl #2596, bcb46d6)

| File | What |
|---|---|
| `src/backend/vulkan/plane_size.rs` (new) | Upstream's `PlaneSizer`: the Vulkan device handed to wgpu carries its own `vkCreateComputePipelines`, which adds `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (and drops `ALLOW_VARYING_SUBGROUP_SIZE`) on every compute pipeline, where the device has a size range, subgroup size control and compute in `requiredSubgroupSizeStages` (not on Intel with cooperative matrices). Fork delta: `requested_plane_size` takes the `hooks::plane_size()` request (`Exact(n)` must lie in the range and be a power of two) instead of always the widest. |
| `src/backend/vulkan.rs` | `request_device` builds the sizer (with `SUBGROUP`) and wraps the created `ash::Device`. |
| `src/runtime.rs` | A sized device reports its one plane size as `plane_size_min` = `plane_size_max`; the device fingerprint gains `_plane<n>` (autotune and kernel caches made at another width do not carry over). |
| `src/compute/server.rs` | The SPIR-V store is keyed by that fingerprint. |

Drop this section when rebasing onto a CubeCL that contains #2596 (merged upstream 2026-12-22, after 0.12.0-pre.4), keeping only the request hook.

## Backports from upstream

| File | Upstream version | What |
|---|---|---|
| `src/compute/stream.rs`, `src/compute/schedule.rs`, `tests/mapped_write.rs` | 0.11.4 (commit d092bd9) | A mapped write waits for the queued writes before it, of any stream: `write_mapped` leaves the write to the queue while `pending_write_count` is not 0, and the streams of a device with mapped buffers share that count. Without it a queued write landed after a later mapped one and overwrote it. Our `native_flush` and `submit_tasks` reset the shared count too. konyok's test: `crates/konyok-backend/tests/mapped_write.rs`. This is the only source change from 0.11.3 to 0.11.4; drop the row on that update. |

## Native Metal objects (buffers, residency sets)

| File | What |
|---|---|
| `src/backend/native_metal.rs` (new) | `create_buffer`: a native `MTLBuffer` with wgpu-hal's options, wrapped into wgpu (the native encoder's allocator, moved here from `src/native.rs`). `Residency`: an `MTLResidencySet` attached to the wgpu queue (wgpu's and the native encoder's command buffers alike); `pin` adds native buffers, commits and requests residency once, not per launch; drop detaches it and ends residency. Runtime-probed (macOS 15 and `newResidencySetWithDescriptor:error:`), `None` otherwise. Check: `konyok-wgpu-ext` `residency_check`. Shaped for a `cubecl-metal` residency feature upstream. |
| `src/backend/mod.rs`, `src/lib.rs` | `pub mod native_metal` / `pub use backend::native_metal` on macOS (not behind `msl`). |
| `Cargo.toml` | `objc2` no longer optional on Apple targets (`msl` keeps `objc2-foundation`); `objc2-metal` features `MTLAllocation`, `MTLBuffer`, `MTLCommandQueue`, `MTLResidencySet`, `MTLResource` (already compiled for wgpu-hal). |

## Hand-written MSL kernels

| File | What |
|---|---|
| `src/backend/base.rs` | `precompiled_msl_bindings` + `create_pipeline(.., precompiled_msl)`: a hand-written MSL kernel (`CubeKernel::source`, no representation) gets its layout from its arguments in order (buffers read-write, then the info words read-only). |
| `src/compute/server.rs` | `precompiled_msl` = no representation and the MSL compiler. |

## Failed command buffers

| File | What |
|---|---|
| `src/compute/failed_work.rs` (new) | `FailedWork`: a Metal command buffer that failed is an error of the next read or sync, once on every stream of the device. `lost_work()` counts the failures, for an engine that keeps results on the device between two reads. |
| `src/native.rs` + `src/hooks.rs` + `src/compute/{stream,schedule}.rs` | Every path that ends a command buffer checks its status; `NativeStream::take_failure` hands the reason to the stream. A read-back waits for the completion, not for a shared event: whether a failed buffer still signals its event is not documented. |

## Metal 4 tensor ops

| File | What |
|---|---|
| `src/backend/metal.rs` | Registers the Metal 4 tensor-op `cmma` shapes of the vendored cubecl-cpp (`vendor/cubecl-cpp/METAL4.md`) when the device is Apple10 + Metal4 and a canary kernel compiles (`CUBECL_METAL_TENSOR_OPS` overrides). |

## Vulkan memory size

| File | What |
|---|---|
| `src/backend/vulkan.rs` | `device_memory`: total and free bytes of the largest device-local heap (`VK_EXT_memory_budget`), so that `konyok serve <model>` needs no `budgets_mib` on Vulkan. |
| `src/runtime.rs` | `vulkan_adapter`: the adapter of a device, looked up once. |

## Dropping the patch

Remove `vendor/cubecl-wgpu` and its `[patch.crates-io]` line; the native encoder and the stamps go with it,
`crates/konyok-wgpu-ext` then has nothing to install (delete it and its use in konyok-backend), and
hand-written MSL kernels and the tensor-op GEMM lose their wgpu support.
