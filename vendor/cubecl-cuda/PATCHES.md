# cubecl-cuda 0.11.3, konyok patch

Upstream: crates.io `cubecl-cuda` 0.11.3, verbatim except `src/compute/capture.rs` (two hunks,
marked `konyok patch (R03-why)`), the Windows LLVM patch below (items 4-6), the elastic buffers
(item 7) and the added files `src/llvm_free.rs`, `src/elastic.rs` and
`src/compute/storage/elastic.rs`. Not sent upstream.

1. `GraphDriver::begin`: `cuStreamBeginCapture_v2(.., CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)` instead
   of `CU_STREAM_CAPTURE_MODE_GLOBAL`. In GLOBAL mode any potentially unsafe CUDA call
   (`cuMemAlloc`, a synchronous copy, a stream / context sync) made by ANY thread of the process
   while a capture is open invalidates that capture (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`).
   konyok serves several models from several threads; the capture lock
   (`konyok_ops::graph::capture_guard`) serialises their forwards and downloads, but not a model load
   or free on another thread. THREAD_LOCAL keeps the prohibition for the capturing thread only,
   which is the one the runner controls.
   Caveat: with `StreamPolicy::Single` (R03-mt2) every thread enqueues on the one stream, so work
   another thread enqueues while a capture is open would still be recorded into it; the capture
   lock must keep covering everything that enqueues on the device.
2. `instantiate_recording`: before `cuStreamEndCapture`, `cuStreamIsCapturing` (status ACTIVE /
   INVALIDATED / NONE; `cuStreamGetCaptureInfo` is gated by CUDA version in cudarc 0.19), named in
   the error if the end fails, with the thread name.

Measured: the R03-why soak (`crates/konyok-exec/tests/replay_soak.rs`), see the `R03-why` row in
`konyok-m2b.md`.

3. `src/compute/storage/gpu.rs` (R03-pool, diagnostic only): with `KONYOK_POOL_TRACE=1` the GPU storage
   prints every 200th allocation: bytes it holds from the driver, live buffers, and deallocations
   still queued for the next flush (the counter that showed the R03-pool leak: 689 queued frees
   after 4000 decode steps, none after the cubecl-server fix).

4. Windows cross-build: `cubecl-llvm` moved from `[dependencies]` to
   `[target.'cfg(not(windows))'.dependencies]`. Its build script links tracel's prebuilt LLVM for
   the *build host* (`tracel_llvm_bundler::llvm_sys::link()`), so cross-building
   `konyok --features cuda` for `x86_64-pc-windows-gnu` (mingw in a Linux container) linked Linux
   ELF LLVM archives and failed (`ld: cannot find -ldl`, `-lrt`).

5. `src`: every `cubecl_llvm` use is behind `#[cfg(not(windows))]`; on Windows
   `CudaBackend::default()` is `Cpp` (CubeCL -> CUDA C++ -> NVRTC at run time; the Windows zip
   already bundles nvrtc64_130_0.dll + nvrtc-builtins + libdevice) and the `Llvm` variant does not
   exist. The `Llvm` arms and `load_emitted_ptx` in `compute/context.rs` carry the gate too, and
   `crates/konyok-backend/tests/windows_cuda.rs` checks it. The two pure helpers the `Llvm` path
   borrows -- `nvptx::ptx_version::PtxVersion` and the Nvptx half of
   `shared::lowered_features::{GpuTarget, restrict_features}` -- are copied verbatim
   into `src/llvm_free.rs` (MIT OR Apache-2.0 kept), compiled under `cfg(any(windows, test))`,
   where the `llvm_free_*` unit tests check them against the cubecl-llvm originals' results for
   sm_75 / sm_86 / sm_90 inputs. Linux/macOS keep the LLVM NVPTX default, bit-identical; no new
   user knob. Drop this patch when upstream makes the LLVM dependency optional (an `llvm` feature,
   or the same target gate in cubecl-cuda itself): restore `[dependencies.cubecl-llvm]`, delete
   `src/llvm_free.rs` and the `#[cfg(windows)]` halves of `compiler.rs`, `runtime.rs` and
   `compute/context.rs`.

6. Running the `llvm_free_*` unit tests: `cargo test --manifest-path vendor/cubecl-cuda/Cargo.toml
   --lib llvm_free_`. `cargo test -p cubecl-cuda` cannot be used: this crate is a `[patch.crates-io]`
   path dependency outside the workspace, and cargo 1.99.1 refuses to test a non-member package that
   declares dev-dependencies ("cannot be tested because it requires dev-dependencies"), and panics in
   the resolver when one does not. The standalone workspace resolves offline against the bundled
   `Cargo.lock`; `src/llvm_free.rs` is compiled under `cfg(any(windows, test))`, so its tests run on
   any host.

7. Elastic buffers (issue #2514): `cubecl_cuda::elastic::{empty, commit, decommit, usage}`, a buffer whose
   address range is reserved once (`cuMemAddressReserve`) and whose memory is mapped and returned by
   byte range, in granules of `cuMemGetAllocationGranularity` (2 MiB on the 3090).
   * `src/compute/storage/elastic.rs` makes the driver calls. A granule without memory is mapped
     read-only to one shared chunk of zeros, so a read past the committed part gives zeros instead of a
     fault; a write there is a bug and faults the context.
   * `GpuStorage` keeps the ranges beside its ordinary allocations (`AllocationKind::Elastic`);
     `bytes_allocated` counts the committed bytes, and `CudaServer::memory_report` takes the
     uncommitted ones off the dedicated pool, so "reserved" stays device memory.
   * The allocation is a `Dedicated` one: the pools never relocate, split or reuse it.
   * Every change of a mapping waits for the context (`cuCtxSynchronize`) and is refused while a
     graph capture is prepared or open. The address never changes, so captured graphs stay valid.
   The caller is `plugins/konyok-backend-cuda/src/elastic.rs`.

8. Windows offers only kernels whose NVIDIA headers konyok may ship (issue #3439): after the device is
   probed, `runtime.rs` calls `llvm_free::restrict_features` (no TMA, barriers, async copies or complex
   values) and `listed_headers::without_matrix_header` (no cooperative matrices, no TF32: they include
   `mma.h`). Linux is unchanged. Tests: `crates/konyok-backend/tests/cuda_listed_headers.rs`.

9. NVRTC's include folder (issue #3440): `install::header_folders` names `include` next to the program,
   then `CUDA_PATH`, then on Windows every version folder of the default toolkit root, newest first.
   `compile_to_ptx` passes the first complete one (`src/headers.rs`) and returns the manual steps as the
   error when a kernel needs the headers and none has them. If that folder's path is not ASCII, NVRTC
   cannot open it on Windows; the headers then go into the kernel source. `install::include_path` and
   `cccl_include_path` are gone. Tests: `crates/konyok-backend/tests/cuda_headers.rs`.
