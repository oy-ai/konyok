# cubecl-cpp 0.11.3 + Metal 4 tensor ops for `cmma` (konyok patch, candidate upstream)

Vendored from crates.io `cubecl-cpp 0.11.3` (upstream `crates/cubecl-cpp`, b261149). Changed files:
`src/metal/mma.rs`, `src/metal/arch.rs`, `src/metal/dialect.rs`; the device side is in
`vendor/cubecl-wgpu/src/backend/metal.rs` (`tensor_ops_supported`, `register_cmma`). `repro/`
holds the reproducer of the n = 16 problem below. Engine notes and numbers:
`docs/perf/cubecl-matmul2d-2026-12.md`.

A second, independent patch (round 12): opt-in `constant` buffers, `src/metal/constant.rs` and
`src/metal/ty.rs` (see "Constant buffers"). A third: `Barrier::memcpy_async*` lowered in order,
`src/metal/barrier.rs` (see "Staged copies" at the end).

## Why

Upstream lowers every `cmma` fragment on Metal to `simdgroup_matrix` 8×8×8 and advertises only
that shape. On Apple10 GPUs (M5, A19) the matrix units are reached only through the Metal 4
tensor API (`MetalPerformancePrimitives`: `mpp::tensor_ops::matmul2d` on cooperative tensors);
simdgroup 8×8 runs on the SIMD ALUs. A portable `#[cube]` GEMM therefore ran at 35-45 % of a
hand-written MSL tensor-op kernel on an M5 Ultra; with this patch the same `#[cube]` source runs
at roughly 90-100 % of it.

## What

- **Device** (`cubecl-wgpu`, `register_metal_features`): when the GPU supports
  `MTLGPUFamilyApple10` and `MTLGPUFamilyMetal4` and the runtime compiler builds a tensor-op
  canary (a plane-scope `matmul2d` on cooperative tensors, default language version), `cmma` is
  registered for `MetalArchitecture::Metal4`: the simdgroup 8×8×8 combinations plus
  `f16 × f16 → f32` at `TENSOR_OP_SHAPES` = every (m, n, k) with m, n, k ∈ {16, 32} and at
  least one of them 32 (seven shapes). Otherwise exactly upstream (8×8×8 only).
  `CUBECL_METAL_TENSOR_OPS=0` forces the old set, `=1` skips the family check (on pre-M5 GPUs
  tensor ops are emulated: correct, not fast).
- **Codegen** (`cubecl-cpp`, `metal/mma.rs`): the lowering is chosen by the fragment type alone.
  8×8×8 stays `simdgroup_matrix`. Any other plane-scope shape becomes:

  | cmma | MSL |
  |---|---|
  | `Matrix` A / B / accumulator | `matmul2d<desc(m, n, k, false, false, relaxed=false, multiply_accumulate), execution_simdgroup>::cooperative_tensor_{left_input,right_input,destination}_t<half, half, float>` |
  | `fill` | every slot: the value in the valid elements, 0 past them |
  | `load(slice, stride)` | row major: `frag.load(tensor(ptr, dextents(cols, rows), {1, stride}))`; column major: element by element at `get_multidimensional_index` (index 0 = column, 1 = row), the slots past the valid elements zeroed; device or threadgroup memory |
  | `execute(a, b, c, d)` | copy `c` into `d` if they differ (every slot), `op.run(a, b, d)` |
  | n = 16 shapes | the n = 32 op's types and `run`; B and the accumulator move element by element bounded to 16 columns (B's columns 16.. zero, the accumulator's never stored), see below |
  | `store(slice, stride, layout)` | the same two ways (`acc.store(tensor(...))` row major) + `simdgroup_barrier` |
  | `cast` acc → acc | element by element (same layout, every slot) |
  | `cast` acc → A / B | `op.get_{left,right}_input_cooperative_tensor<half, half, float>(acc)` |

  The headers (`metal_tensor`, `MetalPerformancePrimitives/MetalPerformancePrimitives.h`) are
  added through `RequiresIncludesType<Metal> for MatrixType`, only when a kernel has such a
  fragment, so kernels without them compile exactly as before.
- Design points:
  - **Loads copy.** A fragment is a cooperative tensor that owns its values (as `cmma` promises
    everywhere): a kernel may overwrite the staging memory after `load`. The descriptor never
    transposes; the operand layout is handled at `load` / `store`, so the three fragment types
    depend on the shape only.
  - **No undefined slots.** A cooperative tensor may hold more slots than valid elements; every
    write path (fill, copy, column-major load) sets all of them, as MPP's own `load` does.
  - **Element types.** MPP's cooperative-tensor types depend on all three element types, which a
    single `MatrixType` cannot name; the tensor-op shapes are therefore advertised for
    `f16 × f16 → f32` only (the half path of the matrix units). bf16 / f32 / int8 inputs keep
    8×8×8 (or nothing). Int8 is a second family, see "Int8 fragments".
  - **Scope.** `execution_simdgroup` = one CubeCL plane: the existing plane-scope `cmma` API and
    kernels work unchanged; the same `#[cube]` source runs `KHR_cooperative_matrix` on Vulkan.
    `MatrixScope::Cube` (`cube_mma`, `execution_simdgroups<N>`) is not lowered (would need the
    cube size at type emission).
  - **Precision.** `relaxed_precision = false` (`TENSOR_OP_RELAXED_PRECISION`): exact half
    products, f32 sums.
- Fixes on the 8×8×8 path while there: an accumulator `load` uses the op's layout (was the type's
  `Undefined`), and `store` honours a column-major layout (`simdgroup_store(..., transpose)`).

## Int8 fragments

Metal 4 also lists `i8 × i8 → i32` at `TENSOR_OP_INT8_SHAPES`, the four shapes with n = 32
(`tensor_op_int8_combinations`, registered with the half ones and only there: other
architectures and backends keep their lists). The lowering is the one above on the element types
`int8_t, int8_t, int32_t`, picked per fragment from its own element type (`TensorOpElems::of`):
integer operands and i32 accumulators belong to the int8 family, everything else to the half one.
Sums are exact i32. Two limits:

- `cast` between int8-family fragments of different element types (i32 accumulator → i8 operand)
  is refused at compile time: MPP has no defined narrowing. `store` the sums and narrow them in
  the kernel.
- n = 16 is not listed: the half shapes with n = 16 run on the n = 32 op ("n = 16: run on the
  n = 32 op"), which was not tried with int8.

Users: `konyok-quant` `cube::int8_gemm` (prefill GEMM of 2-bit weights). Test:
`crates/konyok-quant/tests/mmq_metal_i8.rs`: every listed shape in all eight operand layouts,
values over the whole i8 range, a non-zero start accumulator, against host integers bit for bit.

## Measured on the M5 Ultra (macOS 27.2), and why the design looks like this

- A view whose first stride is not 1 (`{stride, 1}`, a column-major operand) loads wrong values
  into an input cooperative tensor (relative error ~8e-2 in a probe GEMM) while row-major views
  are exact; the element-by-element path is exact and as fast (probe, 512×17408×5120, 64×64
  threadgroup tile, 32×32×32 fragments: 51-55 TFLOPS either way).
- With both inputs cooperative tensors MPP requires m, n, k ∈ {16, 32} and at least one of them
  32 (static asserts): seven shapes, all advertised.
- Plane-scope `matmul2d` is as fast as the threadgroup-scope one the hand-written kernels use:
  in the probe, 4 simdgroups × 32×32×32 fragments from threadgroup memory reach 55-57 TFLOPS
  (tensor-view or cooperative-tensor inputs), `execution_simdgroups<4>` on the whole 64×64 tile
  34 TFLOPS.

### n = 16: run on the n = 32 op

(32, 16, 16), (32, 16, 32) and (16, 16, 32) pass both one-fragment `cmma_check` kernels with
MPP's own n = 16 op, but return zeros or wrong sums once a plane holds several fragments: the
engine's tiled GEMM (`qgemm_cmma_h`; 64×64 tile with K stage 64, 128×64 / 64, 128×128 / 32,
256×128 / 32) and `cmma_check`'s `cmma_gemm_staged`, while the same kernels with n = 32 are
exact. Bisected on the logged MSL alone (`repro/gemm_n16.metal` vs `repro/gemm_n32.metal`, run
with `repro/run_gemm.m`, no CubeCL; macOS 27.2, M5 Ultra): the loads, the store and a lone `run`
are right; the `run`s of the K loop leave the accumulators at zero (element-by-element loads of
A: non-zero but wrong sums); `optimizationLevel = size` or `mathMode = safe` change nothing.

A `simdgroup_barrier(mem_none)` after every `run` makes `repro/gemm_n16.metal` exact (checksum
-344.757191, as n = 32; none: 0) but not `cmma_gemm_staged` (16×16×32, 32×64 tile, K stage 64:
3584 of 4096 outputs zero with the barriers, 2048 without), so it is not the cause. The `run` is
an external MPP function (`__tensorops_impl_matmul2d_op_run_cooperative_*`,
`MPPTensorOpsMatMul2dImpl.h`) and cannot be fixed here.

What is exact: the n = 32 op with B's columns 16..31 zero and only the accumulator's first 16
columns stored. Measured on the same MSL with only that change: `repro/gemm_n16.metal` checksum
-344.757191; `cmma_gemm_staged` (16×16×32) worst error 8.6e-8..8.9e-8 of Σ|a·b| over K 64 and
256, 32, 41 and 64 tokens, no zeros. The lowering does exactly that for every n = 16 shape
(`metal/mma.rs`, `op_shape`), so they are advertised again; they do the matrix-unit work of
n = 32 and are there for tile shapes (rows a multiple of 16), not for speed. A cast of an n = 16
accumulator into a multiply input is refused with an error. Candidate for an Apple Feedback
Assistant report with `repro/`. (`MTL_SHADER_VALIDATION=1` doubles the threadgroup memory these
pipelines report, 36 KiB, and aborts them; without it the debug layer is silent. A validation
artefact: the kernel alone in `run_gemm` reports 18 KiB.)

## Tests

- `crates/konyok-quant/src/cube/cmma_check.rs` (`cmma_half_matches_the_reference_gemm`): two
  `#[cube]` kernels, every half → f32 shape the client lists, against f64 sums of the exact half
  products (within 1e-6 of Σ|a·b|):
  - one plane per cube, four operand layouts (A / B / output row or column major), loads from
    device memory, `execute` with `c ≠ d` then in place;
  - a tiled one: operands staged in shared memory with padded rows (A, B row or column major),
    2 planes × 2 fragments sharing an A fragment, 2 K steps.
  - `cmma_n16_*`: the n = 16 shapes are advertised with tensor ops, and `cmma_gemm_staged` (the
    engine GEMM's shape: run-time K loop of shared-memory stages, 2 × 2 planes of `bt × br`
    accumulators, the four tiles above, a partial token tile) matches the reference.
- `vendor/cubecl-wgpu/src/backend/metal.rs`: `tensor_ops_follow_the_hardware_unless_the_variable_says_otherwise`.
- The engine's universal GEMM (`universal_gemm_is_within_the_half_bound`): every tuning
  candidate, i.e. every tensor-op tile and fragment, and the simdgroup fallback tiles.

## Upstreaming notes

- `MetalArchitecture::Metal4` and the shape list belong in `cubecl-cpp`; detection in
  `cubecl-wgpu` (and `cubecl-metal` when that runtime lands).
- n = 16 can use MPP's own n = 16 op once its `run` is right in multi-fragment kernels (`repro/`).
- Open: f16 accumulators / bf16 inputs need the accumulator's input types in the IR (e.g. carry
  them on `MatrixType` or emit the op type at `execute` and declare fragments with `auto` from
  the op); cube-scope matrices could map to `execution_simdgroups<CUBE_DIM / 32>`.
- `cubek-matmul` (CubeCL's matmul library) picks its tiles from `features().matmul.cmma`; with
  these shapes listed it may use them on Metal unchanged (not measured here).

## Constant buffers (opt-in `constant` address space)

### Why

Upstream emits every global buffer as `device` (`const device T*` when read-only); `constant`
appears only for the runtime's own info struct (`Visibility::Uniform`), which a `#[cube]`
argument cannot ask for. Data-indexed lookup tables (the IQ2 / IQ3 quantization grids, 1-8 KiB)
are read through Metal's constant cache when they live in `constant` memory, as llama.cpp's
program-scope arrays and the engine's hand kernels do.

### What

- `metal::constant::register_constant_buffers(kernel, positions)`: the kernel's function name
  (the `#[cube]` fn; the emitted symbol is `name_<8 hex>`) and the buffer positions
  (`[[buffer(n)]]`, the array/tensor arguments in declaration order) to emit in `constant`.
  The engine calls it through `konyok_backend::metal_constant_buffers`.
- `metal/ty.rs`: `ptr_space(ctx, space)` returns `constant` for `AddressSpace::Global(n)` when the
  entry function's buffer `n` is registered and read-only (`BufferIOAttr`), else `device` as
  before. Every pointer derived from the argument carries the same `Global(n)`, so the parameter
  and every access through it agree (`constant T const*`). `metal/mma.rs` uses the same
  function.
- Nothing else reads the registry: CUDA / HIP / SPIR-V (Vulkan) / WGSL output is unchanged, and
  a kernel with no registration compiles exactly as before. The Vulkan equivalent would be a
  uniform or push-constant buffer, the CUDA one `__constant__` memory; neither is wired up.
- Register before the kernel's first compilation in the process: compiled kernels are cached
  by kernel id, which does not include the registry. A writable buffer is never moved.

### Measured (M6, round 12)

The `qgemv_dsk` / `qgemv_dsk_id` grid tables (buffers 2 and 3) in `constant` (A/B against the
round 11 build, otherwise unchanged): IQ3_XXS / IQ3_S dense up to 4-7 % faster on the attention
shapes, the rest and IQ2_* within the ±3 % run-to-run noise. The IQ2 gap to the hand kernels
was mostly the dot product (a vector multiply and three adds where MSL's `dot` is four FMAs),
not the address space (docs/perf/mini-kernel-macro-8-m6.txt).

### Upstreaming notes

A registry keyed by name is the smallest change that needs no frontend support. Upstream would
rather carry the request in the IR: a `Visibility::Constant` (or a marker on the argument type)
that the Metal dialect lowers to `constant`, CUDA to `__constant__` where the size fits, and
SPIR-V to a uniform buffer.

## Staged copies (`Barrier::memcpy_async*`)

### Why

A kernel that stages tiles through CubeCL's `Barrier` compiled for CUDA only: the Metal dialect
had no lowering for the barrier type or its operations. With this patch the same `#[cube]` source
runs on both. It is a portability patch, not a speed-up: on Metal the copy does not overlap the
kernel.

### What

| CubeCL | MSL |
|---|---|
| `Barrier::shared(CUBE_DIM, elected)`, `Barrier::local()` | a placeholder `ulong` (threadgroup memory for `shared`) |
| `memcpy_async_cooperative(src, dst)` | unit `u` copies the `u`-th run of `ceil(len / CUBE_DIM)` elements |
| `memcpy_async(src, dst)` | the calling unit copies the whole slice |
| `arrive_and_wait()`, shared barrier | `threadgroup_barrier(mem_flags::mem_threadgroup)` |
| `arrive_and_wait()`, local barrier | nothing |

- A shared barrier whose arrival count is not the constant `CUBE_DIM` is a compilation error:
  every unit has to reach a Metal barrier. Split `arrive` / `wait`, `wait_parity`, the `_tx` calls,
  TMA and the 16-byte `copy_async` stay unsupported operations, also compilation errors.
- The Metal runtime does not advertise `OpaqueType::Barrier` or `features.copy_async`. `cubek`
  reads the first as "asynchronous loading is available" and would then offer double-buffered
  strategies, which here only cost threadgroup memory. The engine asks
  `konyok_backend::devcaps::staged_copy`: `Overlapped`, `InOrder` (Metal) or `Unsupported`.

### Why not an asynchronous copy

Probed on an M5 Ultra with macOS 27.2 through `newLibraryWithSource`, the way CubeCL compiles
(default language version, 3.0, 3.2 and 4.0 give the same answers):

- `simdgroup_event` is an unknown type.
- Declaring the function by its AIR name (`__asm("air.simdgroup_async_copy_1d.p3i8.p1i8")`) fails:
  `illegal string literal in 'asm'`.
- The compiler builtin `__metal_async_wg_copy` compiles, but the pipeline does not: `Encountered
  unlowered function call to air.async_wg_copy.p3f16.p1f16. Verify device or GPU architecture
  supports this feature`.

### Tests

`crates/konyok-quant/src/cube/copy_async_check.rs`: a 64x64 f16 tile staged by plain loads, by
each unit and by the whole cube gives the host's bits; a barrier not every unit reaches is refused.
`staged_copy_timing` (ignored) prints the device time of the three.

### Measured (M5 Ultra, macOS 27.2, `staged_copy_timing`, provisional: a busy machine)

8192 tiles of 64x64 f16, device time per dispatch, cases interleaved, 41 rounds, GPU slots held,
sums verified. Medians in us of three runs:

| run | plain | plain again (A/A) | `memcpy_async` | `memcpy_async_cooperative` |
|---|---|---|---|---|
| 1 | 82.1 | 81.4 | 80.4 | 81.2 |
| 2 | 97.6 | 98.5 | 97.8 | 98.1 |
| 3 | 107.2 | 102.4 | 101.1 | 103.1 |

So the copies cost what plain loads cost. The shape of the cooperative loop matters: a stride of
`CUBE_DIM` took 107 us and runs with clamped bounds 101 us where plain loads took 80 us. The loop
therefore has a constant trip count whenever the length is constant, and tests the bound only when
the length does not divide by `CUBE_DIM`.

### Upstreaming notes

The lowering stands alone. Upstream would want a flag that separates "the `Barrier` copies
compile" from "they overlap", because `OpaqueType::Barrier` means both today.
