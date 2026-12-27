// SPDX-License-Identifier: Apache-2.0

//! CubeCL GDN and short-conv kernels: one source for every cube runtime (CPU-LLVM, CUDA, ROCm,
//! Metal, Vulkan). Compiled only when konyok-backend has a cube runtime ([`konyok_backend::with_cube!`]);
//! the plugins never claim a device without `caps.cubecl_kernels` (a backend-extension call with a
//! Flex tensor would panic).
//!
//! Design (decode-first, M1 bar 0.20x; parity is M3):
//!
//! * **step** (`gdn_cube_step`, decode and token-by-token prefill): the rows `j` of a head's state
//!   `M[j][·]` evolve independently given the token's `q, k, v[j]` and gates, so one unit owns one
//!   row in registers for the whole call (read once, written once), a cube owns `rows` rows of one
//!   (sequence, head), and every unit reads the token's `q, k` itself (no cube barrier: the CPU
//!   runtime runs one OS worker per unit, where a spinning barrier costs more than the kernel).
//!   Dots use ggml's AVX2 lane order (8×4 FMA accumulators): on cube-cpu the kernel reproduced the
//!   fork's CPU op bit for bit on the bonsai dumps (11-04); it still does not claim `GgmlCpu`,
//!   because other runtimes' `exp` differs from glibc's. Where the plane is exactly 32 lanes
//!   (CUDA) the same arithmetic runs with one plane per row instead (`gdn_step_warp_kernel`: lane
//!   `l` keeps `M[j][32 c + l]`, the dot's 8x4 accumulators are the 32 lanes, its reduction tree is
//!   an xor butterfly 16, 8, 4, 1, 2): 32x the units, no 128-float per-thread array in local
//!   memory, the same bits (`tests/kernels.rs` `step_kernel_layouts_are_bit_identical` against
//!   `gdn_cube_step_serial`, which keeps the unit-per-row form on every runtime). Prefill (more
//!   than one token) runs `gdn_step_tile_kernel` there: 8 rows per plane, q / k / v and the gates
//!   of 16 tokens staged in shared memory once per cube (loaded a tile ahead; the warp kernel
//!   recomputed the raw gates and re-read q, k per row: issue-bound), the rows' dot products
//!   reduced together (the first butterfly levels shared: 9 + 9 shuffles per token for 8 rows
//!   instead of 80), the same per-row arithmetic and reduction tree, so the same bits. The
//!   chunked form
//!   stays below it: 4.8x slower than the serial step kernel at T = 512 on the RTX 3090 (11-04).
//! * **chunked** (`gdn_cube_chunked`, chunk 64, WY/UT form of [`crate::reference::chunked`]): four
//!   barrier-free preparation launches per group of chunks — gates + cumulative decays (unit per
//!   (sequence, head, chunk)), `A` and the decayed `q·k` rows (unit per row), `T = (I + A)^-1` (unit
//!   per column, forward substitution), `U`/`W` (unit per dimension) — into a global scratch, then a
//!   scan per (sequence, head, row block) walks the chunks with the state rows in registers. Long
//!   prompts run in groups of chunks so the scratch stays bounded (~64 MiB).
//! * **short conv** (`short_conv_cube`): one unit per output element, ggml's tap order (mul + add); the new window is a slice of `[window ‖ x]` (burn ops).

konyok_backend::with_cube! {
    mod imp;
    pub(crate) use imp::conv_qkv_into;
    pub(crate) use imp::{COUNTER_WORDS, DecodeGateArgs, OutHadamardArgs, SHARED_WORDS, decode_fused_into, mmvf_block_size};
    #[allow(unused_imports)]
    pub(crate) use imp::{chunk_into, short_conv_into, step_into};
    pub(crate) use imp::{chunks_per_group, rows_per_cube};
    pub(crate) use imp::{WarpTile, scan_into, step_shape_key, warp_tiles};
    pub use imp::{GdnCubeChunked, GdnCubeStep, GdnCubeStepSerial, ShortConvCube, release_block_counters, set_step_schedule};
}

konyok_backend::without_cube! {
    /// No CubeCL runtime in this build: no plane step schedule to force (the tests call it unconditionally).
    pub fn set_step_schedule(_name: Option<&str>) {}
    /// No CubeCL runtime: no fused-decode counters to drop.
    pub fn release_block_counters(_device: &burn::tensor::Device) {}
}
