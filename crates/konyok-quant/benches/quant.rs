// SPDX-License-Identifier: Apache-2.0

//! `cargo bench -p konyok-quant --features konyok-backend/metal` — quantised matmul kernels on the GPU,
//! timed from device timestamps (`konyok_bench`), on real model shapes:
//!
//! * `gemv/<fmt>`: decode GEMV (1 token) for PQ2_0, Q2_0, Q8_0, Q4_K, Q6_K, IQ3_XXS, MXFP4.
//!   Contenders: `hh` (the CubeCL kernel the engine picks, `GemvKernel::Auto`), `konyok-uni` (the
//!   portable `#[cube]` GEMV, 2-bit), `ggml` (llama.cpp's `kernel_mul_mv_<type>_f32` on the same
//!   weight and activation buffers). Weights cycle over ≥ 1 GiB of copies (`KONYOK_BENCH_COLD_MB`) so
//!   every call streams from DRAM, as in decode. GB/s = weight bytes / device time.
//! * `gemm/pq2_0`: prefill GEMM at 512 tokens: `konyok-tops-half` / `konyok-tops-hilo` /
//!   `konyok-tops-int8` (the Metal tensor-op GEMM on half, f32-accurate hi/lo or int8 activations),
//!   `konyok-uni-cmma` (the `#[cube]` half cmma GEMM, lowered to Metal 4 `matmul2d`), `konyok-int8`
//!   (the `#[cube]` int8 cmma GEMM, activation quantiser included) and `ggml`. TFLOPS = 2·rows·cols·tokens / device time; `err` is against `konyok-tops-hilo`.
//! * `gemm/q4_K`: prefill GEMM at 512 tokens: `konyok-msl` (the hand-written MSL k-quant GEMM,
//!   `cube::kq`), `konyok-cube` (its `#[cube]` port, `cube::kq_cube`) and `ggml`; `err` vs `konyok-msl`.
//! * `gemm-kq/<fmt>`: Q8_0 / Q4_K / Q5_K / Q6_K prefill GEMM at 512 tokens: `konyok-msl` (the hand
//!   MSL GEMM, half activations, the engine's default), `konyok-msl-hilo` (its f32-accurate hi/lo
//!   mode) and `ggml` (`kernel_mul_mm_tensor`, ggml's M5/M6 path); `err` vs `konyok-msl`.
//! * `gemv-kq/<fmt>`: Q8_0 / Q6_K decode GEMV (1 token): `konyok-msl` (the hand-written MSL GEMVs of
//!   `dsk-kernels`, `cube::kq_gemv_hand`), `konyok-cube` (their `#[cube]` ports, `cube::kq_gemv_cube`,
//!   autotuned) and `ggml`; `err` vs `konyok-msl`.
//!
//!   These two groups have no code here: the kernels are declared with `#[konyok_kernel]` and benched
//!   by `konyok_bench::kernels::run` (`KONYOK_BENCH_SWEEP=1` adds every knob configuration as
//!   `konyok-cube[<knobs>]`; docs/kernel-macro.md).
//! * `moe-gemv/<fmt>`: one token routed to `k` of the bank's experts: `ggml` (`kernel_mul_mv_id`,
//!   one launch) and `konyok-loop` (one CubeCL GEMV per routed expert, what this branch has).
//! * `moe-gemm/<fmt>`: pp512 routed evenly over the experts, `konyok-loop` (one GEMM per expert).
//!
//! The summary table and `target/konyok-bench/quant.json` come from `konyok_bench::finish`;
//! `scripts/bench-gate.py` compares the JSON with the checked-in baseline.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    missing_debug_implementations
)]

konyok_backend::with_cube! {
    #[path = "quant/imp.rs"]
    mod imp;
    fn run() {
        imp::run();
    }
}

konyok_backend::without_cube! {
    fn run() {
        eprintln!("konyok-quant benches: no CubeCL runtime in this build (add --features konyok-backend/metal)");
    }
}

fn main() {
    run();
}
