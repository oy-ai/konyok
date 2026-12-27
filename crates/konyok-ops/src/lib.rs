// SPDX-License-Identifier: Apache-2.0
#![allow(missing_docs)]
#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]

//! `konyok-ops` — layer L1: core tensor operations and kernel selection.
//!
//! Three things live here:
//!
//! 1. [`kernel`]: the generic kernel-plugin protocol every L1 crate uses. A *kernel plugin* implements
//!    one op family for some backends; at model-load time the graph asks [`kernel::select`] for the
//!    best plugin for the device's [`BackendCaps`](konyok_backend::BackendCaps) and the model's
//!    [`NumericsProfile`]. Plugins: pure-Rust reference (always, every op), CubeCL (one source for
//!    CUDA/ROCm/Metal/Vulkan/CPU-LLVM), and — only inside `plugins/konyok-backend-*` — vendor variants.
//! 2. [`numerics`]: [`NumericsProfile`], how strictly a kernel must reproduce a reference engine's
//!    rounding (ggml CPU, ggml CUDA, torch fp32). Golden tests pick the profile of their oracle.
//! 3. The core ops themselves, each in two forms:
//!    * `reference`: plain Rust on `&[f32]`, written for clarity and exact op order; the oracle for
//!      every other implementation and the implementation used when nothing faster exists;
//!    * [`tensor`]: the same op on burn `Tensor`s (composition of burn ops, optionally replaced by a
//!      fused CubeCL kernel via a backend extension).
//!
//! Op families owned by other L1 crates: quantised matmul (`konyok-quant`), attention + RoPE (`konyok-attn`),
//! gated delta net + short conv (`konyok-gdn`).

konyok_backend::with_cube! {
    pub mod cube;
    pub mod unit_threads;
}

konyok_backend::with_cube! {
    /// Device launchers (konyok M4 template T-L), one file each, found by `build.rs`.
    mod dev {
        include!(concat!(env!("OUT_DIR"), "/dev.rs"));
    }
}
pub mod ggml;
pub mod graph;
pub mod hadamard;
pub mod host;
#[cfg(target_arch = "x86_64")]
pub mod host_gemm;
pub mod kernel;
pub mod knobs;
pub mod libm;
pub mod numerics;
pub mod profile;
pub mod q8;
pub mod reference;
pub mod step;
pub mod tensor;

pub use kernel::{KernelCtx, KernelPlugin, select, select_weight};
pub use numerics::NumericsProfile;
