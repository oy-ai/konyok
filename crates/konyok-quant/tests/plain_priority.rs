// SPDX-License-Identifier: Apache-2.0

//! Kernel selection for plain (BF16/F16/F32) weights on a CubeCL device.
//!
//! Under `F32` the device GEMV/GEMM (`qmatmul_plain_cube`) must outrank `qmatmul_dense`, which
//! decodes the weight into a dense f32 matrix and multiplies it with a generic, autotuned matmul —
//! right for the host GEMM path, wasteful on a GPU (twice the bytes, a kernel tuned for large M).
//! Measured on bonsai/`metal:0` (2026-11-11): the dense path cost 13.8 ms of a 49.7 ms decode step
//! and autotuned 826 ms on the first decode token (3.4 s at prefill); the plain kernel costs
//! ~0.2 ms/step, never autotunes, and its logits are bit-identical on the model.
//!
//! `TorchF32` keeps `qmatmul_dense` (Laya's reference path), so that case is checked too.
//!
//! Skips when the build has no CubeCL runtime (the plain cube kernel is not registered then).

use konyok_backend::{BackendCaps, DeviceKind};
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QuantRegistry};

/// Caps of a CubeCL GPU device.
fn gpu(kind: DeviceKind) -> BackendCaps {
    BackendCaps {
        kind,
        cubecl_kernels: true,
        f16: true,
        bf16: true,
        unified_memory: false,
        autodiff: true,
    }
}

/// The kernel the engine would pick for a BF16 weight under `profile` on `caps`.
fn pick(caps: BackendCaps, profile: NumericsProfile) -> Option<&'static str> {
    let fmt = QuantRegistry::require("bf16").ok()?;
    let candidates: Vec<&'static dyn QMatmulKernel> = QMatmulRegistry::all()
        .into_iter()
        .filter(|k| k.supports(fmt))
        .collect();
    let ctx = KernelCtx {
        caps,
        numerics: profile,
    };
    konyok_ops::select(candidates, &ctx, None)
        .ok()
        .map(|k| k.id())
}

/// A BF16 weight on a CubeCL device under `F32` uses the device kernel, not the dense decode.
#[test]
fn plain_weights_use_the_device_kernel_under_f32() {
    if QMatmulRegistry::get("qmatmul_plain_cube").is_none() {
        eprintln!("skipped: this build has no CubeCL runtime");
        return;
    }
    for kind in [DeviceKind::Metal, DeviceKind::Cuda, DeviceKind::Rocm] {
        assert_eq!(
            pick(gpu(kind), NumericsProfile::F32),
            Some("qmatmul_plain_cube"),
            "{kind:?}"
        );
    }
}

/// `TorchF32` (Laya's reference path) keeps the dense kernel.
#[test]
fn torch_f32_keeps_the_dense_kernel() {
    if QMatmulRegistry::get("qmatmul_plain_cube").is_none() {
        eprintln!("skipped: this build has no CubeCL runtime");
        return;
    }
    assert_eq!(
        pick(gpu(DeviceKind::Metal), NumericsProfile::TorchF32),
        Some("qmatmul_dense")
    );
}

/// Without a CubeCL runtime (Flex) the host dense kernel still wins: nothing changed there.
#[test]
fn flex_keeps_the_dense_kernel() {
    let caps = BackendCaps {
        cubecl_kernels: false,
        ..gpu(DeviceKind::Cpu)
    };
    assert_eq!(pick(caps, NumericsProfile::F32), Some("qmatmul_dense"));
}
