// SPDX-License-Identifier: Apache-2.0

//! `NumericsProfile::GgmlCuda` is llama.cpp-hh's **CUDA** summation order (Q8_1 activations, MMVQ
//! order). A CubeCL kernel whose source is that algorithm may still claim it as its arithmetic, but
//! a wgpu/Vulkan/Metal workgroup reduction does not sum in that order — Vulkan conformance measured
//! 1e-3 on Q8_0 (2026-11). So `select` must never choose such a kernel there; a host kernel that
//! does reproduce the order serves the op instead, on any device.
//!
//! Task 002, 2026-11-11: the claim is device-qualified (`KernelPlugin::reproduces_on`), and the
//! device kind travels in `BackendCaps::kind`. CUDA behaviour is unchanged.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_backend::{BackendCaps, BackendRegistry, DeviceKind, DeviceSpec};
use konyok_ops::{KernelCtx, KernelPlugin, NumericsProfile};

/// Every kernel family, as `KernelPlugin` trait objects.
fn families() -> Vec<(&'static str, Vec<&'static dyn KernelPlugin>)> {
    vec![
        (
            "qmatmul",
            konyok_quant::QMatmulRegistry::all()
                .into_iter()
                .map(|k| k as &'static dyn KernelPlugin)
                .collect(),
        ),
        (
            "attention",
            konyok_attn::AttentionRegistry::all()
                .into_iter()
                .map(|k| k as &'static dyn KernelPlugin)
                .collect(),
        ),
        (
            "gdn",
            konyok_gdn::GdnRegistry::all()
                .into_iter()
                .map(|k| k as &'static dyn KernelPlugin)
                .collect(),
        ),
        (
            "short_conv",
            konyok_gdn::ShortConvRegistry::all()
                .into_iter()
                .map(|k| k as &'static dyn KernelPlugin)
                .collect(),
        ),
    ]
}

fn caps(kind: DeviceKind) -> BackendCaps {
    BackendCaps {
        kind,
        cubecl_kernels: true,
        ..BackendCaps::default()
    }
}

/// The acceptance rule: on a runtime that does not deliver ggml's CUDA order, no CubeCL kernel
/// claims `GgmlCuda`, and selection falls back to a host kernel that does.
#[test]
fn no_cubecl_kernel_claims_ggml_cuda_on_a_non_cuda_device() {
    for (name, kernels) in families() {
        for kind in [DeviceKind::Metal, DeviceKind::Vulkan, DeviceKind::Rocm] {
            let c = caps(kind);
            let ctx = KernelCtx {
                caps: c,
                numerics: NumericsProfile::GgmlCuda,
            };
            for k in &kernels {
                if k.needs_cubecl() {
                    assert!(
                        !k.reproduces_on(NumericsProfile::GgmlCuda, &c),
                        "{name}/{} claims GgmlCuda on {kind:?}",
                        k.id()
                    );
                } else {
                    assert_eq!(
                        k.reproduces_on(NumericsProfile::GgmlCuda, &c),
                        k.reproduces(NumericsProfile::GgmlCuda),
                        "{name}/{} claim changed on {kind:?}",
                        k.id()
                    );
                }
            }
            let chosen = konyok_ops::select(kernels.clone(), &ctx, None)
                .unwrap_or_else(|e| panic!("{name}: no kernel under GgmlCuda on {kind:?}: {e}"));
            assert!(
                !chosen.needs_cubecl(),
                "{name}: selected CubeCL kernel {} on {kind:?}",
                chosen.id()
            );
            assert!(
                chosen.reproduces(NumericsProfile::GgmlCuda),
                "{name}: {} does not claim GgmlCuda",
                chosen.id()
            );
        }
    }
}

/// CUDA behaviour is unchanged: on a CUDA device kind the CubeCL kernels still claim `GgmlCuda` and
/// still win by priority. The CubeCL CPU runtime is the second honest claimant — `konyok-quant`'s
/// in-crate tests prove it bit-exact to the CUDA host emulation, and it is the CI device for the
/// profile.
#[test]
fn a_cuda_or_cubecl_cpu_device_keeps_the_claim() {
    for (name, kernels) in families() {
        for kind in [DeviceKind::Cuda, DeviceKind::Cpu] {
            let c = caps(kind);
            let ctx = KernelCtx {
                caps: c,
                numerics: NumericsProfile::GgmlCuda,
            };
            let mut cubecl = 0;
            let mut claimants = 0;
            for k in &kernels {
                if !k.needs_cubecl() {
                    continue;
                }
                cubecl += 1;
                assert_eq!(
                    k.reproduces_on(NumericsProfile::GgmlCuda, &c),
                    k.reproduces(NumericsProfile::GgmlCuda),
                    "{name}/{} claim changed on {kind:?}",
                    k.id()
                );
                if k.reproduces(NumericsProfile::GgmlCuda) {
                    claimants += 1;
                }
            }
            assert!(
                cubecl == 0 || claimants > 0,
                "{name}: no CubeCL kernel claims GgmlCuda on {kind:?}"
            );
            let chosen = konyok_ops::select(kernels.clone(), &ctx, None).unwrap();
            if cubecl > 0 {
                assert!(
                    chosen.needs_cubecl(),
                    "{name}: {} chosen over a CubeCL kernel on {kind:?}",
                    chosen.id()
                );
            }
        }
    }
}

/// Other profiles are device-independent: a Metal device still gets the CubeCL kernels under `F32`.
#[test]
fn other_profiles_are_not_narrowed_by_the_device_kind() {
    for (name, kernels) in families() {
        let c = caps(DeviceKind::Metal);
        for profile in [NumericsProfile::F32, NumericsProfile::TorchF32] {
            for k in &kernels {
                assert_eq!(
                    k.reproduces_on(profile, &c),
                    k.reproduces(profile),
                    "{name}/{} under {profile:?} on Metal",
                    k.id()
                );
            }
        }
    }
}

/// The real device: whatever `KONYOK_TEST_CUBE_DEVICE` names (default `metal:0`), its caps must carry
/// that runtime's kind, and the `GgmlCuda` claim must match what the kind can deliver. Skipped when
/// the runtime is not compiled in or no device is present (the default-feature gate build).
#[test]
fn the_opened_device_qualifies_the_claim_by_its_kind() {
    let spec: DeviceSpec = konyok_testkit::knobs::test::get()
        .test_cube_device
        .clone()
        .unwrap_or_else(|| "metal:0".to_string())
        .parse()
        .expect("KONYOK_TEST_CUBE_DEVICE");
    let Some(plugin) = BackendRegistry::get(&spec.backend) else {
        eprintln!("{}: backend not compiled in; skipped", spec.backend);
        return;
    };
    if plugin.device_count() == 0 {
        eprintln!("{spec}: no device; skipped");
        return;
    }
    let (_dev, c) = konyok_backend::open_with_caps(&spec).unwrap();
    assert_eq!(c.kind, plugin.kind(), "{spec}");
    let delivers = c.kind.reproduces_ggml_cuda_order();
    let cubecl = families()
        .iter()
        .map(|(_, ks)| ks.iter().filter(|k| k.needs_cubecl()).count())
        .sum::<usize>();
    eprintln!(
        "{spec}: kind {:?}, delivers the CUDA order: {delivers}, {cubecl} CubeCL kernel(s) registered",
        c.kind
    );
    for (name, kernels) in families() {
        for k in &kernels {
            if !k.needs_cubecl() {
                continue;
            }
            assert_eq!(
                k.reproduces_on(NumericsProfile::GgmlCuda, &c),
                k.reproduces(NumericsProfile::GgmlCuda) && delivers,
                "{name}/{} under GgmlCuda on {spec} (kind {:?})",
                k.id(),
                c.kind
            );
        }
    }
}
