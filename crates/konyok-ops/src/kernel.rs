// SPDX-License-Identifier: Apache-2.0

//! Kernel plugin protocol shared by all L1 op families.
//!
//! Each op family (quantised matmul, attention, GDN, fused norms, ...) declares its own plugin trait
//! that extends [`KernelPlugin`] and its own registry (`konyok_core::declare_registry!`). Selection is
//! the same everywhere: among the registered plugins that report `Some(priority)` for the context,
//! the highest priority wins; ties break on id (deterministic). Reference kernels report a low
//! priority for every context, so selection never fails for a supported op.

use crate::NumericsProfile;
use crate::numerics::CudaClass;
use konyok_backend::BackendCaps;
use konyok_core::{Error, Plugin, Result};

/// What a kernel is selected for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelCtx {
    pub caps: BackendCaps,
    pub numerics: NumericsProfile,
}

/// Supertrait of every kernel plugin trait.
pub trait KernelPlugin: Plugin {
    /// `Some(priority)` when this kernel can run in `ctx` (higher wins), `None` when it cannot.
    /// Conventional priorities: reference 0, generic CubeCL 50, tuned CubeCL 70, vendor-specific 90.
    fn priority(&self, ctx: &KernelCtx) -> Option<i32>;

    /// True for CubeCL kernels. `select` never picks such a kernel when `ctx.caps.cubecl_kernels` is
    /// false, whatever `priority` says: a `#[backend_extension]` call with a Flex tensor panics
    /// (review 11-04, P0-6). Conformance checks every kernel against this.
    fn needs_cubecl(&self) -> bool {
        false
    }

    /// Whether this kernel's *arithmetic* reproduces `profile`'s rounding within its family's
    /// tolerance. `select` skips kernels that do not, so under `GgmlCpu` a fast f32 kernel can never
    /// be chosen over the ggml-emulating one by priority alone. Override to narrow; the default
    /// claims every profile, which is only true for kernels without rounding choices.
    ///
    /// This is the device-independent half of the claim: a CubeCL kernel's source can be the right
    /// algorithm while the runtime's reduction order is not (see [`Self::reproduces_on`]).
    fn reproduces(&self, _profile: NumericsProfile) -> bool {
        true
    }

    /// Whether this kernel reproduces `profile` on a device with `caps` — the claim `select` acts
    /// on. Host kernels run on the CPU whatever device holds the weights, so for them this is
    /// [`Self::reproduces`]. A CubeCL kernel also needs the runtime to deliver the profile's order
    /// (`NumericsProfile::reproduced_on`): `GgmlCuda` is llama.cpp-hh's CUDA order, and a
    /// wgpu/Vulkan/Metal workgroup reduction does not sum in it (Vulkan conformance: 1e-3 on Q8_0;
    /// 2026-11). Such a kernel is never selected there — a host kernel that does reproduce the
    /// profile serves the op instead.
    fn reproduces_on(&self, profile: NumericsProfile, caps: &BackendCaps) -> bool {
        self.reproduces(profile) && (!self.needs_cubecl() || profile.reproduced_on(caps))
    }
}

/// Reference kernels use this priority.
pub const PRIORITY_REFERENCE: i32 = 0;
/// Generic CubeCL kernels.
pub const PRIORITY_CUBE: i32 = 50;
/// Autotuned / shape-specialised CubeCL kernels.
pub const PRIORITY_CUBE_TUNED: i32 = 70;
/// Vendor-specific kernels (only in plugins/konyok-backend-*).
pub const PRIORITY_VENDOR: i32 = 90;

/// Pick the best kernel from `candidates` (usually `SomeRegistry::all()`).
/// `KONYOK_KERNEL_FORCE=<id>` (read by the caller and passed as `force`) pins a kernel for A/B and golden runs.
pub fn select<T>(
    candidates: Vec<&'static T>,
    ctx: &KernelCtx,
    force: Option<&str>,
) -> Result<&'static T>
where
    T: KernelPlugin + ?Sized,
{
    if let Some(id) = force {
        return candidates
            .into_iter()
            .find(|k| k.id() == id)
            .ok_or_else(|| Error::NotFound(format!("forced kernel {id:?} is not registered")));
    }
    let mut best: Option<(i32, &'static T)> = None;
    for k in candidates {
        if k.needs_cubecl() && !ctx.caps.cubecl_kernels {
            continue;
        }
        if !k.reproduces_on(ctx.numerics, &ctx.caps) {
            continue;
        }
        if let Some(p) = k.priority(ctx) {
            best = match best {
                Some((bp, bk)) if bp > p || (bp == p && bk.id() <= k.id()) => Some((bp, bk)),
                _ => Some((p, k)),
            };
        }
    }
    best.map(|(_, k)| k)
        .ok_or_else(|| Error::Unsupported(format!("no kernel for {ctx:?}")))
}

/// [`select`] for one weight of format `format` (a quant-format plugin id) whose per-weight class
/// is `class` ([`cuda_weight_class`](crate::numerics::cuda_weight_class); `None` where no class
/// decision applies). Returns the kernel and the context it is selected and runs in.
///
/// `None` and `Emulation` select in `ctx`. `Cube` selects in the `F32` class: kernels that
/// reproduce `F32` but not the profile of `ctx` (the CubeCL and dense k-/i-quant kernels) stay
/// candidates instead of being dropped, and the weight runs in that class. `Refuse` names the
/// format and selects nothing.
pub fn select_weight<T>(
    candidates: Vec<&'static T>,
    ctx: &KernelCtx,
    force: Option<&str>,
    format: &str,
    class: Option<CudaClass>,
) -> Result<(&'static T, KernelCtx)>
where
    T: KernelPlugin + ?Sized,
{
    let ctx = match class {
        None | Some(CudaClass::Emulation) => *ctx,
        Some(CudaClass::Cube) => KernelCtx {
            numerics: NumericsProfile::F32,
            ..*ctx
        },
        Some(CudaClass::Refuse) => {
            return Err(Error::Unsupported(format!(
                "weight format {format} has no CUDA path under the default (ggml_cuda) \
                 numerics; rerun with --numerics f32"
            )));
        }
    };
    Ok((select(candidates, &ctx, force)?, ctx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use konyok_backend::DeviceKind;
    use konyok_core::{declare_registry, register};

    trait Dummy: KernelPlugin {}
    declare_registry!(DummyRegistry => dyn Dummy);

    struct Ref;
    impl Plugin for Ref {
        fn id(&self) -> &'static str {
            "ref"
        }
    }
    impl KernelPlugin for Ref {
        fn priority(&self, _: &KernelCtx) -> Option<i32> {
            Some(PRIORITY_REFERENCE)
        }
    }
    impl Dummy for Ref {}

    struct Cube;
    impl Plugin for Cube {
        fn id(&self) -> &'static str {
            "cube"
        }
    }
    impl KernelPlugin for Cube {
        fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
            ctx.caps.cubecl_kernels.then_some(PRIORITY_CUBE)
        }
        fn needs_cubecl(&self) -> bool {
            true
        }
    }

    /// A buggy CubeCL kernel that claims a priority everywhere and only does f32.
    struct Greedy;
    impl Plugin for Greedy {
        fn id(&self) -> &'static str {
            "greedy"
        }
    }
    impl KernelPlugin for Greedy {
        fn priority(&self, _: &KernelCtx) -> Option<i32> {
            Some(PRIORITY_VENDOR)
        }
        fn needs_cubecl(&self) -> bool {
            true
        }
        fn reproduces(&self, profile: NumericsProfile) -> bool {
            profile == NumericsProfile::F32
        }
    }
    impl Dummy for Greedy {}
    register!(DummyRegistry, Greedy);
    impl Dummy for Cube {}

    register!(DummyRegistry, Ref);
    register!(DummyRegistry, Cube);

    #[test]
    fn selects_by_caps() {
        let mut ctx = KernelCtx {
            caps: BackendCaps::default(),
            numerics: NumericsProfile::F32,
        };
        ctx.numerics = NumericsProfile::GgmlCpu;
        assert_eq!(
            select(DummyRegistry::all(), &ctx, None).unwrap().id(),
            "ref"
        );
        ctx.caps.cubecl_kernels = true;
        assert_eq!(
            select(DummyRegistry::all(), &ctx, None).unwrap().id(),
            "cube"
        );
        ctx.numerics = NumericsProfile::F32;
        assert_eq!(
            select(DummyRegistry::all(), &ctx, None).unwrap().id(),
            "greedy"
        );
        assert_eq!(
            select(DummyRegistry::all(), &ctx, Some("ref"))
                .unwrap()
                .id(),
            "ref"
        );
        assert!(select(DummyRegistry::all(), &ctx, Some("nope")).is_err());
    }

    declare_registry!(KindRegistry => dyn Dummy);

    /// A CubeCL kernel whose arithmetic is the CUDA order (like `qmatmul_cube`).
    struct CudaOrderCube;
    impl Plugin for CudaOrderCube {
        fn id(&self) -> &'static str {
            "cuda_order_cube"
        }
    }
    impl KernelPlugin for CudaOrderCube {
        fn priority(&self, ctx: &KernelCtx) -> Option<i32> {
            ctx.caps.cubecl_kernels.then_some(PRIORITY_CUBE)
        }
        fn needs_cubecl(&self) -> bool {
            true
        }
    }
    impl Dummy for CudaOrderCube {}

    /// The host emulation that serves the op where the runtime cannot deliver the order.
    struct HostEmulation;
    impl Plugin for HostEmulation {
        fn id(&self) -> &'static str {
            "host_emulation"
        }
    }
    impl KernelPlugin for HostEmulation {
        fn priority(&self, _: &KernelCtx) -> Option<i32> {
            Some(PRIORITY_REFERENCE)
        }
    }
    impl Dummy for HostEmulation {}

    register!(KindRegistry, CudaOrderCube);
    register!(KindRegistry, HostEmulation);

    #[test]
    fn a_ggml_cuda_claim_is_qualified_by_the_device_kind() {
        let caps = |kind| BackendCaps {
            kind,
            cubecl_kernels: true,
            ..BackendCaps::default()
        };
        let ctx = |kind| KernelCtx {
            caps: caps(kind),
            numerics: NumericsProfile::GgmlCuda,
        };
        let pick = |kind| select(KindRegistry::all(), &ctx(kind), None).unwrap().id();

        assert!(CudaOrderCube.reproduces(NumericsProfile::GgmlCuda));
        for kind in [DeviceKind::Cuda, DeviceKind::Cpu] {
            assert!(
                CudaOrderCube.reproduces_on(NumericsProfile::GgmlCuda, &caps(kind)),
                "{kind:?}"
            );
            assert_eq!(pick(kind), "cuda_order_cube", "{kind:?}");
        }
        for kind in [DeviceKind::Metal, DeviceKind::Vulkan, DeviceKind::Rocm] {
            assert!(
                !CudaOrderCube.reproduces_on(NumericsProfile::GgmlCuda, &caps(kind)),
                "{kind:?}"
            );
            assert_eq!(pick(kind), "host_emulation", "{kind:?}");
            assert!(HostEmulation.reproduces_on(NumericsProfile::GgmlCuda, &caps(kind)));
        }
        let f32_on_metal = KernelCtx {
            caps: caps(DeviceKind::Metal),
            numerics: NumericsProfile::F32,
        };
        assert_eq!(
            select(KindRegistry::all(), &f32_on_metal, None)
                .unwrap()
                .id(),
            "cuda_order_cube"
        );
        let flex = KernelCtx {
            caps: BackendCaps::default(),
            numerics: NumericsProfile::GgmlCuda,
        };
        assert_eq!(
            select(KindRegistry::all(), &flex, None).unwrap().id(),
            "host_emulation"
        );
    }
}
