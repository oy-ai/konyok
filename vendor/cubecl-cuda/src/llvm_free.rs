//! The NVPTX helpers of the LLVM backend that the CUDA runtime borrows, kept local so a Windows
//! build needs no LLVM.
//!
//! Copied from `cubecl-llvm` 0.11.3 (`nvptx/ptx_version.rs` and the NVPTX half of
//! `shared/lowered_features.rs`), MIT OR Apache-2.0. On Linux and macOS the runtime keeps using
//! the originals through its `cubecl-llvm` dependency.

use core::fmt;
use std::ffi::CString;

use cubecl_core::ir::{
    ComplexKind, DeviceProperties, ElemType, FloatKind, IntKind, OpaqueType, UIntKind,
};

/// A PTX ISA version, as the NVPTX target feature spells it: 8.7 is `87`.
///
/// Chosen from the driver rather than left to LLVM, whose default is the oldest the architecture
/// accepts: on Turing that predates the `mma.m16n8k8` and `ldmatrix` the runtime advertises
/// there. NVRTC writes its toolkit's version instead, which an older driver can refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxVersion(u32);

impl PtxVersion {
    /// The newest version a driver of CUDA `driver` loads, as `cuDriverGetVersion` reports it
    /// (12.8 is `12080`). `None` below CUDA 10.0, which leaves LLVM's default. It is never below
    /// the architecture's own minimum: a driver that old cannot run the device at all.
    pub fn for_driver(driver: i32) -> Option<Self> {
        DRIVER_PTX
            .iter()
            .find(|(first_driver, _)| driver >= *first_driver)
            .map(|(_, ptx)| Self(*ptx))
    }

    /// The NVPTX target feature that selects this version.
    pub fn target_feature(self) -> CString {
        CString::new(format!("+{self}")).expect("the feature has no NUL")
    }
}

impl fmt::Display for PtxVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ptx{}", self.0)
    }
}

/// The first CUDA release to load each PTX version, newest first, as clang maps them. It stops
/// at 9.3, the newest this LLVM emits: a newer driver still loads it.
const DRIVER_PTX: &[(i32, u32)] = &[
    (13030, 93),
    (13020, 92),
    (13010, 91),
    (13000, 90),
    (12090, 88),
    (12080, 87),
    (12050, 85),
    (12040, 84),
    (12030, 83),
    (12020, 82),
    (12010, 81),
    (12000, 80),
    (11080, 78),
    (11070, 77),
    (11060, 76),
    (11050, 75),
    (11040, 74),
    (11030, 73),
    (11020, 72),
    (11010, 71),
    (11000, 70),
    (10020, 65),
    (10010, 64),
    (10000, 63),
];

const HALF: ElemType = ElemType::Float(FloatKind::F16);
const BF16: ElemType = ElemType::Float(FloatKind::BF16);

/// The GPU target a device's features are narrowed for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTarget {
    Nvptx,
}

/// Narrows `props` to what the LLVM backend lowers for `target`: the matrix forms that target
/// has register shapes for, and nothing that neither target lowers.
pub fn restrict_features(props: &mut DeviceProperties, target: GpuTarget) {
    match target {
        GpuTarget::Nvptx => keep_nvptx_matrix_forms(props),
    }
    restrict_common(props);
}

/// An accumulator the half-precision matrix instructions of NVPTX write.
fn is_half_or_single(ty: ElemType) -> bool {
    matches!(
        ty,
        ElemType::Float(FloatKind::F16) | ElemType::Float(FloatKind::F32)
    )
}

/// Keeps the matrix forms NVPTX has register shapes for: `f16` and `bf16` operands (the latter
/// accumulating in `f32`), `i8`/`u8` operands accumulating in `i32`, and the TF32 geometries NVVM
/// implements, which take `f32` storage and opaque `i32` registers at the matrix call boundary.
fn keep_nvptx_matrix_forms(props: &mut DeviceProperties) {
    let byte = |ty: ElemType| {
        matches!(
            ty,
            ElemType::Int(IntKind::I8) | ElemType::UInt(UIntKind::U8)
        )
    };

    let tf32 = ElemType::Float(FloatKind::TF32);
    let f32 = ElemType::Float(FloatKind::F32);
    let matmul = &mut props.features.matmul;
    matmul.cmma.retain(|config| {
        let half =
            config.a_type == HALF && config.b_type == HALF && is_half_or_single(config.cd_type);
        let bf16 = config.a_type == BF16 && config.b_type == BF16 && config.cd_type == f32;
        let tf32 = config.a_type == tf32
            && config.b_type == tf32
            && config.cd_type == f32
            && (config.m, config.n, config.k) == (16, 16, 8);
        half || bf16 || tf32
    });
    matmul.mma.retain(|config| {
        let floats = (config.a_type == HALF || config.a_type == BF16)
            && config.b_type == config.a_type
            && config.cd_type == ElemType::Float(FloatKind::F32);
        let integers = byte(config.a_type)
            && byte(config.b_type)
            && config.cd_type == ElemType::Int(IntKind::I32);
        let tf32 = config.a_type == tf32
            && config.b_type == tf32
            && config.cd_type == f32
            && config.m == 16
            && config.n == 8
            && matches!(config.k, 4 | 8);
        floats || integers || tf32
    });
}

/// What neither GPU target lowers: the cube-level matrix API and the scaled instructions with
/// their `block_scale` operands, TMA, clusters, async copy, the tensor-map and barrier opaque
/// types, `bf16` and vector atomics, and complex arithmetic.
fn restrict_common(props: &mut DeviceProperties) {
    let matmul = &mut props.features.matmul;
    matmul.cube_mma = Default::default();
    matmul.scaled_mma = Default::default();
    matmul.cmma_tensor_addressing = false;
    if matmul.cmma.is_empty() && matmul.mma.is_empty() {
        props.hardware.num_tensor_cores = None;
        props.hardware.min_tensor_cores_dim = None;
    }

    props.features.tma = Default::default();
    props.features.cube_cluster = false;
    props.features.copy_async = false;
    props.features.types.opaque.remove(&OpaqueType::TensorMap);
    props.features.types.opaque.remove(&OpaqueType::Barrier);

    props
        .features
        .types
        .atomic
        .retain(|ty, _| ty.elem_type() != BF16);

    props.features.types.complex.clear();
    for kind in [ComplexKind::C32, ComplexKind::C64] {
        props.features.types.elem.remove(&ElemType::Complex(kind));
    }

    props
        .features
        .types
        .atomic
        .retain(|ty, _| ty.vector_size() == 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl_common::profile::TimingMethod;
    use cubecl_core::ir::{
        DeviceIdentity, HardwareProperties, MemoryDeviceProperties, Type, VectorSize,
        features::{AtomicUsage, ComplexUsage, Features, MmaConfig, Tma},
    };

    /// A device as the CUDA runtime builds one, with the tensor-core count a caller gives.
    fn device(num_tensor_cores: Option<u32>) -> DeviceProperties {
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 32,
            max_shared_memory_size: 65536,
            max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: None,
            num_cpu_cores: None,
            last_level_cache_size: None,
            num_tensor_cores,
            min_tensor_cores_dim: Some(16),
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };
        DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity {
                name: "llvm-free".to_string(),
                fingerprint: "llvm-free".to_string(),
                physical: None,
            },
        )
    }

    fn config(a: ElemType, b: ElemType, cd: ElemType, m: u32, n: u32, k: u32) -> MmaConfig {
        MmaConfig {
            a_type: a,
            b_type: b,
            cd_type: cd,
            m,
            n,
            k,
        }
    }

    #[test]
    fn llvm_free_ptx_version_reads_the_driver_table() {
        assert_eq!(PtxVersion::for_driver(13050), Some(PtxVersion(93)));
        assert_eq!(PtxVersion::for_driver(12090), Some(PtxVersion(88)));
        assert_eq!(PtxVersion::for_driver(12080), Some(PtxVersion(87)));
        assert_eq!(PtxVersion::for_driver(12060), Some(PtxVersion(85)));
        assert_eq!(PtxVersion::for_driver(10000), Some(PtxVersion(63)));
        assert_eq!(PtxVersion::for_driver(8000), None);
    }

    #[test]
    fn llvm_free_ptx_version_never_decreases_with_the_driver() {
        let mut previous = 0;
        for driver in (10_000..=13_030).step_by(10) {
            if let Some(version) = PtxVersion::for_driver(driver) {
                assert!(version.0 >= previous, "driver {driver}");
                previous = version.0;
            }
        }
    }

    #[test]
    fn llvm_free_ptx_version_names_the_target_feature() {
        let version = PtxVersion(87);
        assert_eq!(version.to_string(), "ptx87");
        assert_eq!(version.target_feature().as_c_str(), c"+ptx87");
    }

    #[test]
    fn llvm_free_restrict_features_keeps_the_forms_nvptx_lowers() {
        let tf32 = ElemType::Float(FloatKind::TF32);
        let f32 = ElemType::Float(FloatKind::F32);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let f16 = ElemType::Float(FloatKind::F16);
        let i8 = ElemType::Int(IntKind::I8);
        let i32 = ElemType::Int(IntKind::I32);
        let generations = [("sm_75", Some(8)), ("sm_86", Some(4)), ("sm_90", Some(4))];
        for (arch, tensor_cores) in generations {
            let mut props = device(tensor_cores);
            props.features.matmul.cmma.extend([
                config(f16, f16, f32, 16, 16, 16),
                config(bf16, bf16, bf16, 16, 16, 16),
                config(tf32, tf32, f32, 16, 16, 8),
                config(tf32, tf32, f32, 16, 8, 16),
                config(i8, i8, i32, 16, 16, 16),
            ]);
            props.features.matmul.mma.extend([
                config(f16, f16, f32, 16, 8, 8),
                config(f16, f16, f16, 16, 8, 16),
                config(f16, bf16, f32, 16, 8, 8),
                config(bf16, bf16, f32, 16, 8, 16),
                config(i8, i8, i32, 16, 8, 16),
                config(tf32, tf32, f32, 16, 8, 4),
                config(tf32, tf32, f32, 16, 8, 8),
                config(tf32, tf32, f32, 16, 8, 16),
            ]);
            restrict_features(&mut props, GpuTarget::Nvptx);
            assert_eq!(props.features.matmul.cmma.len(), 2, "{arch}");
            assert!(
                props
                    .features
                    .matmul
                    .cmma
                    .contains(&config(f16, f16, f32, 16, 16, 16)),
                "{arch}"
            );
            assert!(
                props
                    .features
                    .matmul
                    .cmma
                    .contains(&config(tf32, tf32, f32, 16, 16, 8)),
                "{arch}"
            );
            assert_eq!(props.features.matmul.mma.len(), 5, "{arch}");
            for kept in [
                config(f16, f16, f32, 16, 8, 8),
                config(bf16, bf16, f32, 16, 8, 16),
                config(i8, i8, i32, 16, 8, 16),
                config(tf32, tf32, f32, 16, 8, 4),
                config(tf32, tf32, f32, 16, 8, 8),
            ] {
                assert!(
                    props.features.matmul.mma.contains(&kept),
                    "{arch}: {kept:?}"
                );
            }
        }
    }

    #[test]
    fn llvm_free_restrict_features_drops_what_neither_target_lowers() {
        let mut props = device(Some(8));
        props.features.tma.insert(Tma::SwizzleAtomicity);
        props.features.cube_cluster = true;
        props.features.copy_async = true;
        props.features.types.opaque.insert(OpaqueType::TensorMap);
        props.features.types.opaque.insert(OpaqueType::Barrier);
        props.features.types.complex.insert(
            ElemType::Complex(ComplexKind::C32),
            ComplexUsage::Core | ComplexUsage::Compare,
        );
        props.register_atomic_type_usage(Type::atomic(BF16), AtomicUsage::all());
        restrict_features(&mut props, GpuTarget::Nvptx);
        assert!(props.features.tma.is_empty());
        assert!(!props.features.cube_cluster);
        assert!(!props.features.copy_async);
        assert!(!props.features.types.opaque.contains(&OpaqueType::TensorMap));
        assert!(!props.features.types.opaque.contains(&OpaqueType::Barrier));
        assert!(props.features.types.complex.is_empty());
        assert!(
            !props
                .features
                .types
                .elem
                .contains_key(&ElemType::Complex(ComplexKind::C32))
        );
        assert!(!props.features.types.atomic.contains_key(&Type::atomic(BF16)));
        assert_eq!(props.hardware.num_tensor_cores, None);
        assert_eq!(props.hardware.min_tensor_cores_dim, None);
    }
}