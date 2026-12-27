// SPDX-License-Identifier: Apache-2.0

//! On Windows the vendored cubecl-cuda offers no kernel that includes a header konyok may not ship.

#![cfg(feature = "cube-cpu")]

extern crate cubecl as cubecl_core;

#[path = "../../../vendor/cubecl-cuda/src/listed_headers.rs"]
mod listed_headers;

use cubecl_core::ir::{
    DeviceIdentity, DeviceProperties, ElemType, FloatKind, HardwareProperties, IntKind,
    MemoryDeviceProperties, VectorSize,
    features::{Features, MmaConfig},
};
use listed_headers::without_matrix_header;

const F16: ElemType = ElemType::Float(FloatKind::F16);
const BF16: ElemType = ElemType::Float(FloatKind::BF16);
const TF32: ElemType = ElemType::Float(FloatKind::TF32);
const F32: ElemType = ElemType::Float(FloatKind::F32);
const I8: ElemType = ElemType::Int(IntKind::I8);
const I32: ElemType = ElemType::Int(IntKind::I32);

/// A device with four tensor cores and no matrix form yet.
fn device() -> DeviceProperties {
    let unknown = None;
    let mut props = DeviceProperties::new(
        Features::default(),
        MemoryDeviceProperties::new(u64::MAX, 256),
        HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 32,
            max_shared_memory_size: 65536,
            max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: unknown,
            num_cpu_cores: unknown,
            last_level_cache_size: None,
            num_tensor_cores: unknown,
            min_tensor_cores_dim: unknown,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        },
        cubecl_common::profile::TimingMethod::Device,
        DeviceIdentity {
            name: "listed-headers".to_string(),
            fingerprint: "listed-headers".to_string(),
            physical: None,
        },
    );
    props.hardware.num_tensor_cores = Some(4);
    props.hardware.min_tensor_cores_dim = Some(16);
    props
}

fn form(operand: ElemType, result: ElemType) -> MmaConfig {
    MmaConfig {
        a_type: operand,
        b_type: operand,
        cd_type: result,
        m: 16,
        n: 8,
        k: 16,
    }
}

#[test]
fn cooperative_matrices_are_not_offered() {
    let mut props = device();
    props.features.matmul.cmma.extend([form(F16, F32)]);
    without_matrix_header(&mut props);
    assert!(props.features.matmul.cmma.is_empty());
}

#[test]
fn only_the_header_type_leaves_the_manual_forms() {
    let mut props = device();
    let kept = [form(F16, F32), form(BF16, F32), form(I8, I32)];
    props.features.matmul.mma.extend(kept);
    props.features.matmul.mma.extend([form(TF32, F32)]);
    without_matrix_header(&mut props);
    assert_eq!(props.features.matmul.mma.len(), 3);
    assert!(
        kept.iter()
            .all(|form| props.features.matmul.mma.contains(form))
    );
}

#[test]
fn no_matrix_form_means_no_tensor_cores() {
    let mut props = device();
    props.features.matmul.cmma.extend([form(F16, F32)]);
    props.features.matmul.mma.extend([form(TF32, F32)]);
    without_matrix_header(&mut props);
    assert_eq!(props.hardware.num_tensor_cores, None);
    assert_eq!(props.hardware.min_tensor_cores_dim, None);

    let mut props = device();
    props.features.matmul.mma.extend([form(F16, F32)]);
    without_matrix_header(&mut props);
    assert_eq!(props.hardware.num_tensor_cores, Some(4));
    assert_eq!(props.hardware.min_tensor_cores_dim, Some(16));
}
