// SPDX-License-Identifier: Apache-2.0

//! Keeps a Windows device from offering kernels whose NVIDIA headers konyok may not ship.
//!
//! On Windows a kernel is C++ text that NVRTC compiles on the user's PC. Cooperative matrices and
//! TF32 values include `mma.h`, which Attachment A of the CUDA EULA does not list.

use cubecl_core::ir::{DeviceProperties, ElemType, FloatKind};

/// Removes the matrix forms that need `mma.h`. The manual forms on other types are inline PTX and
/// stay.
pub fn without_matrix_header(props: &mut DeviceProperties) {
    let tf32 = ElemType::Float(FloatKind::TF32);
    let matmul = &mut props.features.matmul;
    matmul.cmma.clear();
    matmul
        .mma
        .retain(|form| form.a_type != tf32 && form.b_type != tf32 && form.cd_type != tf32);
    if matmul.mma.is_empty() {
        props.hardware.num_tensor_cores = None;
        props.hardware.min_tensor_cores_dim = None;
    }
}
