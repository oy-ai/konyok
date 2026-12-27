// SPDX-License-Identifier: Apache-2.0

//! M1-09 (H). The tensor index of a source (headers only).

use crate::resolved::{TensorIndex, TensorInfo, TensorTy};
use konyok_core::{DType, Error, GgmlType, Result};
use konyok_loader::{RawTensor, WeightSource};
use std::collections::BTreeMap;

/// M1-09. Every tensor of `src`: name → [`crate::resolved::TensorInfo`] (row-major shape as
/// `u64`, ggml type, stored bytes = `RawTensor::bytes.len()`).
///
/// * A tensor without `ggml_type` (safetensors) maps its `DType`: `F32` → `GgmlType::F32`,
///   `F16` → `F16`, `BF16` → `BF16`; any other → `Error::Unsupported` naming the tensor.
/// * Errors of `src.tensor(name)` propagate.
pub fn index(src: &dyn WeightSource) -> Result<TensorIndex> {
    let mut out = BTreeMap::new();
    for name in src.tensor_names() {
        let t = src.tensor(&name)?;
        let info = TensorInfo {
            ty: ty_of(&t)?,
            bytes: t.bytes.len() as u64,
        };
        out.insert(name, info);
    }
    Ok(TensorIndex(out))
}

/// The file type of one tensor (the mapping of [`index`]).
pub fn ty_of(t: &RawTensor) -> Result<TensorTy> {
    let ggml = match t.ggml_type {
        Some(g) => g,
        None => match t.dtype {
            DType::F32 => GgmlType::F32,
            DType::F16 => GgmlType::F16,
            DType::BF16 => GgmlType::BF16,
            other => {
                return Err(Error::Unsupported(format!(
                    "tensor {}: no ggml type for dtype {other:?}",
                    t.name
                )));
            }
        },
    };
    let shape = t.shape.iter().map(|&d| d as u64).collect();
    Ok(TensorTy { shape, ggml })
}
