// SPDX-License-Identifier: Apache-2.0

//! Reading one checkpoint's tensors from its [`WeightSource`] with their shapes checked against the
//! configuration (checkpoint headers are untrusted: a wrong shape is an `Err` naming the tensor).

use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{DType, Error, Result};
use konyok_loader::source::{RawTensor, WeightSource};
use konyok_quant::{QWeight, QuantFormat, QuantRegistry};
use std::sync::Arc;

/// A checkpoint's tensors.
#[derive(Clone)]
pub struct Weights {
    pub source: Arc<dyn WeightSource>,
    pub device: Device,
}

impl std::fmt::Debug for Weights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Weights")
            .field("path", &self.source.path())
            .finish()
    }
}

fn format_of(raw: &RawTensor) -> Result<&'static dyn QuantFormat> {
    let id = match raw.dtype {
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::F32 => "f32",
        other => {
            return Err(Error::Format(format!(
                "{}: dtype {other:?}, expected F16/BF16/F32",
                raw.name
            )));
        }
    };
    QuantRegistry::require(id)
}

impl Weights {
    pub fn new(source: Arc<dyn WeightSource>, device: &Device) -> Weights {
        Weights {
            source,
            device: device.clone(),
        }
    }

    /// The tensor `name` with exactly `shape`.
    pub fn raw(&self, name: &str, shape: &[usize]) -> Result<RawTensor> {
        let raw = self.source.tensor(name)?;
        if raw.shape != shape {
            return Err(Error::Format(format!(
                "{name}: shape {:?}, expected {shape:?}",
                raw.shape
            )));
        }
        Ok(raw)
    }

    /// Whether `name` exists.
    pub fn has(&self, name: &str) -> bool {
        self.source.tensor_names().iter().any(|n| n == name)
    }

    /// Decoded f32 values of `name` (shape checked).
    pub fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let raw = self.raw(name, shape)?;
        let n: usize = shape.iter().product();
        konyok_quant::decode_row(format_of(&raw)?, raw.bytes.as_slice(), n)
    }

    pub fn t1(&self, name: &str, len: usize) -> Result<Tensor<1>> {
        let v = self.f32s(name, &[len])?;
        Ok(Tensor::<1>::from_data(
            TensorData::new(v, [len]),
            &self.device,
        ))
    }

    pub fn t2(&self, name: &str, rows: usize, cols: usize) -> Result<Tensor<2>> {
        let v = self.f32s(name, &[rows, cols])?;
        Ok(Tensor::<2>::from_data(
            TensorData::new(v, [rows, cols]),
            &self.device,
        ))
    }

    /// `name` as a `[rows, cols]` matmul weight in its stored format (zero-copy host bytes).
    pub fn qweight(&self, name: &str, rows: usize, cols: usize) -> Result<QWeight> {
        let raw = self.raw(name, &[rows, cols])?;
        Ok(QWeight {
            name: name.to_string(),
            format: format_of(&raw)?,
            rows,
            cols,
            host: raw.bytes,
            device: None,
            ternary: false,
        })
    }
}
