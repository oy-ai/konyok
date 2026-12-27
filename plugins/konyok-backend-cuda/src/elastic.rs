// SPDX-License-Identifier: Apache-2.0

//! [`ElasticMemory`] over CUDA virtual memory: the driver calls are in the vendored `cubecl-cuda`
//! (HH-PATCH.md, "Elastic buffers"), this file only turns tensors into its handles.

use burn::backend::DispatchDevice;
use burn::tensor::{DType, Shape, Tensor};
use konyok_backend::Device;
use konyok_backend::burn_cubecl::{CubeBackend, tensor::CubeTensor};
use konyok_backend::cubecl::cuda::elastic as driver;
use konyok_backend::cubecl::server::{Handle, IoError, ServerError};
use konyok_backend::cubecl::{self, client::Client};
use konyok_backend::elastic::{ElasticMemory, ElasticUsage, Parts};
use konyok_core::{Error, Result};
use std::ops::Range;

/// Smallest tensor worth its own address range: four of the driver's 2 MiB granules, so rounding
/// up to a granule costs at most a quarter of the tensor.
const MIN_BYTES: u64 = 8 << 20;

#[derive(Debug)]
struct CudaElastic;

/// The elastic memory of `device` when it is a CUDA device.
pub(crate) fn on(device: &Device) -> Option<&'static dyn ElasticMemory> {
    matches!(
        device.as_dispatch(),
        DispatchDevice::Cube(cubecl::Device::Cuda(_))
    )
    .then_some(&CudaElastic as &'static dyn ElasticMemory)
}

fn failed(error: ServerError) -> Error {
    match error {
        ServerError::Io(IoError::OutOfMemory { size, .. }) => {
            Error::OutOfMemory(format!("no device memory for {size} more bytes"))
        }
        other => Error::Internal(format!("elastic memory: {other}")),
    }
}

fn cube(tensor: Tensor<4>) -> Result<CubeTensor> {
    tensor
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Internal("elastic memory: not a CubeCL tensor".into()))
}

type Ranges = Vec<(Handle, Range<u64>)>;

fn handles(parts: Parts) -> Result<Option<(Client, Ranges)>> {
    let mut client = None;
    let mut ranges = Vec::with_capacity(parts.len());
    for (tensor, bytes) in parts {
        let tensor = cube(tensor)?;
        client = Some(tensor.client);
        ranges.push((tensor.handle, bytes));
    }
    Ok(client.map(|client| (client, ranges)))
}

impl ElasticMemory for CudaElastic {
    fn zeros(&self, shape: [usize; 4], dtype: DType, device: &Device) -> Result<Option<Tensor<4>>> {
        let shape = Shape::from(shape);
        let size = (shape.num_elements() * dtype.size()) as u64;
        let DispatchDevice::Cube(cube_device) = device.as_dispatch() else {
            return Ok(None);
        };
        if size < MIN_BYTES {
            return Ok(None);
        }
        let client = cube_device.client();
        let handle = driver::empty(&client, size).map_err(failed)?;
        let tensor = CubeTensor::new_contiguous(client, cube_device.clone(), shape, handle, dtype);
        Ok(Some(Tensor::from_primitive::<CubeBackend>(tensor)))
    }

    /// Retries once after the client's pools gave their idle pages back.
    fn commit(&self, parts: Parts) -> Result<()> {
        let Some((client, ranges)) = handles(parts)? else {
            return Ok(());
        };
        match driver::commit(&client, ranges.clone()).map_err(failed) {
            Err(Error::OutOfMemory(_)) => {
                client.memory_cleanup().map_err(failed)?;
                driver::commit(&client, ranges).map_err(failed)
            }
            other => other,
        }
    }

    fn decommit(&self, parts: Parts) -> Result<()> {
        let Some((client, ranges)) = handles(parts)? else {
            return Ok(());
        };
        driver::decommit(&client, ranges).map_err(failed)
    }

    fn usage(&self, tensor: Tensor<4>) -> Result<ElasticUsage> {
        let tensor = cube(tensor)?;
        let size = tensor.handle.size();
        let usage = driver::usage(&tensor.client, tensor.handle).map_err(failed)?;
        Ok(usage.map_or(
            ElasticUsage {
                reserved: size,
                committed: size,
            },
            |usage| ElasticUsage {
                reserved: usage.reserved,
                committed: usage.committed,
            },
        ))
    }
}
