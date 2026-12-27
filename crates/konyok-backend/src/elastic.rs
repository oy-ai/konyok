// SPDX-License-Identifier: Apache-2.0

//! Elastic tensors: the address range is reserved once, device memory is committed and returned by
//! byte range. The address never moves, so a recorded step that uses the tensor stays valid.

use crate::{BackendRegistry, Device};
use burn::tensor::{DType, Tensor};
use konyok_core::Result;
use std::fmt;
use std::ops::Range;

/// Byte ranges of elastic tensors.
pub type Parts = Vec<(Tensor<4>, Range<u64>)>;

/// What an elastic tensor holds, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticUsage {
    /// Address space.
    pub reserved: u64,
    /// Device memory behind it.
    pub committed: u64,
}

/// A backend's elastic memory. Every call but [`zeros`](Self::zeros) waits for the device, so none
/// may run while a step is recorded.
pub trait ElasticMemory: fmt::Debug + Send + Sync {
    /// A tensor of zeros with no memory behind it; `None` when it is too small to gain anything.
    /// A part must be committed before it is written.
    fn zeros(&self, shape: [usize; 4], dtype: DType, device: &Device) -> Result<Option<Tensor<4>>>;

    /// Put zero-filled memory behind `parts`; what has memory keeps it and its content. After an
    /// `OutOfMemory` error some of the parts may have memory.
    fn commit(&self, parts: Parts) -> Result<()>;

    /// Return the memory that lies wholly inside `parts`; they read as zeros afterwards.
    fn decommit(&self, parts: Parts) -> Result<()>;

    /// What `tensor` holds.
    fn usage(&self, tensor: Tensor<4>) -> Result<ElasticUsage>;
}

/// The elastic memory of `device`, `None` where its backend has none.
pub fn elastic(device: &Device) -> Option<&'static dyn ElasticMemory> {
    BackendRegistry::all()
        .into_iter()
        .find_map(|backend| backend.elastic(device))
}
