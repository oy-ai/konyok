// SPDX-License-Identifier: Apache-2.0

//! Task M4-E02 (H): the device arena of a Cube plan. One handle per slot of the plan's layout
//! (`Plan::arena.bytes`), allocated once; [`Arena::view`] = `CubeTensor::new_contiguous` on a
//! slot's handle, refused (`Error::InvalidInput`) when the view exceeds the slot. Accept
//! `cargo test --features konyok-backend/cube-cpu -p konyok-exec --test arena`.
//!

use konyok_backend::burn_cubecl::CubeDevice;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_backend::cubecl::client::Client;
use konyok_backend::cubecl::server::Handle;
use konyok_core::{DType, Error, Result};
use konyok_kernel::launch::LaunchCx;

/// One slot of the arena: its device buffer and its size in bytes.
#[derive(Debug)]
struct Slot {
    handle: Handle,
    bytes: u64,
}

/// The device buffers of a plan's slots.
pub struct Arena {
    client: Client,
    device: CubeDevice,
    slots: Vec<Slot>,
}

impl std::fmt::Debug for Arena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Arena").field("slots", &self.slots).finish()
    }
}

/// The burn dtype of a plain `konyok_core` dtype; `None` for quantised formats.
fn burn_dtype(dt: DType) -> Option<burn::tensor::DType> {
    use burn::tensor::DType as B;
    Some(match dt {
        DType::F32 => B::F32,
        DType::F16 => B::F16,
        DType::BF16 => B::BF16,
        DType::I32 => B::I32,
        DType::I64 => B::I64,
        DType::U8 => B::U8,
        DType::U32 => B::U32,
        DType::Bool => B::Bool(burn::tensor::BoolStore::Native),
        DType::Quant(_) => return None,
    })
}

impl Arena {
    /// Device bytes of `slots` (what the caller reserves with the memory manager before [`new`]).
    ///
    /// [`new`]: Arena::new
    pub fn bytes_of(slots: &[u64]) -> u64 {
        slots.iter().sum()
    }

    /// One buffer per slot (`slots[i]` bytes).
    pub fn new(cx: &LaunchCx<'_>, slots: &[u64]) -> Result<Arena> {
        let device = match cx.device.as_dispatch() {
            burn::backend::DispatchDevice::Cube(d) => d.clone(),
            _ => return Err(Error::Unsupported("cube arena: not a CubeCL device".into())),
        };
        let mut bufs = Vec::with_capacity(slots.len());
        for &bytes in slots {
            bufs.push(Slot {
                handle: cx.client.empty(bytes as usize),
                bytes,
            });
        }
        Ok(Arena {
            client: cx.client.clone(),
            device,
            slots: bufs,
        })
    }

    /// The identity (allocation id, byte offset) of every slot's buffer, in slot order: a
    /// recording of a plan's launches binds these, so it is valid only while they hold.
    pub fn keys(&self) -> Vec<(usize, u64)> {
        self.slots
            .iter()
            .map(|s| {
                (
                    s.handle.memory.descriptor().id.value,
                    s.handle.offset_start.unwrap_or(0),
                )
            })
            .collect()
    }

    /// A contiguous tensor of `shape` and `dt` over slot `slot`.
    pub fn view(&self, slot: u32, shape: &[usize], dt: DType) -> Result<CubeTensor> {
        let s = self
            .slots
            .get(slot as usize)
            .ok_or_else(|| Error::InvalidInput(format!("arena: no slot {slot}")))?;
        let elems = shape.iter().product::<usize>();
        let size = dt
            .element_size()
            .ok_or_else(|| Error::InvalidInput(format!("arena: no element size for {dt:?}")))?;
        let bytes = (elems as u64)
            .checked_mul(size as u64)
            .ok_or_else(|| Error::InvalidInput("arena: view size overflows".into()))?;
        if bytes > s.bytes {
            return Err(Error::InvalidInput(format!(
                "arena: view of {bytes} bytes exceeds slot {slot} ({} bytes)",
                s.bytes
            )));
        }
        Ok(CubeTensor::new_contiguous(
            self.client.clone(),
            self.device.clone(),
            shape.into(),
            s.handle.clone(),
            burn_dtype(dt).ok_or_else(|| {
                Error::InvalidInput(format!("arena: view dtype {dt:?} on a slot"))
            })?,
        ))
    }
}
