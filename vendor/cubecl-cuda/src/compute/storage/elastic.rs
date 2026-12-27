//! konyok patch (HH-PATCH.md, "Elastic buffers"): one virtual address range per buffer whose
//! physical memory is mapped and returned granule by granule.
//!
//! A granule without memory of its own is mapped to one shared chunk of zeros, so a kernel that
//! reads past the committed part reads zeros instead of faulting the context.

use cudarc::driver::{
    DriverError,
    sys::{self, CUdeviceptr, CUmemAccess_flags_enum, CUmemGenericAllocationHandle, CUstream},
};
use std::{mem::MaybeUninit, ops::Range};

/// The driver's `CUmemLocation`: its Rust field names change between CUDA versions, its layout
/// does not.
#[repr(C)]
struct DeviceLocation {
    kind: sys::CUmemLocationType,
    ordinal: core::ffi::c_int,
}

fn location(device: sys::CUdevice) -> sys::CUmemLocation {
    let location = DeviceLocation {
        kind: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
        ordinal: device,
    };
    // SAFETY: `CUmemLocation` is `{ enum type; int id; }` in every CUDA version (13.2 wrapped the
    // `int` in a union), which is `DeviceLocation`; `transmute` checks the size.
    unsafe { core::mem::transmute::<DeviceLocation, sys::CUmemLocation>(location) }
}

fn allocate(
    device: sys::CUdevice,
    granule: u64,
) -> Result<CUmemGenericAllocationHandle, DriverError> {
    // SAFETY: the all-zero `CUmemAllocationProp` is valid (no handle type, no metadata); the
    // driver writes `handle` on success.
    unsafe {
        let mut properties: sys::CUmemAllocationProp = core::mem::zeroed();
        properties.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location = location(device);
        let mut handle = MaybeUninit::uninit();
        sys::cuMemCreate(handle.as_mut_ptr(), granule as usize, &properties, 0).result()?;
        Ok(handle.assume_init())
    }
}

/// Wait for everything the context runs: no launch may be using a mapping that goes away.
pub fn quiesce() -> Result<(), DriverError> {
    // SAFETY: the server made its context current before it called into the storage.
    unsafe { sys::cuCtxSynchronize().result() }
}

/// The chunk of zeros behind every uncommitted granule of a device.
#[derive(Debug)]
pub struct ZeroChunk {
    handle: CUmemGenericAllocationHandle,
    device: sys::CUdevice,
    pub granule: u64,
}

impl ZeroChunk {
    pub fn new(stream: CUstream) -> Result<Self, DriverError> {
        // SAFETY: a context is current; the driver writes both out values on success.
        let (device, granule) = unsafe {
            let mut device = MaybeUninit::uninit();
            sys::cuCtxGetDevice(device.as_mut_ptr()).result()?;
            let device = device.assume_init();
            let mut properties: sys::CUmemAllocationProp = core::mem::zeroed();
            properties.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
            properties.location = location(device);
            let mut granule = 0usize;
            sys::cuMemGetAllocationGranularity(
                &mut granule,
                &properties,
                sys::CUmemAllocationGranularity_flags_enum::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
            .result()?;
            (device, granule as u64)
        };
        let chunk = Self {
            handle: allocate(device, granule)?,
            device,
            granule,
        };
        let window = reserve(granule, granule)?;
        chunk.map(window, chunk.handle, Access::Write)?;
        zero(window, granule, stream)?;
        quiesce()?;
        // SAFETY: the fill above completed, and nothing else knows this address.
        unsafe {
            sys::cuMemUnmap(window, granule as usize).result()?;
            sys::cuMemAddressFree(window, granule as usize).result()?;
        }
        Ok(chunk)
    }

    fn map(
        &self,
        address: CUdeviceptr,
        handle: CUmemGenericAllocationHandle,
        access: Access,
    ) -> Result<(), DriverError> {
        let descriptor = sys::CUmemAccessDesc {
            location: location(self.device),
            flags: match access {
                Access::Read => CUmemAccess_flags_enum::CU_MEM_ACCESS_FLAGS_PROT_READ,
                Access::Write => CUmemAccess_flags_enum::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            },
        };
        let size = self.granule as usize;
        // SAFETY: `address` is an unmapped granule of a range this module reserved, and `handle`
        // is a live allocation of one granule.
        unsafe {
            sys::cuMemMap(address, size, 0, handle, 0).result()?;
            sys::cuMemSetAccess(address, size, &descriptor, 1).result()
        }
    }
}

#[derive(Clone, Copy)]
enum Access {
    Read,
    Write,
}

fn reserve(size: u64, granule: u64) -> Result<CUdeviceptr, DriverError> {
    let mut address = 0;
    // SAFETY: `size` is a non-zero multiple of the granule; the driver writes `address`.
    unsafe {
        sys::cuMemAddressReserve(&mut address, size as usize, granule as usize, 0, 0).result()?;
    }
    Ok(address)
}

/// Enqueue a fill of `[address, address + size)` with zeros.
fn zero(address: CUdeviceptr, size: u64, stream: CUstream) -> Result<(), DriverError> {
    // SAFETY: the range is mapped writable, and `stream` is the storage's live stream.
    unsafe { sys::cuMemsetD8Async(address, 0, size as usize, stream).result() }
}

/// One buffer's address range and which of its granules own memory.
#[derive(Debug)]
pub struct ElasticRange {
    base: CUdeviceptr,
    granule: u64,
    committed: Vec<bool>,
}

impl ElasticRange {
    /// Reserve addresses for `size` bytes, all of them reading as zeros.
    pub fn new(size: u64, chunk: &ZeroChunk) -> Result<Self, DriverError> {
        let granules = size.div_ceil(chunk.granule) as usize;
        let mut range = Self {
            base: reserve(granules as u64 * chunk.granule, chunk.granule)?,
            granule: chunk.granule,
            committed: Vec::with_capacity(granules),
        };
        for index in 0..granules {
            if let Err(error) = chunk.map(range.address(index), chunk.handle, Access::Read) {
                range.unmap_all();
                range.free_addresses(granules);
                return Err(error);
            }
            range.committed.push(false);
        }
        Ok(range)
    }

    pub fn base(&self) -> CUdeviceptr {
        self.base
    }

    pub fn granule(&self) -> u64 {
        self.granule
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.committed.len() as u64 * self.granule
    }

    pub fn committed_bytes(&self) -> u64 {
        self.committed.iter().filter(|own| **own).count() as u64 * self.granule
    }

    fn address(&self, index: usize) -> CUdeviceptr {
        self.base + index as u64 * self.granule
    }

    /// Map granule `index`, currently unmapped, to the zeros.
    fn map_zeros(&mut self, index: usize, chunk: &ZeroChunk) -> Result<(), DriverError> {
        self.committed[index] = false;
        chunk.map(self.address(index), chunk.handle, Access::Read)
    }

    /// Give every granule that `bytes` touches memory of its own, with a fill of zeros enqueued
    /// on `stream`; a granule that has some keeps it and its content. On an error the granules
    /// committed so far stay. The context must be idle ([`quiesce`]).
    pub fn commit(
        &mut self,
        bytes: Range<u64>,
        chunk: &ZeroChunk,
        stream: CUstream,
    ) -> Result<(), DriverError> {
        let first = (bytes.start / self.granule) as usize;
        let last = (bytes.end.div_ceil(self.granule) as usize).min(self.committed.len());
        for index in first..last {
            if self.committed[index] {
                continue;
            }
            let address = self.address(index);
            let handle = allocate(chunk.device, self.granule)?;
            // SAFETY: the context is idle, so no launch reads the zero mapping being replaced.
            unsafe { sys::cuMemUnmap(address, self.granule as usize).result()? };
            let mapped = chunk.map(address, handle, Access::Write);
            // SAFETY: the mapping keeps the memory alive; without one this frees it.
            unsafe { sys::cuMemRelease(handle).result()? };
            if let Err(error) = mapped {
                self.map_zeros(index, chunk)?;
                return Err(error);
            }
            self.committed[index] = true;
            zero(address, self.granule, stream)?;
        }
        Ok(())
    }

    /// Return the memory of every granule that lies wholly inside `bytes`; it reads as zeros
    /// afterwards. The context must be idle ([`quiesce`]).
    pub fn decommit(&mut self, bytes: Range<u64>, chunk: &ZeroChunk) -> Result<(), DriverError> {
        let first = bytes.start.div_ceil(self.granule) as usize;
        let last = ((bytes.end / self.granule) as usize).min(self.committed.len());
        for index in first..last {
            if self.committed[index] {
                // SAFETY: the context is idle, so no launch uses the mapping.
                unsafe {
                    sys::cuMemUnmap(self.address(index), self.granule as usize).result()?;
                }
                self.map_zeros(index, chunk)?;
            }
        }
        Ok(())
    }

    fn unmap_all(&self) {
        for index in 0..self.committed.len() {
            // SAFETY: every granule in `committed` is mapped, and the callers made sure that
            // nothing uses the range any more.
            let unmapped =
                unsafe { sys::cuMemUnmap(self.address(index), self.granule as usize).result() };
            if let Err(error) = unmapped {
                eprintln!("CUDA elastic unmap error: {error}");
            }
        }
    }

    fn free_addresses(&self, granules: usize) {
        // SAFETY: the range came from `cuMemAddressReserve` with this size and is unmapped.
        let freed =
            unsafe { sys::cuMemAddressFree(self.base, granules * self.granule as usize).result() };
        if let Err(error) = freed {
            eprintln!("CUDA elastic address free error: {error}");
        }
    }

    /// Return the memory and the addresses.
    pub fn release(self) -> Result<(), DriverError> {
        quiesce()?;
        self.unmap_all();
        self.free_addresses(self.committed.len());
        Ok(())
    }
}
