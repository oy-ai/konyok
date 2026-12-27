//! Raw Metal objects behind wgpu ones (konyok patch, `HH-PATCH.md`): buffers allocated natively
//! and handed to wgpu, and residency sets that keep a buffer set resident for every command
//! buffer a queue runs.

use crate::hooks::NativeBuffer;
use core::ptr::NonNull;
use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::{available, sel};
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor,
    MTLResourceOptions,
};
use wgpu::hal::api::Metal;

/// Allocate `desc` as a native buffer with wgpu-hal's options and wrap it into wgpu. `None` when
/// the device is not Metal or Metal refused; the caller then lets wgpu allocate.
pub fn create_buffer(
    device: &wgpu::Device,
    desc: &wgpu::BufferDescriptor<'_>,
) -> Option<(wgpu::Buffer, NativeBuffer)> {
    // SAFETY: the hal device outlives this call; the buffer is handed to wgpu right away.
    unsafe {
        let hal = device.as_hal::<Metal>()?;
        let map_read = desc.usage.contains(wgpu::BufferUsages::MAP_READ);
        let map_write = desc.usage.contains(wgpu::BufferUsages::MAP_WRITE);
        let mut options = if map_read || map_write {
            MTLResourceOptions::StorageModeShared
        } else {
            MTLResourceOptions::StorageModePrivate
        };
        if map_write {
            options |= MTLResourceOptions::CPUCacheModeWriteCombined;
        }
        let raw = hal
            .raw_device()
            .newBufferWithLength_options(desc.size as usize, options)?;
        let ptr = NativeBuffer(NonNull::from(&*raw).cast());
        let hal_buffer = wgpu::hal::metal::Device::buffer_from_raw(raw, desc.size);
        drop(hal);
        let buffer = device.create_buffer_from_hal::<Metal>(hal_buffer, desc);
        Some((buffer, ptr))
    }
}

/// A residency set attached to a wgpu queue: the buffers pinned into it stay resident for every
/// command buffer the queue runs (wgpu's and the native encoder's alike), so the driver does not
/// make them resident again per command buffer. Residency is requested once per [`Self::pin`],
/// never per launch. Dropping it detaches the set from the queue and ends its residency.
#[derive(Debug)]
pub struct Residency {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    requests: u64,
}

// SAFETY: residency sets and command queues are thread-safe Metal objects.
unsafe impl Send for Residency {}
unsafe impl Sync for Residency {}

impl Residency {
    /// An empty residency set on `queue`. `None` when the device is not Metal or has no
    /// residency sets (probed at runtime: macOS 15 and a device that answers
    /// `newResidencySetWithDescriptor:error:`).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !available!(macos = 15.0, ios = 18.0, tvos = 18.0, visionos = 2.0) {
            return None;
        }
        // SAFETY: the raw device and queue are retained; wgpu keeps using them from its side.
        type Device = Retained<ProtocolObject<dyn MTLDevice>>;
        type Queue = Retained<ProtocolObject<dyn MTLCommandQueue>>;
        let (raw_device, queue): (Device, Queue) = unsafe {
            let device = device.as_hal::<Metal>()?;
            let queue = queue.as_hal::<Metal>()?;
            (device.raw_device().clone(), Retained::from(queue.as_raw()))
        };
        if !raw_device.respondsToSelector(sel!(newResidencySetWithDescriptor:error:)) {
            return None;
        }
        let set = raw_device
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .ok()?;
        queue.addResidencySet(&set);
        Some(Self {
            set,
            queue,
            requests: 0,
        })
    }

    /// Add `buffers` to the set, commit it and request its residency once. Every buffer must be
    /// a live native buffer of this queue's device ([`create_buffer`] or the native encoder) and
    /// stay alive while the set holds it.
    pub fn pin(&mut self, buffers: impl IntoIterator<Item = NativeBuffer>) {
        for buffer in buffers {
            // SAFETY: the caller hands live native buffers of this device (see above).
            let raw = unsafe { buffer.0.cast::<ProtocolObject<dyn MTLBuffer>>().as_ref() };
            self.set.addAllocation(ProtocolObject::from_ref(raw));
        }
        self.set.commit();
        self.set.requestResidency();
        self.requests += 1;
    }

    /// Residency requests issued so far: one per [`Self::pin`].
    pub fn requests(&self) -> u64 {
        self.requests
    }

    /// Allocations the set holds.
    pub fn allocations(&self) -> usize {
        self.set.allocationCount()
    }

    /// Bytes of the allocations the set holds.
    pub fn allocated_bytes(&self) -> u64 {
        self.set.allocatedSize()
    }
}

impl Drop for Residency {
    fn drop(&mut self) {
        self.queue.removeResidencySet(&self.set);
        self.set.endResidency();
    }
}
