use super::elastic::{ElasticRange, ZeroChunk, quiesce};
use crate::compute::uninit_vec;
use cubecl_core::server::IoError;
use cubecl_environment::backtrace::BackTrace;
use cubecl_server::config::memory::CudaAllocator;
use cubecl_server::storage::{ComputeStorage, StorageHandle, StorageId, StorageUtilization};
use cudarc::driver::DriverError;
use std::{collections::HashMap, ops::Range};

/// Records the actual allocation path, which may differ from the configured
/// [`CudaAllocator`] when asynchronous allocation falls back to synchronous.
#[derive(Debug, Clone, Copy)]
enum AllocationKind {
    Async,
    Sync,
    /// An address range of `GpuStorage::elastic`, which returns it (konyok patch).
    Elastic,
    /// A zero-size buffer has no backing allocation.
    Empty,
}

/// Buffer storage for NVIDIA GPUs.
///
/// This struct manages memory resources for CUDA kernels, allowing them to be used as bindings
/// for launching kernels.
pub struct GpuStorage {
    memory: HashMap<StorageId, (cudarc::driver::sys::CUdeviceptr, AllocationKind, u64)>,
    deallocations: Vec<StorageId>,
    /// The bytes `memory` holds.
    allocated: u64,
    ptr_bindings: PtrBindings,
    stream: cudarc::driver::sys::CUstream,
    mem_alignment: usize,
    allocator: CudaAllocator,
    /// konyok patch: the allocations whose memory is committed range by range.
    elastic: HashMap<StorageId, ElasticRange>,
    /// What an uncommitted granule reads, made with the first elastic allocation.
    zeros: Option<ZeroChunk>,
    /// Whether the next allocation is elastic.
    elastic_next: bool,
}

/// A GPU memory resource allocated for CUDA using [`GpuStorage`].
#[derive(Debug)]
pub struct GpuResource {
    /// The GPU memory pointer.
    pub ptr: u64,
    /// The CUDA binding pointer.
    pub binding: *mut std::ffi::c_void,
    /// The size of the resource.
    pub size: u64,
}

impl GpuResource {
    /// Creates a new [`GpuResource`].
    pub fn new(ptr: u64, binding: *mut std::ffi::c_void, size: u64) -> Self {
        Self { ptr, binding, size }
    }
}

impl GpuStorage {
    /// Creates storage using the selected allocator and CUDA stream.
    ///
    /// # Arguments
    ///
    /// * `mem_alignment` - The memory alignment requirement in bytes.
    /// * `stream` - The stream used for asynchronous allocation and deallocation.
    /// * `allocator` - How CUDA obtains backing memory for `CubeCL`'s pools.
    pub fn new(
        mem_alignment: usize,
        stream: cudarc::driver::sys::CUstream,
        allocator: CudaAllocator,
    ) -> Self {
        Self {
            memory: HashMap::new(),
            deallocations: Vec::new(),
            allocated: 0,
            ptr_bindings: PtrBindings::new(),
            mem_alignment,
            stream,
            allocator,
            elastic: HashMap::new(),
            zeros: None,
            elastic_next: false,
        }
    }

    /// konyok patch: make the next allocation elastic (or no longer, when `false`).
    pub fn elastic_next(&mut self, elastic: bool) {
        self.elastic_next = elastic;
    }

    /// The elastic allocation `id`, `None` for an ordinary one.
    pub fn elastic(&self, id: StorageId) -> Option<&ElasticRange> {
        self.elastic.get(&id)
    }

    /// Address space of the elastic allocations that has no memory behind it.
    pub fn uncommitted(&self) -> u64 {
        self.elastic
            .values()
            .map(|range| range.reserved_bytes() - range.committed_bytes())
            .sum()
    }

    /// Commit (or return, when `keep` is `false`) byte ranges of elastic allocations. An
    /// ordinary allocation always has all its memory, so there is nothing to do for it.
    ///
    /// Waits for the whole context first and for the zero fills after.
    pub fn resize_elastic(
        &mut self,
        ranges: Vec<(StorageId, Range<u64>)>,
        keep: bool,
    ) -> Result<(), IoError> {
        let Some(zeros) = self.zeros.as_ref() else {
            return Ok(());
        };
        let failed = |error| allocation_error(error, zeros.granule);
        quiesce().map_err(failed)?;
        let mut resized = Ok(());
        for (id, bytes) in ranges {
            let Some(range) = self.elastic.get_mut(&id) else {
                continue;
            };
            let before = range.committed_bytes();
            resized = if keep {
                range.commit(bytes, zeros, self.stream)
            } else {
                range.decommit(bytes, zeros)
            };
            self.allocated = self.allocated + range.committed_bytes() - before;
            if resized.is_err() {
                break;
            }
        }
        resized.and(quiesce()).map_err(failed)
    }

    fn alloc_elastic(&mut self, id: StorageId, size: u64) -> Result<StorageHandle, IoError> {
        let zeros = match self.zeros.take() {
            Some(zeros) => zeros,
            None => {
                let zeros =
                    ZeroChunk::new(self.stream).map_err(|error| allocation_error(error, size))?;
                self.allocated += zeros.granule;
                zeros
            }
        };
        let range = ElasticRange::new(size, &zeros);
        self.zeros = Some(zeros);
        let range = range.map_err(|error| allocation_error(error, size))?;
        self.memory
            .insert(id, (range.base(), AllocationKind::Elastic, 0));
        self.elastic.insert(id, range);
        Ok(StorageHandle::new(
            id,
            StorageUtilization { offset: 0, size },
        ))
    }

    /// Deallocates buffers marked for deallocation.
    ///
    /// This method processes all pending deallocations by freeing the associated GPU memory.
    fn perform_deallocations(&mut self) {
        for id in &self.deallocations {
            if let Some(range) = self.elastic.remove(id) {
                self.allocated -= range.committed_bytes();
                if let Err(e) = range.release() {
                    eprintln!("CUDA elastic free error: {}", e);
                }
            }
        }
        self.deallocations
            .drain(..)
            .filter_map(|id| self.memory.remove(&id))
            // SAFETY: Nonempty pointers are owned by this storage and have not
            // been freed. Empty entries make no driver call.
            .for_each(|(ptr, kind, size)| unsafe {
                self.allocated -= size;
                let result = match kind {
                    AllocationKind::Empty | AllocationKind::Elastic => Ok(()),
                    AllocationKind::Sync => cudarc::driver::result::free_sync(ptr),
                    AllocationKind::Async => cudarc::driver::result::free_async(ptr, self.stream),
                };
                if let Err(e) = result {
                    eprintln!("CUDA free error: {}", e);
                }
            });
    }
}

/// The [`IoError`] of a refused device allocation of `size` bytes.
fn allocation_error(error: DriverError, size: u64) -> IoError {
    match error {
        // Not `BufferTooBig`: that variant means the allocation can
        // never fit, and `Command::reserve` skips its reclaim-and-retry
        // when it sees it. A full device is a moment, not a verdict.
        DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY) => {
            IoError::OutOfMemory {
                size,
                backtrace: BackTrace::capture(),
            }
        }
        other => IoError::Unknown {
            description: format!("CUDA allocation error: {other}"),
            backtrace: BackTrace::capture(),
        },
    }
}

// SAFETY: `GpuResource` contains CUDA device pointers that are safe to send between
// threads as long as proper stream synchronization is maintained by the caller.
unsafe impl Send for GpuResource {}
// SAFETY: `GpuStorage` is only accessed from one thread at a time via the `DeviceHandle`,
// which serializes all server access. The raw CUDA pointers it contains are never shared
// across threads without synchronization.
unsafe impl Send for GpuStorage {}

impl core::fmt::Debug for GpuStorage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuStorage").finish()
    }
}

/// Manages active CUDA buffer bindings in a ring buffer.
///
/// This ensures that pointers remain valid during kernel execution, preventing use-after-free errors.
struct PtrBindings {
    slots: Vec<cudarc::driver::sys::CUdeviceptr>,
    cursor: usize,
}

impl PtrBindings {
    /// Creates a new [`PtrBindings`] instance with a fixed-size ring buffer.
    fn new() -> Self {
        Self {
            // SAFETY: `CUdeviceptr` is a `u64`, valid for any bit pattern. All slots are
            // written via `register()` before being read, so uninitialized values are never observed.
            slots: unsafe { uninit_vec(crate::device::CUDA_MAX_BINDINGS as usize) },
            cursor: 0,
        }
    }

    /// Registers a new pointer in the ring buffer.
    ///
    /// # Arguments
    ///
    /// * `ptr` - The CUDA device pointer to register.
    ///
    /// # Returns
    ///
    /// A reference to the registered pointer.
    fn register(&mut self, ptr: u64) -> &u64 {
        self.slots[self.cursor] = ptr;
        let ptr_ref = self.slots.get(self.cursor).unwrap();

        self.cursor += 1;

        // Reset the cursor when the ring buffer is full.
        if self.cursor >= self.slots.len() {
            self.cursor = 0;
        }

        ptr_ref
    }
}

impl ComputeStorage for GpuStorage {
    type Resource = GpuResource;

    fn alignment(&self) -> usize {
        self.mem_alignment
    }

    fn get(&mut self, handle: &StorageHandle) -> Result<Self::Resource, IoError> {
        let (ptr, _, _) =
            self.memory
                .get(&handle.id)
                .ok_or_else(|| IoError::StorageHandleNotFound {
                    reason: format!("{} in the CUDA gpu storage", handle.id).into(),
                    backtrace: BackTrace::capture(),
                })?;

        let offset = handle.offset();
        let size = handle.size();
        let ptr = self.ptr_bindings.register(ptr + offset);

        Ok(GpuResource::new(
            *ptr,
            ptr as *const cudarc::driver::sys::CUdeviceptr as *mut std::ffi::c_void,
            size,
        ))
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip(self, size))
    )]
    fn alloc(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        let id = StorageId::new();
        if size > 0 && std::mem::take(&mut self.elastic_next) {
            return self.alloc_elastic(id, size);
        }
        // CubeCL pools these allocations itself. Sync avoids CUDA's additional
        // pool; async preserves stream ordering and the existing sync fallback.
        let allocation = if size == 0 {
            // cuMemAlloc rejects zero bytes. Empty buffers still need a storage
            // entry for binding resolution, but no CUDA allocation or free.
            Ok((0, AllocationKind::Empty))
        } else {
            // SAFETY: The context and stream are valid. Successful allocations
            // remain owned by `self.memory` and are freed by their actual kind.
            unsafe {
                match self.allocator {
                    CudaAllocator::Sync => cudarc::driver::result::malloc_sync(size as usize)
                        .map(|ptr| (ptr, AllocationKind::Sync)),
                    CudaAllocator::Async => {
                        cudarc::driver::result::malloc_async(self.stream, size as usize)
                            .map(|ptr| (ptr, AllocationKind::Async))
                            .or_else(|_| {
                                cudarc::driver::result::malloc_sync(size as usize)
                                    .map(|ptr| (ptr, AllocationKind::Sync))
                            })
                    }
                }
            }
        };
        let (ptr, kind) = allocation.map_err(|error| allocation_error(error, size))?;

        self.memory.insert(id, (ptr, kind, size));
        self.allocated += size;
        // konyok patch (R03-pool): `KONYOK_POOL_TRACE=1` prints the storage every 200 allocations
        // (driver bytes held, live buffers, frees still queued for the next flush).
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("KONYOK_POOL_TRACE").is_some()) {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n % 200 == 0 {
                std::eprintln!(
                    "POOLTRACE storage alloc #{n}: {size} B {kind:?}; allocated {:.1} MiB in {} buffers, {} deallocations pending",
                    self.allocated as f64 / 1048576.0,
                    self.memory.len(),
                    self.deallocations.len()
                );
            }
        }
        Ok(StorageHandle::new(
            id,
            StorageUtilization { offset: 0, size },
        ))
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip(self)))]
    fn dealloc(&mut self, id: StorageId) {
        self.deallocations.push(id);
    }

    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip(self)))]
    fn flush(&mut self) {
        self.perform_deallocations();
    }

    fn bytes_allocated(&self) -> u64 {
        self.allocated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_size_allocations() {
        let context = cudarc::driver::CudaContext::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        for allocator in [CudaAllocator::Sync, CudaAllocator::Async] {
            let mut storage = GpuStorage::new(512, stream.cu_stream(), allocator);
            for size in [0, 16] {
                let handle = storage.alloc(size).unwrap();
                let resource = storage.get(&handle).unwrap();
                assert_eq!(handle.size(), size);
                assert_eq!(resource.size, size);
                assert_eq!(resource.ptr == 0, size == 0);
                assert_eq!(storage.bytes_allocated(), size);

                storage.dealloc(handle.id);
                storage.flush();
                stream.synchronize().unwrap();
                assert_eq!(storage.bytes_allocated(), 0);
            }
        }
    }
}
