//! One page per allocation, in size buckets.

use crate::memory_management::Cleanup;
use crate::{
    memory_management::{
        ErrorGraph, ManagedMemoryHandle, MemoryPoolReport,
        memory_pool::{ExclusiveLayout, ExclusiveMemoryPool, MemoryPool, PageMapping},
    },
    server::IoError,
    storage::ComputeStorage,
};
use alloc::vec::Vec;
use cubecl_environment::backtrace::BackTrace;
use cubecl_ir::MemoryDeviceProperties;

/// The smallest bucket, in bytes.
const MIN_BUCKET_SIZE: u64 = 1024 * 32;
/// How many buckets span the sizes up to the device's largest page, before
/// alignment folds some of them together.
const MAX_BUCKETS: usize = 24;
/// The allocations a page waits through, unused, before it is released.
const BASE_DEALLOC_PERIOD: u64 = 5000;
/// Bytes of page size that add another [`BASE_DEALLOC_PERIOD`] to the wait.
const DEALLOC_SCALE: u64 = 1024 * 1024 * 1024;

/// One page per allocation, in exponentially spaced size buckets: what a
/// device that cannot sub-slice gets, and what a staging or uniform pool
/// wants whatever the device. Nothing is ever outdated here.
///
/// A bucket is addressed by the index a slice's location carries.
pub struct ExclusivePools {
    buckets: Vec<ExclusiveMemoryPool>,
    /// The pool index of the first bucket (konyok patch: the adaptive memory's small pools sit
    /// above its arena's indices).
    base: u8,
}

impl ExclusivePools {
    /// The buckets for a device with `properties`.
    pub fn new(properties: &MemoryDeviceProperties) -> Self {
        Self::with_range(properties, MIN_BUCKET_SIZE, properties.max_page_size, 0)
    }

    /// konyok patch (vendor/cubecl-server/HH-PATCH.md): buckets from `min_size` to `max_size`,
    /// addressed from pool index `base` on.
    pub fn with_range(properties: &MemoryDeviceProperties, min_size: u64, max_size: u64, base: u8) -> Self {
        let buckets = bucket_sizes(min_size, max_size, properties.alignment)
            .into_iter()
            .enumerate()
            .map(|(index, size)| {
                // Larger pages wait longer before going back: they cost more to
                // allocate again.
                let dealloc_period = (BASE_DEALLOC_PERIOD as f64
                    * (1.0 + size as f64 / DEALLOC_SCALE as f64).round())
                    as u64;
                ExclusiveMemoryPool::new(ExclusiveLayout {
                    max_alloc_size: size,
                    alignment: properties.alignment,
                    dealloc_period,
                    pool: base + index as u8,
                })
                .with_fixed_pages()
            })
            .collect();
        Self { buckets, base }
    }

    /// Whether pool index `index` is one of these buckets.
    pub fn owns(&self, index: u8) -> bool {
        index >= self.base && ((index - self.base) as usize) < self.buckets.len()
    }

    /// The largest size a bucket accepts.
    pub fn max_size(&self) -> u64 {
        self.buckets.last().map_or(0, |b| b.max_alloc_size())
    }

    /// The bucket `index` names.
    pub fn pool(&self, index: u8) -> Option<&ExclusiveMemoryPool> {
        self.buckets.get(index.checked_sub(self.base)? as usize)
    }

    /// The bucket `index` names, mutably.
    pub fn pool_mut(&mut self, index: u8) -> Option<&mut ExclusiveMemoryPool> {
        self.buckets.get_mut(index.checked_sub(self.base)? as usize)
    }

    /// Reserve `size` bytes on a page a bucket already holds, else allocate one
    /// on the smallest bucket that accepts the size.
    ///
    /// # Errors
    ///
    /// [`IoError::BufferTooBig`] when no bucket accepts the size, and whatever
    /// the device refused when one does.
    pub fn reserve<Storage: ComputeStorage>(
        &mut self,
        storage: &mut Storage,
        size: u64,
        mapping: PageMapping,
        failures: &mut ErrorGraph,
    ) -> Result<ManagedMemoryHandle, IoError> {
        if STRICT.load(core::sync::atomic::Ordering::Relaxed)
            && let Some(pool) = self.buckets.iter_mut().find(|pool| pool.accept(size))
        {
            // konyok patch: while a capture is prepared, the bucket keeps SPARE_PAGES free
            // pages beyond what each reservation takes: which pages a run takes varies a little
            // with when the host drops its handles, and the recorded run may add none
            let handle = match pool.try_reserve(size, failures) {
                Some(handle) => handle,
                None => pool.alloc(storage, size, mapping, failures)?,
            };
            let spare = spare_pages(pool.max_alloc_size());
            while pool.free_pages() < spare {
                drop(pool.alloc(storage, size, mapping, failures)?);
            }
            return Ok(handle);
        }
        if let Some(handle) = self.try_reserve(size, failures) {
            return Ok(handle);
        }
        match self.buckets.iter_mut().find(|pool| pool.accept(size)) {
            Some(pool) => pool.alloc(storage, size, mapping, failures),
            None => Err(IoError::BufferTooBig {
                size,
                backtrace: BackTrace::capture(),
            }),
        }
    }

    /// Reserve `size` bytes on a page a bucket already holds. `None` when
    /// none has one free.
    ///
    /// konyok patch: while a graph capture is prepared or recorded ([`set_strict`]) only in
    /// the smallest bucket that accepts the size (the one a new page would go to), never on a
    /// free page of a larger bucket: otherwise which pages a run needs depends on what the larger
    /// buckets happen to hold free, and the recorded run (which may allocate nothing) can miss a
    /// page its warmup run found. Outside a capture the upstream rule stays (a larger bucket's
    /// free page serves the request), which keeps eager decode from allocating pages per step.
    pub fn try_reserve(
        &mut self,
        size: u64,
        failures: &mut ErrorGraph,
    ) -> Option<ManagedMemoryHandle> {
        if STRICT.load(core::sync::atomic::Ordering::Relaxed) {
            return self
                .buckets
                .iter_mut()
                .find(|pool| pool.accept(size))
                .and_then(|pool| pool.try_reserve(size, failures));
        }
        self.buckets
            .iter_mut()
            .filter(|pool| pool.accept(size))
            .find_map(|pool| pool.try_reserve(size, failures))
    }

    /// Release what the buckets no longer need.
    pub fn cleanup<Storage: ComputeStorage>(
        &mut self,
        storage: &mut Storage,
        alloc_nr: u64,
        cleanup: Cleanup,
        failures: &mut ErrorGraph,
    ) {
        for pool in self.buckets.iter_mut() {
            pool.cleanup(storage, alloc_nr, cleanup, failures);
        }
    }

    /// A report per bucket, smallest first.
    pub fn report(&self) -> Vec<MemoryPoolReport> {
        self.buckets
            .iter()
            .map(ExclusiveMemoryPool::report)
            .collect()
    }
}

impl core::fmt::Display for ExclusivePools {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for pool in self.buckets.iter() {
            write!(f, "{pool}")?;
        }
        Ok(())
    }
}

/// Exponentially spaced bucket sizes from [`MIN_BUCKET_SIZE`] to `max_size`,
/// aligned, the ones alignment folded together counted once.
fn bucket_sizes(min_size: u64, max_size: u64, alignment: u64) -> Vec<u64> {
    let log_min = (min_size as f64).ln();
    let log_range = (max_size as f64).ln() - log_min;

    let mut sizes: Vec<u64> = (0..MAX_BUCKETS)
        .map(|index| {
            let position = index as f64 / (MAX_BUCKETS - 1) as f64;
            let size = (log_min + log_range * position).exp() as u64;
            size.next_multiple_of(alignment)
        })
        .collect();
    sizes.dedup();
    sizes
}

/// Free pages a size bucket keeps while a capture is prepared (konyok patch).
const SPARE_PAGES: usize = 2;
/// Spare room per small bucket, in bytes (konyok patch).
const SPARE_BYTES: u64 = 32 * 1024;
/// Most spare pages of one bucket (konyok patch).
const SPARE_PAGES_MAX: u64 = 64;

/// The free pages a bucket of `page` bytes keeps while a capture is prepared (konyok patch):
/// a byte budget of [`SPARE_BYTES`], clamped to [`SPARE_PAGES`]..=[`SPARE_PAGES_MAX`] pages,
/// because two spare pages are too few where a decode step churns many short-lived outputs
/// (gemma4 Q8_0's MoE GLU temporaries left the recorded run 1–2 pages of the 512 B bucket short).
fn spare_pages(page: u64) -> usize {
    (SPARE_BYTES / page.max(1)).clamp(SPARE_PAGES as u64, SPARE_PAGES_MAX) as usize
}

static STRICT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// konyok patch: whether the reservations that follow are made while a graph capture is
/// prepared or recorded (see [`ExclusivePools::try_reserve`]). Set by every reservation on the
/// device thread making it (process-wide: another device's reservations in between only reserve
/// strictly a little more often).
pub(crate) fn set_strict(strict: bool) {
    STRICT.store(strict, core::sync::atomic::Ordering::Relaxed);
}
