// SPDX-License-Identifier: Apache-2.0

//! CUDA backend plugin. Compiled to an empty plugin crate without the `cuda` feature, so the
//! workspace builds on machines without CUDA (Mac, the Linux Vulkan box) and the composition root can always list it.
//!
//! Rules: CUDA-specific code lives ONLY here (ARCHITECTURE.md §2). Today that is the device
//! constructor, the device count and the live memory query (`cuMemGetInfo` through cudarc with
//! dynamic loading: a host without the driver builds and runs, and reports zero CUDA devices);
//! later CUDA graph capture/replay for decode and any kernel variant that cannot be expressed in
//! CubeCL (registered into the L1 kernel registries with `PRIORITY_VENDOR`). GPU tests run only as
//! job-runner jobs (job-runner/README.md; `job-runner/jobs/engine-runtime-meminfo.sh` checks the memory
//! query against `nvidia-smi`).

konyok_core::plugin_anchor!();

#[cfg(feature = "cuda")]
mod elastic;

#[cfg(feature = "cuda")]
mod cuda {
    use cudarc::driver::CudaContext;
    use konyok_backend::elastic::ElasticMemory;
    use konyok_backend::{
        BackendCaps, BackendPlugin, BackendRegistry, Device, DeviceKind, DeviceMemory,
    };
    use konyok_core::{Bytes, Error, Plugin, Result, guard, register};
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex, OnceLock};

    /// CUDA devices through CubeCL's CUDA runtime.
    #[derive(Debug)]
    pub struct CudaBackend;

    /// Primary contexts retained for memory queries, one per ordinal. `cuMemGetInfo` needs a
    /// current context; the primary context is the one CubeCL's CUDA runtime uses too, so retaining
    /// it here costs nothing extra once the device computes (before that: the context's own
    /// few hundred MiB, which every CUDA process pays).
    fn context(index: usize) -> Result<Arc<CudaContext>> {
        static CONTEXTS: OnceLock<Mutex<BTreeMap<usize, Arc<CudaContext>>>> = OnceLock::new();
        let map = CONTEXTS.get_or_init(|| Mutex::new(BTreeMap::new()));
        let mut g = map
            .lock()
            .map_err(|_| Error::Internal("cuda context map poisoned".into()))?;
        if let Some(c) = g.get(&index) {
            return Ok(c.clone());
        }
        let count = device_count()?;
        if index >= count {
            return Err(Error::NotFound(format!(
                "cuda:{index}: {count} CUDA device(s) present"
            )));
        }
        let ctx = guard::catch("cuda context", || {
            CudaContext::new(index).map_err(|e| Error::Unsupported(format!("cuda:{index}: {e}")))
        })?;
        g.insert(index, ctx.clone());
        Ok(ctx)
    }

    /// Devices the driver reports; `Unsupported` when there is no driver.
    fn device_count() -> Result<usize> {
        guard::catch("cuda device count", || {
            let n = CudaContext::device_count()
                .map_err(|e| Error::Unsupported(format!("CUDA driver: {e}")))?;
            Ok(usize::try_from(n).unwrap_or(0))
        })
    }

    /// Live `cuMemGetInfo` of device `index`: `(free, total)` in bytes, device-wide (other
    /// processes' allocations, e.g. the llama-swap backbone, are not free).
    pub fn mem_get_info(index: usize) -> Result<(Bytes, Bytes)> {
        let ctx = context(index)?;
        guard::catch("cuMemGetInfo", || {
            let (free, total) = ctx
                .mem_get_info()
                .map_err(|e| Error::Internal(format!("cuda:{index} cuMemGetInfo: {e}")))?;
            Ok((Bytes(free as u64), Bytes(total as u64)))
        })
    }

    impl Plugin for CudaBackend {
        fn id(&self) -> &'static str {
            "cuda"
        }
        fn description(&self) -> &'static str {
            "CUDA via CubeCL (cudarc, dynamic loading); live cuMemGetInfo"
        }
    }

    impl BackendPlugin for CudaBackend {
        fn kind(&self) -> DeviceKind {
            DeviceKind::Cuda
        }
        fn caps(&self) -> BackendCaps {
            BackendCaps {
                kind: DeviceKind::Cuda,
                cubecl_kernels: true,
                f16: true,
                bf16: true,
                unified_memory: false,
                autodiff: false,
            }
        }
        fn device_count(&self) -> usize {
            device_count().unwrap_or(0)
        }
        fn open(&self, index: usize) -> Result<Device> {
            let count = device_count()?;
            if index >= count {
                return Err(Error::NotFound(format!(
                    "cuda:{index}: {count} CUDA device(s) present"
                )));
            }
            konyok_backend::cubecl_environment::stream::set_policy(
                konyok_backend::cubecl_environment::stream::StreamPolicy::Single,
            );
            Ok(Device::cuda(index))
        }
        /// `total`/`free` from `cuMemGetInfo` (device-wide, live). `allocator_reserved` is zero
        /// here: the plugin does not hold the burn device; the memory manager adds what the
        /// registry's opened device reports (`konyok_backend::allocator_reserved`).
        fn memory(&self, index: usize) -> Result<DeviceMemory> {
            let (free, total) = mem_get_info(index)?;
            Ok(DeviceMemory {
                total,
                free,
                allocator_reserved: Bytes::ZERO,
            })
        }
        fn elastic(&self, device: &Device) -> Option<&'static dyn ElasticMemory> {
            super::elastic::on(device)
        }
    }

    register!(BackendRegistry, CudaBackend);
}

#[cfg(feature = "cuda")]
pub use cuda::{CudaBackend, mem_get_info};

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use konyok_backend::BackendRegistry;

    /// Without a GPU (the CI container) the plugin reports zero devices and errors, never panics.
    /// With one (job-runner job), the query is consistent.
    #[test]
    fn count_and_memory_never_panic() {
        let b = BackendRegistry::require("cuda").unwrap();
        let n = b.device_count();
        match b.memory(0) {
            Ok(m) => {
                assert!(n >= 1);
                assert!(m.free <= m.total && m.total.0 > 0);
            }
            Err(e) => {
                assert_eq!(n, 0, "memory failed with a device present: {e}");
                assert!(b.open(0).is_err());
            }
        }
        assert!(b.memory(n + 7).is_err());
    }
}
