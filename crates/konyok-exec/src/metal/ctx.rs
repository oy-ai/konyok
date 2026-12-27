// SPDX-License-Identifier: Apache-2.0

//! Task W1-02 (H): the Metal device, queue, library and pipelines (`ds:metal/mtl.rs:85–271`;
//! `tensor_ops_on` and `tops` from q).

use super::buf::{Buf, Pso, RawBuf, SharedEvent};
use konyok_core::{Error, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCommandQueue, MTLCompileOptions, MTLComputePipelineDescriptor, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLFunction, MTLLibrary, MTLPipelineOption, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

pub struct Ctx {
    pub dev: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Metal 4 tensor-op kernels (M5+); false: the Metal 3 `simdgroup_matrix` path.
    pub tops: bool,
    lib: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
    /// Named libraries besides the main one ([`Ctx::set_library`]: one per MSL flavor of a plan).
    more: Vec<(String, Retained<ProtocolObject<dyn MTLLibrary>>)>,
    psos: HashMap<String, Pso>,
}

impl std::fmt::Debug for Ctx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Ctx({} pipelines)", self.psos.len())
    }
}

/// Whether this executor's prefill GEMMs and attention run on Metal 4 tensor ops
/// (`mpp::tensor_ops::matmul2d`: Apple10 + Metal4, i.e. M5 / A19 or later) or on the Metal 3 path
/// (`simdgroup_matrix` 8x8 GEMMs, MoE id GEMM and flash attention: M1-M4). `CUBECL_METAL_TENSOR_OPS=0`
/// (the switch the cube kernels follow) forces the Metal 3 path on an M5.
fn tensor_ops_on(dev: &ProtocolObject<dyn MTLDevice>) -> bool {
    use objc2_metal::MTLGPUFamily;
    let off = std::env::var("CUBECL_METAL_TENSOR_OPS")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    let hw = dev.supportsFamily(MTLGPUFamily::Apple10) && dev.supportsFamily(MTLGPUFamily::Metal4);
    hw && !off
}

/// [`tensor_ops_on`] of the system default device (false without one): what a [`Ctx`] made now
/// would set as `tops` (`PlanModel::load` plans for it, FIX-plan-tops).
pub(crate) fn tensor_ops_available() -> bool {
    MTLCreateSystemDefaultDevice().is_some_and(|d| tensor_ops_on(&d))
}

impl Ctx {
    pub fn new() -> Result<Ctx> {
        let dev = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| Error::Unsupported("no Metal device".into()))?;
        let tops = tensor_ops_on(&dev);
        if !tops {
            eprintln!(
                "q4x-metal: Metal 3 path (simdgroup_matrix GEMMs and attention; no Metal 4 tensor ops on this GPU or CUBECL_METAL_TENSOR_OPS=0)"
            );
        }
        let queue = dev
            .newCommandQueue()
            .ok_or_else(|| Error::Internal("no Metal queue".into()))?;
        Ok(Ctx {
            dev,
            queue,
            lib: None,
            more: Vec::new(),
            psos: HashMap::new(),
            tops,
        })
    }

    pub fn max_buffer(&self) -> usize {
        self.dev.maxBufferLength()
    }

    /// Compiles the one library every pipeline comes from.
    pub fn compile(&mut self, src: &str) -> Result<()> {
        let path = std::path::Path::new("/tmp/ds41-metal-src.metal");
        let lib = self.library(src, path, "deepseek41 MSL")?;
        self.lib = Some(lib);
        self.psos.clear();
        Ok(())
    }

    /// Compiles library `name` (replacing an earlier one of that name; the cached pipelines are
    /// dropped): [`Ctx::pso`] finds its kernels after the main library's. A plan's kernels come
    /// from one library per MSL flavor, compiled again when a plan adds formats.
    pub fn set_library(&mut self, name: &str, src: &str) -> Result<()> {
        let path = std::env::temp_dir().join(format!("konyok-plan-{name}.metal"));
        let lib = self.library(src, &path, &format!("MSL library {name}"))?;
        self.more.retain(|m| m.0 != name);
        self.more.push((name.to_owned(), lib));
        self.psos.clear();
        Ok(())
    }

    /// Compiles `src`; on a compile error the source is left at `path` for a look.
    fn library(
        &self,
        src: &str,
        path: &std::path::Path,
        what: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
        let options = MTLCompileOptions::new();
        self.dev
            .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&options))
            .map_err(|e| {
                let _ = std::fs::write(path, src);
                let msg = format!("{e:?}");
                Error::Internal(format!(
                    "{what} did not compile (source in {}): {}",
                    path.display(),
                    &msg[..msg.len().min(6000)]
                ))
            })
    }

    /// The GPU's name.
    pub fn gpu(&self) -> String {
        self.dev.name().to_string()
    }

    /// The pipeline of kernel `entry` (compiled once, cached): the `#[cube]` kernel registered under
    /// that name ([`super::cube`]), else the main library's or a named library's.
    pub fn pso(&mut self, entry: &str) -> Result<Pso> {
        if let Some(p) = self.psos.get(entry) {
            return Ok(p.clone());
        }
        if let Some(cube) = super::cube::source(entry)? {
            return self.own(entry, &cube.function, &cube.text);
        }
        if self.lib.is_none() && self.more.is_empty() {
            return Err(Error::Internal("no library".into()));
        }
        let name = NSString::from_str(entry);
        let f = self
            .lib
            .iter()
            .chain(self.more.iter().map(|m| &m.1))
            .find_map(|l| l.newFunctionWithName(&name))
            .ok_or_else(|| Error::Internal(format!("no kernel {entry}")))?;
        self.pipeline(entry, &f)
    }

    /// The pipeline of kernel `entry` of its own library `src` (compiled once, cached by entry).
    pub fn pso_src(&mut self, entry: &str, src: &str) -> Result<Pso> {
        if let Some(p) = self.psos.get(entry) {
            return Ok(p.clone());
        }
        self.own(entry, entry, src)
    }

    /// The pipeline of `function` of its own library `src`, cached as `entry`.
    fn own(&mut self, entry: &str, function: &str, src: &str) -> Result<Pso> {
        let path = format!("/tmp/ds41-metal-{entry}.metal");
        let lib = self.library(src, std::path::Path::new(&path), entry)?;
        let f = lib
            .newFunctionWithName(&NSString::from_str(function))
            .ok_or_else(|| Error::Internal(format!("no kernel {function}")))?;
        self.pipeline(entry, &f)
    }

    /// The pipeline of function `f`, cached as `entry`.
    fn pipeline(&mut self, entry: &str, f: &ProtocolObject<dyn MTLFunction>) -> Result<Pso> {
        let d = MTLComputePipelineDescriptor::new();
        d.setComputeFunction(Some(f));
        let p = self
            .dev
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &d,
                MTLPipelineOption::empty(),
                None,
            )
            .map_err(|e| Error::Internal(format!("pipeline {entry}: {e:?}")))?;
        self.psos.insert(entry.to_string(), p.clone());
        Ok(p)
    }

    /// A shared (host-visible) buffer of `len` bytes, zeroed.
    pub fn shared(&self, len: usize) -> Result<Buf> {
        let len = len.max(16);
        let raw = self
            .dev
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Internal(format!("Metal refused a {len}-byte buffer")))?;
        Ok(Buf {
            raw,
            off: 0,
            len,
            ro: false,
        })
    }

    /// A private (device-only) buffer of `len` bytes.
    pub fn private(&self, len: usize) -> Result<Buf> {
        let len = len.max(16);
        let raw = self
            .dev
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModePrivate)
            .ok_or_else(|| Error::Internal(format!("Metal refused a {len}-byte buffer")))?;
        Ok(Buf {
            raw,
            off: 0,
            len,
            ro: false,
        })
    }

    /// Wraps `len` bytes of host memory at `ptr` (page-aligned, length a page multiple) without a
    /// copy. The memory must outlive the buffer (the GGUF mmaps live as long as the model).
    pub fn no_copy(&self, ptr: *const u8, len: usize) -> Result<Buf> {
        let p =
            NonNull::new(ptr as *mut c_void).ok_or_else(|| Error::Internal("null mmap".into()))?;
        // SAFETY: page-aligned range of a live read-only mmap; no deallocator (the mmap owns it).
        let raw = unsafe {
            self.dev
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    p,
                    len,
                    no_copy_options(),
                    None,
                )
        }
        .ok_or_else(|| Error::Internal(format!("Metal refused a no-copy buffer of {len} bytes")))?;
        Ok(Buf {
            raw,
            off: 0,
            len,
            ro: true,
        })
    }
}

/// Weights are read-only for every kernel: untracked (no driver hazard tracking per command
/// buffer) unless `KONYOK_DS41_TRACK_WEIGHTS=1`.
fn no_copy_options() -> MTLResourceOptions {
    if std::env::var("KONYOK_DS41_TRACK_WEIGHTS").is_ok_and(|v| v != "0") {
        MTLResourceOptions::StorageModeShared
    } else {
        MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
    }
}

impl Ctx {
    /// A shared event (GPU<->host synchronisation inside the token pipeline).
    pub fn event(&self) -> Result<SharedEvent> {
        self.dev
            .newSharedEvent()
            .ok_or_else(|| Error::Internal("no Metal shared event".into()))
    }

    /// Every pipeline of the compiled libraries (the main one, the named ones) and every `#[cube]`
    /// kernel, built now (kernel preload): no pipeline is compiled on the first token. Returns how
    /// many.
    pub fn prewarm(&mut self) -> Result<usize> {
        if self.lib.is_none() && self.more.is_empty() {
            return Err(Error::Internal("no library".into()));
        }
        let mut names: Vec<String> = self
            .lib
            .iter()
            .chain(self.more.iter().map(|named| &named.1))
            .flat_map(|library| {
                library
                    .functionNames()
                    .iter()
                    .map(|name| name.to_string())
                    .collect::<Vec<_>>()
            })
            .collect();
        names.extend(
            super::cube::CubeEntryRegistry::ids()
                .into_iter()
                .map(str::to_string),
        );
        for n in &names {
            self.pso(n)?;
        }
        Ok(names.len())
    }

    /// One residency set holding `bufs`, committed, made resident and attached to the queue: the
    /// driver no longer walks the (hundreds of GB of) weight allocations per command buffer.
    pub fn residency(
        &self,
        bufs: &[&RawBuf],
    ) -> Result<Retained<ProtocolObject<dyn MTLResidencySet>>> {
        let descriptor = MTLResidencySetDescriptor::new();
        descriptor.setLabel(Some(&NSString::from_str("konyok-plan")));
        let set = self
            .dev
            .newResidencySetWithDescriptor_error(&descriptor)
            .map_err(|e| Error::Internal(format!("residency set: {e:?}")))?;
        for b in bufs {
            set.addAllocation(ProtocolObject::from_ref(*b));
        }
        set.commit();
        set.requestResidency();
        self.queue.addResidencySet(&set);
        Ok(set)
    }
}

/// The allocations of a device kept resident in one set ([`Ctx::residency`]) that follows them.
#[derive(Default)]
pub struct Residency {
    set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    /// The allocations, by identity.
    held: HashMap<usize, Retained<RawBuf>>,
}

impl std::fmt::Debug for Residency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Residency({} allocations)", self.held.len())
    }
}

impl Residency {
    /// The allocation behind `buf` joins (once); resident from the next [`Residency::commit`].
    pub fn add(&mut self, buf: &Buf) {
        let raw = buf.raw.clone();
        if self.held.insert(buf.raw_id(), raw).is_none()
            && let Some(set) = &self.set
        {
            set.addAllocation(ProtocolObject::from_ref(&*buf.raw));
        }
    }

    /// The allocation behind `buf` leaves.
    pub fn remove(&mut self, buf: &Buf) {
        if let Some(raw) = self.held.remove(&buf.raw_id())
            && let Some(set) = &self.set
        {
            set.removeAllocation(ProtocolObject::from_ref(&*raw));
        }
    }

    /// Commits what joined and left, and requests residency ([`Ctx::residency`] on first use).
    pub fn commit(&mut self, ctx: &Ctx) -> Result<()> {
        match &self.set {
            Some(set) => {
                set.commit();
                set.requestResidency();
            }
            None => {
                let raw: Vec<&RawBuf> = self.held.values().map(|b| &**b).collect();
                self.set = Some(ctx.residency(&raw)?);
            }
        }
        Ok(())
    }
}
