// SPDX-License-Identifier: Apache-2.0

//! Task W1-01 (H): Metal buffer ranges (`ds:metal/mtl.rs:24–83`, `raw_id` from q).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLComputePipelineState, MTLSharedEvent};

pub type RawBuf = ProtocolObject<dyn MTLBuffer>;
pub type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
pub type SharedEvent = Retained<ProtocolObject<dyn MTLSharedEvent>>;

/// A byte range of a Metal buffer.
#[derive(Clone)]
pub struct Buf {
    pub raw: Retained<RawBuf>,
    pub off: usize,
    pub len: usize,
    /// Read-only for every kernel (weights): never a hazard.
    pub ro: bool,
}

impl std::fmt::Debug for Buf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Buf(+{} {}B)", self.off, self.len)
    }
}

impl Buf {
    /// The sub-range `[off, off + len)` of this range.
    pub fn at(&self, off: usize, len: usize) -> Buf {
        assert!(
            off.checked_add(len).is_some_and(|e| e <= self.len),
            "Buf::at {off}+{len} > {}",
            self.len
        );
        Buf {
            raw: self.raw.clone(),
            off: self.off + off,
            len,
            ro: self.ro,
        }
    }
    /// Identity of the underlying allocation.
    pub fn raw_id(&self) -> usize {
        Retained::as_ptr(&self.raw) as *const u8 as usize
    }
    /// Host pointer of the range (shared storage only).
    pub fn ptr(&self) -> *mut u8 {
        // SAFETY: contents() of a shared buffer is a valid host mapping of its whole length.
        unsafe { (self.raw.contents().as_ptr() as *mut u8).add(self.off) }
    }
    pub fn read_f32(&self, n: usize) -> Vec<f32> {
        let n = n.min(self.len / 4);
        let mut v = vec![0f32; n];
        // SAFETY: shared buffer, `n * 4 <= len`, the GPU has finished (callers wait first).
        unsafe { std::ptr::copy_nonoverlapping(self.ptr() as *const f32, v.as_mut_ptr(), n) };
        v
    }
    pub fn read_i32(&self, n: usize) -> Vec<i32> {
        let n = n.min(self.len / 4);
        let mut v = vec![0i32; n];
        // SAFETY: as read_f32.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr() as *const i32, v.as_mut_ptr(), n) };
        v
    }
    pub fn write<T: Copy>(&self, v: &[T]) {
        let bytes = std::mem::size_of_val(v);
        assert!(bytes <= self.len, "Buf::write {bytes} > {}", self.len);
        // SAFETY: shared buffer, bounds checked; the GPU does not read it until the next commit.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, self.ptr(), bytes) };
    }
}
