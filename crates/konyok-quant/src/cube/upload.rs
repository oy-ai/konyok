// SPDX-License-Identifier: Apache-2.0

//! The host side of a weight upload: a buffer that goes back to the system when it is dropped.
//!
//! macOS's `malloc` keeps large freed blocks resident for the process: a model load that copies
//! every tensor through heap buffers leaves gigabytes behind.

use burn::tensor::{AllocationProperty, Bytes};
use memmap2::MmapMut;

/// `host` followed by zeros up to `len` bytes, in an anonymous mapping of its own; on the heap when
/// the system gives none.
///
/// # Panics
///
/// When `len` is less than `host.len()`.
pub fn padded(host: &[u8], len: usize) -> Bytes {
    if let Ok(mut pages) = MmapMut::map_anon(len) {
        pages[..host.len()].copy_from_slice(host);
        return Bytes::from_shared(bytes::Bytes::from_owner(pages), AllocationProperty::Other);
    }
    let mut heap = vec![0; len];
    heap[..host.len()].copy_from_slice(host);
    Bytes::from_bytes_vec(heap)
}
