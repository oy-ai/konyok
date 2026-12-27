// SPDX-License-Identifier: Apache-2.0

//! [`SharedBytes`]: a cheap, cloneable, sliceable view of immutable bytes (an mmapped weight file,
//! a `Vec<u8>`, ...). Loaders hand tensors out as `SharedBytes` so weights are never copied until a
//! backend uploads or converts them.

use crate::{Error, Result};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// Owner of the underlying bytes. Implemented for `Vec<u8>`, `Box<[u8]>` and, in `konyok-loader`, for
/// memory maps.
pub type ByteOwner = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// An immutable byte range inside a shared owner.
#[derive(Clone)]
pub struct SharedBytes {
    owner: ByteOwner,
    start: usize,
    len: usize,
}

/// The error for a byte range outside a view of `len` bytes.
fn outside_view(range: Range<usize>, len: usize) -> Error {
    Error::Format(format!(
        "byte range {}..{} outside a view of {} bytes",
        range.start, range.end, len
    ))
}

impl SharedBytes {
    /// The whole of `owner`.
    pub fn new(owner: ByteOwner) -> Self {
        let len = (*owner).as_ref().len();
        SharedBytes {
            owner,
            start: 0,
            len,
        }
    }

    /// Owned bytes.
    pub fn from_vec(v: Vec<u8>) -> Self {
        SharedBytes::new(Arc::new(v))
    }

    /// A sub-range (relative to this view). Fails, never panics, when out of bounds: ranges come
    /// from file headers, i.e. untrusted input.
    pub fn slice(&self, range: Range<usize>) -> Result<SharedBytes> {
        if range.start > range.end || range.end > self.len {
            return Err(outside_view(range, self.len));
        }
        let Some(start) = self.start.checked_add(range.start) else {
            return Err(outside_view(range, self.len));
        };
        Ok(SharedBytes {
            owner: self.owner.clone(),
            start,
            len: range.end - range.start,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        let all: &[u8] = (*self.owner).as_ref();
        all.get(self.start..self.start + self.len).unwrap_or(&[])
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl fmt::Debug for SharedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SharedBytes({} bytes @ {})", self.len, self.start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slicing() {
        let b = SharedBytes::from_vec((0u8..10).collect());
        let s = b.slice(2..6).unwrap();
        assert_eq!(s.as_slice(), &[2, 3, 4, 5]);
        let t = s.slice(1..3).unwrap();
        assert_eq!(t.as_slice(), &[3, 4]);
        assert!(s.slice(3..9).is_err());
    }

    #[test]
    fn full_view_and_empty_ranges() {
        let bytes: Vec<u8> = (0u8..10).collect();
        let view = SharedBytes::from_vec(bytes.clone());
        assert_eq!(view.len(), 10);
        assert!(!view.is_empty());
        assert_eq!(view.slice(0..10).unwrap().as_slice(), &bytes[..]);
        let empty = view.slice(4..4).unwrap();
        assert!(empty.is_empty());
        assert!(empty.as_slice().is_empty());
        assert!(SharedBytes::from_vec(Vec::new()).is_empty());
    }

    #[test]
    fn as_slice_matches_the_owner_bytes() {
        let owner: Vec<u8> = (7u8..17).collect();
        let view = SharedBytes::from_vec(owner.clone());
        assert_eq!(view.as_slice(), &owner[..]);
        let inner = view.slice(2..5).unwrap();
        assert_eq!(inner.as_slice(), &owner[2..5]);
        assert_eq!(inner.as_ref(), &owner[2..5]);
    }

    #[test]
    fn nested_slices_compose_offsets() {
        let view = SharedBytes::from_vec((0u8..20).collect());
        let first = view.slice(5..15).unwrap();
        let second = first.slice(3..8).unwrap();
        assert_eq!(second.len(), 5);
        assert_eq!(second.as_slice(), &[8, 9, 10, 11, 12]);
    }

    #[test]
    fn reversed_and_out_of_view_ranges_are_errors() {
        let view = SharedBytes::from_vec((0u8..10).collect());
        let (start, end) = (6, 2);
        assert!(view.slice(start..end).is_err());
        assert!(view.slice(0..11).is_err());
        assert!(view.slice(usize::MAX - 1..usize::MAX).is_err());
    }

    #[test]
    fn debug_shows_size_and_offset() {
        let view = SharedBytes::from_vec((0u8..10).collect())
            .slice(2..6)
            .unwrap();
        assert_eq!(format!("{view:?}"), "SharedBytes(4 bytes @ 2)");
    }
}

/// Kani bounded proofs (`cargo kani`, nightly): `slice` computes view offsets without ever
/// panicking, on any range an untrusted file header could declare.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Error messages are not proved: formatting them symbolically only costs solver time.
    fn no_format(_: std::fmt::Arguments<'_>) -> String {
        String::new()
    }

    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::unwind(4)]
    fn slice_offsets_stay_inside_the_view() {
        let view = SharedBytes::from_vec(vec![0u8; 12]);
        let start: usize = kani::any();
        let end: usize = kani::any();
        match view.slice(start..end) {
            Ok(sub) => {
                assert!(sub.len() == end - start);
                assert!(sub.as_slice().len() == sub.len());
                let inner: usize = kani::any();
                let inner_end: usize = kani::any();
                if let Ok(nested) = sub.slice(inner..inner_end) {
                    assert!(nested.len() <= sub.len());
                    assert!(nested.as_slice().len() == nested.len());
                }
            }
            Err(_) => assert!(start > end || end > view.len()),
        }
    }
}
