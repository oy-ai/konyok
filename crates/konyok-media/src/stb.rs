// SPDX-License-Identifier: Apache-2.0

//! The stb_image FFI (`csrc/stb_media.c`), the crate's only unsafe code.
//!
//! Invariants the wrappers rely on:
//! - `konyok_media_load` reads exactly `len` bytes at `buf` and writes the two out ints; it returns
//!   either a buffer of `x * y * 3` bytes or null, and takes at most `most_bytes` while decoding.
//! - The returned buffer is owned by the caller and must be freed exactly once, with
//!   `konyok_media_stbi_image_free`.
//! - `konyok_media_stbi_failure_reason` returns a static NUL-terminated string, or null, that stays
//!   valid until the next stb call.

#![allow(unsafe_code)]

use std::ffi::{CStr, c_char, c_int, c_uchar, c_void};

use konyok_core::{Error, Result};

use crate::MAX_DECODE_PIXELS;
use crate::decode::in_range;

/// Most bytes one decode may take.
const MAX_DECODE_BYTES: usize = 960 << 20;

unsafe extern "C" {
    fn konyok_media_load(
        buf: *const c_uchar,
        len: c_int,
        x: *mut c_int,
        y: *mut c_int,
        most_pixels: usize,
        most_bytes: usize,
    ) -> *mut c_uchar;
    fn konyok_media_stbi_image_free(p: *mut c_void);
    fn konyok_media_stbi_failure_reason() -> *const c_char;
}

/// Decodes an image file to RGB8 bytes (row-major, 3 per pixel); the errors of [`crate::decode`]:
/// more than 2 GB, more than [`MAX_DECODE_PIXELS`] pixels (checked in the header, before decoding),
/// an empty image, or an stb failure reason.
pub(crate) fn load_image(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let len = i32::try_from(bytes.len())
        .map_err(|_| Error::InvalidInput("image larger than 2 GB".into()))?;
    let (mut x, mut y) = (0i32, 0i32);
    // SAFETY: stb reads `len` bytes and writes two ints; it returns a buffer of x*y*3 bytes or null.
    let p = unsafe {
        konyok_media_load(
            bytes.as_ptr(),
            len,
            &raw mut x,
            &raw mut y,
            MAX_DECODE_PIXELS,
            MAX_DECODE_BYTES,
        )
    };
    let (w, h) = (x.max(0) as usize, y.max(0) as usize);
    if p.is_null() {
        if (w, h) != (0, 0) {
            in_range(w, h)?;
        }
        // SAFETY: a static C string (or null) owned by stb.
        let why = unsafe { konyok_media_stbi_failure_reason() };
        let why = if why.is_null() {
            String::new()
        } else {
            // SAFETY: non-null, NUL-terminated static string.
            unsafe { CStr::from_ptr(why) }
                .to_string_lossy()
                .into_owned()
        };
        return Err(Error::InvalidInput(format!(
            "could not decode the image ({why})"
        )));
    }
    let out = in_range(w, h).map(|pixels| {
        // SAFETY: stb returned w*h*3 bytes at p.
        let decoded = unsafe { std::slice::from_raw_parts(p, pixels * 3) };
        (w, h, decoded.to_vec())
    });
    // SAFETY: p came from konyok_media_load.
    unsafe { konyok_media_stbi_image_free(p.cast()) };
    out
}
