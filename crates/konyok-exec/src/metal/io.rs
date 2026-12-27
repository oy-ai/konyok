// SPDX-License-Identifier: Apache-2.0

//! Uncached file reads for the streamed weights (experts, PLE rows): every read goes to the SSD,
//! nothing lands in the page cache (macOS `F_NOCACHE`, no read-ahead).

use konyok_core::{Error, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;

/// Opens `p` for reading; `nocache`: `F_NOCACHE` and no read-ahead (macOS).
pub fn open_file(p: &std::path::Path, nocache: bool) -> Result<File> {
    let f = File::open(p).map_err(|e| Error::io(p.display().to_string(), e))?;
    #[cfg(target_vendor = "apple")]
    if nocache {
        use std::os::fd::AsRawFd;
        // SAFETY: fcntl on our own open descriptor.
        unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) };
        // SAFETY: as above.
        unsafe { libc::fcntl(f.as_raw_fd(), libc::F_RDAHEAD, 0) };
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = nocache;
    Ok(f)
}

/// `pread` until `dst` is full.
pub fn read_full(f: &File, mut dst: &mut [u8], mut off: u64) -> std::io::Result<()> {
    while !dst.is_empty() {
        let n = f.read_at(dst, off)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short read",
            ));
        }
        off += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Page size of the aligned uncached reads.
pub const IO_PAGE: u64 = 16384;

/// A page-aligned host buffer (anonymous memory) for aligned uncached reads.
#[derive(Debug)]
pub struct Staging {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain anonymous memory owned by this value.
unsafe impl Send for Staging {}

impl Staging {
    pub fn new(len: usize) -> Staging {
        let len = len.div_ceil(IO_PAGE as usize) * IO_PAGE as usize;
        // SAFETY: an anonymous private mapping; checked below.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Staging {
                ptr: std::ptr::null_mut(),
                len: 0,
            };
        }
        Staging { ptr: p.cast(), len }
    }

    fn slice(&mut self, n: usize) -> Option<&mut [u8]> {
        if self.ptr.is_null() || n > self.len {
            return None;
        }
        // SAFETY: n <= len bytes of our mapping
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr, n) })
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: our own mapping
            unsafe { libc::munmap(self.ptr.cast(), self.len) };
        }
    }
}

/// Reads `dst.len()` bytes at `off` through whole aligned pages into `st` and copies them out: with
/// `F_NOCACHE` an aligned read goes to the SSD even when other pages of the file are cached, and
/// leaves nothing in the page cache (an unaligned one is partly served by / left in the cache).
/// Falls back to a plain read when the staging buffer is too small.
pub fn read_aligned(f: &File, st: &mut Staging, dst: &mut [u8], off: u64) -> std::io::Result<()> {
    let a = off / IO_PAGE * IO_PAGE;
    let end = (off + dst.len() as u64).div_ceil(IO_PAGE) * IO_PAGE;
    let n = (end - a) as usize;
    let Some(buf) = st.slice(n) else {
        return read_full(f, dst, off);
    };
    let mut got = 0usize;
    while got < n {
        let r = f.read_at(&mut buf[got..], a + got as u64)?;
        if r == 0 {
            break;
        }
        got += r;
    }
    pace(got);
    let s = (off - a) as usize;
    if got < s + dst.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "short read",
        ));
    }
    dst.copy_from_slice(&buf[s..s + dst.len()]);
    Ok(())
}

/// An SSD slower than this machine's, for projections (`KONYOK_Q4X_IO_GBPS=3`: reads are paced to 3 GB/s
/// over all threads, as on a 24 GB MacBook Air's SSD; unset: no pacing).
pub fn pace(bytes: usize) {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    static RATE: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(gbps) = *RATE.get_or_init(|| {
        std::env::var("KONYOK_Q4X_IO_GBPS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| *v > 0.0)
    }) else {
        return;
    };
    let dur = Duration::from_secs_f64(bytes as f64 / (gbps * 1e9));
    let done = {
        let mut g = NEXT.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now();
        let start = g.filter(|t| *t > now).unwrap_or(now);
        let end = start + dur;
        *g = Some(end);
        end
    };
    let now = Instant::now();
    if done > now {
        std::thread::sleep(done - now);
    }
}
