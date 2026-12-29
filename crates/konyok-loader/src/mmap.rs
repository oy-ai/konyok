// SPDX-License-Identifier: Apache-2.0

//! Memory-mapped, read-only weight files.

use konyok_core::{Error, Result, SharedBytes};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Map `path` read-only and return the whole file as [`SharedBytes`].
///
/// Weight files are untrusted *content* (`docs/security.md`) but are assumed not to change while the
/// engine runs: model directories are read-only and `konyok-pull` replaces blobs only by rename, which
/// leaves an existing mapping intact. The map is private (`MAP_PRIVATE`), so nothing this process
/// does can write through it. On Windows it is a read-only view, because a copy-on-write view is
/// charged in full although nobody ever writes to it. What a mapping cannot defend against is the
/// file being truncated or rewritten in place by someone with write access, or a network filesystem
/// dropping out: touching a page that is gone raises SIGBUS and kills the process. Files on a
/// non-local filesystem are therefore flagged with a warning on stderr; copy models to local disk
/// before serving them.
///
/// That external modification is why the map is an `unsafe` call: it would change the byte slice
/// underneath safe code, or fault. This process never writes the file.
pub fn map_file(path: &Path) -> Result<SharedBytes> {
    let file = File::open(path).map_err(|e| Error::io(path.display().to_string(), e))?;
    if is_remote(&file) {
        eprintln!(
            "warning: {} is on a network filesystem; a mapped model faults (SIGBUS) if the share \
             drops out or the file is truncated. Copy it to local disk for serving.",
            path.display()
        );
    }
    let mapped = map(&file).map_err(|e| Error::io(format!("mmap {}", path.display()), e))?;
    Ok(SharedBytes::new(Arc::new(mapped)))
}

/// Map `file` read-only. On Windows this is a plain read-only view: a copy-on-write view is
/// charged in full against the process although nobody ever writes to it.
#[cfg(windows)]
fn map(file: &File) -> std::io::Result<memmap2::Mmap> {
    // SAFETY: the map is private and read-only and nothing here writes the file; see `map_file`.
    unsafe { memmap2::MmapOptions::new().map(file) }
}

/// Map `file` read-only through a private copy-on-write view.
#[cfg(not(windows))]
fn map(file: &File) -> std::io::Result<memmap2::Mmap> {
    // SAFETY: the map is private and read-only and nothing here writes the file; see `map_file`.
    unsafe { memmap2::MmapOptions::new().map_copy_read_only(file) }
}

/// Whether `file` lives on a non-local (network) filesystem.
#[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
#[allow(
    clippy::multiple_unsafe_ops_per_block,
    reason = "the fstatfs call and the read-back form one unit; the SAFETY note covers both"
)]
fn is_remote(file: &File) -> bool {
    use std::os::fd::AsRawFd;
    // SAFETY: fstatfs fills the owned buffer and initialises it on success; the fd is valid.
    unsafe {
        let mut st = std::mem::MaybeUninit::<libc::statfs>::zeroed();
        if libc::fstatfs(file.as_raw_fd(), st.as_mut_ptr()) != 0 {
            return false;
        }
        (st.assume_init().f_flags & libc::MNT_LOCAL as u32) == 0
    }
}

/// Whether `file` lives on a non-local (network) filesystem.
#[cfg(target_os = "linux")]
#[allow(
    clippy::multiple_unsafe_ops_per_block,
    reason = "the fstatfs call and the read-back form one unit; the SAFETY note covers both"
)]
fn is_remote(file: &File) -> bool {
    use std::os::fd::AsRawFd;
    const NFS: i64 = 0x6969;
    const SMB: i64 = 0x517b;
    const CIFS: i64 = 0xff53_4d42;
    const SMB2: i64 = 0xfe53_4d42;
    const FUSE: i64 = 0x6573_5546;
    // SAFETY: fstatfs fills the owned buffer and initialises it on success; the fd is valid.
    unsafe {
        let mut st = std::mem::MaybeUninit::<libc::statfs>::zeroed();
        if libc::fstatfs(file.as_raw_fd(), st.as_mut_ptr()) != 0 {
            return false;
        }
        #[allow(
            clippy::unnecessary_cast,
            reason = "f_type's type differs per target (glibc __fsword_t: i64 or i32; musl c_ulong; s390x u32)"
        )]
        let t = st.assume_init().f_type as i64;
        matches!(t, NFS | SMB | CIFS | SMB2 | FUSE)
    }
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "linux"
)))]
fn is_remote(_file: &File) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn maps_a_file() {
        let dir = std::env::temp_dir().join(format!("konyok-loader-mmap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x.bin");
        std::fs::File::create(&p)
            .unwrap()
            .write_all(b"hello")
            .unwrap();
        let b = map_file(&p).unwrap();
        assert_eq!(b.as_slice(), b"hello");
        assert!(map_file(&dir.join("missing")).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
