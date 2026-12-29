// SPDX-License-Identifier: Apache-2.0

//! The Windows mapping in [`konyok_loader::mmap::map_file`]: a plain read-only view where a
//! copy-on-write view would be charged in full, and the bytes a mapping returns.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::Write;

/// A Mac or Linux worker cannot run the Windows version, so read the source: the item after
/// `#[cfg(windows)]` calls `.map(` and not `map_copy_read_only`, and the one after
/// `#[cfg(not(windows))]` calls `.map_copy_read_only(`.
#[test]
fn windows_maps_read_only() {
    let source = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/mmap.rs"),
    )
    .unwrap();
    let windows_map = source
        .split("#[cfg(windows)]")
        .nth(1)
        .unwrap()
        .split("#[cfg(not(windows))]")
        .next()
        .unwrap();
    assert!(windows_map.contains(".map("));
    assert!(!windows_map.contains("map_copy_read_only"));
    let not_windows_map = source.split("#[cfg(not(windows))]").nth(1).unwrap();
    assert!(not_windows_map.contains(".map_copy_read_only("));
}

/// A temporary file of 3 MiB plus 5 bytes maps to exactly its own bytes.
#[test]
fn mapped_bytes_equal_the_file() {
    let len = 3 * 1024 * 1024 + 5;
    let bytes: Vec<u8> = (0..len).map(|index| (index % 251) as u8).collect();
    let path = std::env::temp_dir().join(format!(
        "konyok-loader-map-windows-{}.bin",
        std::process::id()
    ));
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&bytes)
        .unwrap();
    let mapped = konyok_loader::mmap::map_file(&path).unwrap();
    assert_eq!(mapped.as_slice(), bytes.as_slice());
    std::fs::remove_file(&path).unwrap();
}
