// SPDX-License-Identifier: Apache-2.0

//! W1-06: page residency runs on a mapped temp file.

#![cfg(target_vendor = "apple")]

use konyok_exec::metal::map::read_ahead;
use konyok_exec::metal::preread::residency_runs;

#[test]
fn runs_cover_the_range() {
    let dir = konyok_testkit::tiny::scratch_dir("konyok-exec-w1-06");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("pages.bin");
    std::fs::write(&p, vec![1u8; 10 * 16384 + 100]).unwrap();
    let f = std::fs::File::open(&p).unwrap();
    // SAFETY: a private temp file nobody else writes.
    let map = unsafe { memmap2::Mmap::map(&f) }.unwrap();
    let sum: u64 = map.iter().step_by(4096).map(|&b| u64::from(b)).sum();
    assert!(sum > 0);
    let (a, b) = (3 * 16384 + 5, 9 * 16384 + 7);
    let runs = residency_runs(&map, a, b);
    assert!(!runs.is_empty());
    assert_eq!(runs[0].0, 3 * 16384);
    assert_eq!(runs.last().unwrap().1, b);
    for w in runs.windows(2) {
        assert_eq!(w[0].1, w[1].0);
        assert_ne!(w[0].2, w[1].2);
    }
    assert!(runs.iter().all(|r| r.2), "touched pages are resident");
    assert!(residency_runs(&map, b, a).is_empty());
}

/// Bytes of `map` that are in the file cache.
fn cached(map: &memmap2::Mmap) -> usize {
    residency_runs(map, 0, map.len())
        .iter()
        .filter(|run| run.2)
        .map(|run| run.1 - run.0)
        .sum()
}

#[test]
fn a_table_is_read_ahead_while_memory_holds_the_rest() {
    let dir = konyok_testkit::tiny::scratch_dir("konyok-exec-read-ahead");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("table.bin");
    let length = 48 * (1 << 20) + 16384;
    let file = std::fs::File::create(&path).unwrap();
    std::fs::write(&path, vec![3u8; length]).unwrap();
    file.sync_all().unwrap();
    let file = std::fs::File::open(&path).unwrap();
    // SAFETY: a private temp file nobody else writes.
    let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
    // SAFETY: our own mapping; the call drops its clean cached pages.
    let dropped = unsafe {
        libc::msync(
            map.as_ptr().cast_mut().cast(),
            map.len(),
            libc::MS_INVALIDATE | libc::MS_SYNC,
        )
    };
    assert_eq!(dropped, 0);
    let before = cached(&map);
    assert!(before < length, "the system kept every page");

    let small = length as u64 - 1;
    assert_eq!(read_ahead(&path, 0, length as u64, &|| small), 0);
    assert_eq!(cached(&map), before);

    let whole = length as u64;
    assert_eq!(read_ahead(&path, 0, whole, &|| whole), whole);
    assert_eq!(cached(&map), length);
}
