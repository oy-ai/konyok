// SPDX-License-Identifier: Apache-2.0

//! W1-06: page residency runs on a mapped temp file.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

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
