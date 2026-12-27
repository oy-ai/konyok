// SPDX-License-Identifier: Apache-2.0

//! W1-09: uncached reads on a temp file.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

use konyok_exec::metal::io::{IO_PAGE, Staging, open_file, pace, read_aligned, read_full};

#[test]
fn reads() {
    let dir = konyok_testkit::tiny::scratch_dir("konyok-exec-w1-09");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("data.bin");
    let data: Vec<u8> = (0..200_000u32).map(|i| (i * 7 + i / 251) as u8).collect();
    std::fs::write(&p, &data).unwrap();
    for nocache in [false, true] {
        let f = open_file(&p, nocache).unwrap();
        let mut a = vec![0u8; 5000];
        read_full(&f, &mut a, 123).unwrap();
        assert_eq!(a, data[123..5123]);
        let mut st = Staging::new(1 << 16);
        let mut b = vec![0u8; 40_000];
        read_aligned(&f, &mut st, &mut b, IO_PAGE + 777).unwrap();
        let o = (IO_PAGE + 777) as usize;
        assert_eq!(b, data[o..o + 40_000]);
        let mut c = vec![0u8; 10];
        assert!(read_full(&f, &mut c, data.len() as u64 - 4).is_err());
    }
    assert!(open_file(&dir.join("missing"), false).is_err());
    pace(0);
}
