// SPDX-License-Identifier: Apache-2.0

//! W1-05: the no-copy chunk plan: page-aligned, at most the cap, every tensor inside one chunk.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

use konyok_exec::metal::map::chunks;
use konyok_loader::source::Place;

const PAGE: u64 = 16384;

/// GGUF-like layouts: two files, 32-byte aligned tensors of mixed sizes.
fn places() -> Vec<Place> {
    let mut v = Vec::new();
    for file in 0..2 {
        let mut off = 7_000_000 + file as u64 * 32;
        for i in 0..300u64 {
            let len = [4096, 1 << 20, 50_000_032, 3 << 28][(i % 4) as usize] + i * 32;
            v.push(Place {
                file,
                offset: off,
                len,
            });
            off = (off + len).div_ceil(32) * 32;
        }
    }
    v
}

#[test]
fn plan() {
    let p = places();
    for cap in [1u64 << 30, 4 << 30, 64 << 30] {
        let (cs, of) = chunks(&p, cap, PAGE).unwrap();
        assert_eq!(of.len(), p.len());
        for c in &cs {
            assert_eq!(c.off % PAGE, 0);
            assert!(c.len <= cap && c.len > 0);
        }
        for (pl, &i) in p.iter().zip(&of) {
            let c = cs[i];
            assert_eq!(c.file, pl.file);
            assert!(
                c.off <= pl.offset && pl.offset + pl.len <= c.off + c.len,
                "{pl:?} in {c:?}"
            );
        }
    }
    let big = [Place {
        file: 0,
        offset: 0,
        len: (1 << 30) + 1,
    }];
    assert!(chunks(&big, 1 << 30, PAGE).is_err());
}
