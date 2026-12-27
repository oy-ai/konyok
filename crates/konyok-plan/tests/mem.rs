// SPDX-License-Identifier: Apache-2.0

//! W2-09: `mem::totals`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_plan::arena::Arena;
use konyok_plan::mem::totals;
use konyok_plan::plan::{Bytes, Decls};

fn decls() -> Decls {
    Decls {
        most_rows: Vec::new(),
        hints: vec![(1, 0, "x", 4096)],
        scratch: vec![("tmp", 100), ("acc", 28)],
        state: vec![(0, 0, 512, 64), (0, 1, 0, 1000), (1, 0, 256, 0)],
    }
}

#[test]
fn sums() {
    let a = Arena {
        slot: vec![[0, u32::MAX], [1, u32::MAX]],
        bytes: vec![1 << 20, 3 << 20],
    };
    assert_eq!(
        totals(&decls(), &a, &[(10, true), (20, false), (5, true)], 1024),
        Bytes {
            mapped: 15,
            copied: 20,
            arena: 4 << 20,
            scratch: 128,
            state: 512 * 1024 + 64 + 1000 + 256 * 1024,
        }
    );
}

#[test]
fn empty() {
    assert_eq!(
        totals(&Decls::default(), &Arena::default(), &[], 1 << 20),
        Bytes::default()
    );
}

#[test]
fn overflow_saturates() {
    let d = Decls {
        state: vec![(0, 0, u64::MAX / 2, 0)],
        ..Decls::default()
    };
    let b = totals(&d, &Arena::default(), &[(u64::MAX, true), (1, true)], 4);
    assert_eq!((b.mapped, b.state), (u64::MAX, u64::MAX));
}
