// SPDX-License-Identifier: Apache-2.0

//! W2-20: memory reporting from the plan's `Bytes`.

#![cfg(target_vendor = "apple")]

use konyok_exec::plan::mem::{status, usage};
use konyok_plan::plan::Bytes;

#[test]
fn from_bytes() {
    let b = Bytes {
        mapped: 1000,
        copied: 200,
        arena: 30,
        scratch: 4,
        state: 500,
    };
    let u = usage(&b);
    let z = usage(&Bytes::default());
    assert_ne!(format!("{u:?}"), format!("{z:?}"));
    let s = status(&b);
    for k in ["mapped", "copied", "arena", "scratch", "state"] {
        assert!(s.get(k).is_some(), "mem_status has no {k}: {s}");
    }
    assert_eq!(s["mapped"], 1000);
}
