// SPDX-License-Identifier: Apache-2.0

//! W1-04: the `KONYOK_DISPATCH_TRACE` line format (`trace_dispatch` of the old engines), as
//! `tools/gates/trace.sh` and `konyok_plan::tracecmp::parse` read it.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

use konyok_exec::metal::enc::trace_line;

#[test]
fn line_format() {
    let l = trace_line("gemv_q8_0", &[0, 3, 0], &[4096, 7, 1 << 40], (12, 1, 2), 64);
    assert_eq!(
        l,
        r#"{"name":"gemv_q8_0","grid":[12,1,2],"threads":64,"params":[4096, 7, 1099511627776],"buffers":["b0", "b3", "b0"]}"#
    );
    let r = konyok_plan::tracecmp::parse(&l).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].name, "gemv_q8_0");
    assert_eq!(r[0].grid, [12, 1, 2]);
    assert_eq!(r[0].threads, 64);
    assert_eq!(r[0].params, [4096, 7, 1 << 40]);
    assert_eq!(r[0].bufs, [0, 3, 0]);
}

#[test]
fn no_buffers() {
    let l = trace_line("nop", &[], &[], (1, 1, 1), 32);
    assert_eq!(
        l,
        r#"{"name":"nop","grid":[1,1,1],"threads":32,"params":[],"buffers":[]}"#
    );
}
