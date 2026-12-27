// SPDX-License-Identifier: Apache-2.0

//! N07 re-spec `port`: a declared host input (no inputs, the declared type, no weights).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn port_infer_accepts() {
    ok("port", "dims=8, |  | a T,8 | ");
    ok("port", "kind=act dims=3,4,5 |  | a T,3,4,5 | ");
    ok("port", "kind=ids |  | ids T | ");
    ok("port", "kind=pos dims=4, |  | pos T,4 | ");
}

#[test]
fn port_infer_rejects() {
    for (a, i) in [
        ("", ""),
        ("kind=ids dims=2,", ""),
        ("dims=1,2,3,4", ""),
        ("dims=0,", ""),
        ("kind=pix dims=3,", ""),
        ("dims=8, x=1", ""),
        ("dims=8,", "a T,8"),
    ] {
        no("port", a, i);
    }
}

#[test]
fn port_eval_is_the_hosts() {
    assert!(eval("port", "dims=8,", &[], &[], None, &[]).is_err());
}
