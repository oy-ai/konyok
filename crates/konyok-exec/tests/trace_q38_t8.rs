// SPDX-License-Identifier: Apache-2.0

//! W7-04 ( §3.9): oracle (b) for the whole row `q38-t8`: tile, plan and emit every
//! recorded call (`fixtures/m3/q38-t8/calls.jsonl`) and compare it with the old engine's trace
//! (`tracecmp::same`, alias-insensitive). One test per call kind, so a red line names its kind;
//! the panic names the call and the first differing launch, which belongs to exactly one fragment
//! (`git grep -n '<kernel name>' crates/konyok-exec/src/mk`).

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

const ROW: &str = "q38-t8";

#[test]
fn prefill() {
    m3::full_kinds(ROW, &["prefill"]);
}

#[test]
fn decode() {
    m3::full_kinds(ROW, &["decode"]);
}

#[test]
fn draft() {
    m3::full_kinds(ROW, &["draft"]);
}

#[test]
fn verify() {
    m3::full_kinds(ROW, &["verify"]);
}
