// SPDX-License-Identifier: Apache-2.0

//! W7-03 ( §3.9): oracle (b) for the whole row `ds-t4-v`: tile, plan and emit every
//! recorded call (`fixtures/m3/ds-t4-v/calls.jsonl`) and compare it with the old engine's trace
//! (`tracecmp::same`, alias-insensitive). One test per call kind, so a red line names its kind;
//! the panic names the call and the first differing launch, which belongs to exactly one fragment
//! (`git grep -n '<kernel name>' crates/konyok-exec/src/mk`).

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

const ROW: &str = "ds-t4-v";

#[test]
fn prefill() {
    m3::full_kinds(ROW, &["prefill"]);
}

#[test]
fn vision() {
    m3::full_kinds(ROW, &["vision"]);
}

#[test]
fn embd() {
    m3::full_kinds(ROW, &["embd"]);
}

#[test]
fn decode() {
    m3::full_kinds(ROW, &["decode"]);
}
