// SPDX-License-Identifier: Apache-2.0

//! W7-02 ( §3.9): oracle (b) for the whole row `ds-t4-dsp`: tile, plan and emit every
//! recorded call (`fixtures/m3/ds-t4-dsp/calls.jsonl`) and compare it with the old engine's trace
//! (`tracecmp::same`, alias-insensitive). One test per call kind, so a red line names its kind;
//! the panic names the call and the first differing launch, which belongs to exactly one fragment
//! (`git grep -n '<kernel name>' crates/konyok-exec/src/mk`).

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

const ROW: &str = "ds-t4-dsp";

#[test]
fn prefill() {
    m3::full_kinds(ROW, &["prefill"]);
}

#[test]
fn decode() {
    m3::full_kinds(ROW, &["decode"]);
}

#[test]
fn stretch() {
    m3::full_kinds(ROW, &["stretch"]);
}

#[test]
fn draft() {
    m3::full_kinds(ROW, &["draft"]);
}

#[test]
fn verify() {
    m3::full_kinds(ROW, &["verify"]);
}
