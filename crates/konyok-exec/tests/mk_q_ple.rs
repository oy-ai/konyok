// SPDX-License-Identifier: Apache-2.0

//! F-q-14 (H, T-M): the fragment of `q_ple` (`mk/q_ple_gate.rs`; with F-q-02 and F-q-07 for the
//! combine), oracle (b) on the PLE rows ( §3.6).

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

/// `q4d-t8` joins when the MDF resolves without a PLE table (see `common/mk_q.rs`).
const ROWS: [&str; 2] = ["q38-t8", "q4-t8"];

#[test]
fn f_q_14() {
    m3::frag("q_ple", "F-q-14", &ROWS);
}

#[test]
fn kernel_q_ple() {
    m3::kernel("q_ple", &ROWS);
}
