// SPDX-License-Identifier: Apache-2.0

//! F-q-07..08 (H, T-M): the fragments of `q_hc` (`mk/q_hc_pre.rs`, `q_hc_up.rs`;
//! with F-q-01 `q_mm.rs` and F-q-02 `q_mm2.rs` they call), oracle (b) on the q rows
//! ( §3.6): each fragment's launches, and the kernel's, are a contiguous run of
//! the recorded call.

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

/// `q4d-t8` joins when the MDF resolves without a PLE table (see `common/mk_q.rs`).
const ROWS: [&str; 2] = ["q38-t8", "q4-t8"];

#[test]
fn f_q_07() {
    m3::frag("q_hc", "F-q-07", &ROWS);
}

#[test]
fn f_q_08() {
    m3::frag("q_hc", "F-q-08", &ROWS);
}

#[test]
fn kernel_q_hc() {
    m3::kernel("q_hc", &ROWS);
}
