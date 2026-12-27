// SPDX-License-Identifier: Apache-2.0

//! F-q-09, 10 (H, T-M): the fragments of `q_gdn` (`mk/q_gdn_pre.rs`, `q_gdn_dec.rs`; with F-q-01,
//! 02), oracle (b) on the q rows ( §3.6).

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

/// `q4d-t8` joins when the MDF resolves without a PLE table (see `common/mk_q.rs`).
const ROWS: [&str; 2] = ["q38-t8", "q4-t8"];

#[test]
fn f_q_09() {
    m3::frag("q_gdn", "F-q-09", &ROWS);
}

#[test]
fn f_q_10() {
    m3::frag("q_gdn", "F-q-10", &ROWS);
}

#[test]
fn kernel_q_gdn() {
    m3::kernel("q_gdn", &ROWS);
}
