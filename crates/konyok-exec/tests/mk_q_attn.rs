// SPDX-License-Identifier: Apache-2.0

//! F-q-11..13 (H, T-M): the fragments of `q_attn` / `q_attn_d` (`mk/q_attn_prep.rs`,
//! `q_attn_idx.rs`, `q_attn_run.rs`; with F-q-01, 02, 03), oracle (b) on the q rows
//! ( §3.6).

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

/// `q4d-t8` joins when the MDF resolves without a PLE table (see `common/mk_q.rs`).
const ROWS: [&str; 3] = ["q38-t8", "q4-t8", "q4p-t8"];

/// The one row with an attention layer that has no indexer (layer 3): every attention layer of the
/// released models, Qwen4 dense included, has one.
const PLAIN_ROWS: [&str; 1] = ["q4p-t8"];

#[test]
fn f_q_11() {
    m3::frag("q_attn", "F-q-11", &ROWS);
}

#[test]
fn f_q_12() {
    m3::frag("q_attn", "F-q-12", &ROWS);
}

#[test]
fn f_q_13() {
    m3::frag("q_attn", "F-q-13", &ROWS);
}

#[test]
fn d_f_q_11() {
    m3::frag("q_attn_d", "F-q-11", &PLAIN_ROWS);
}

#[test]
fn d_f_q_13() {
    m3::frag("q_attn_d", "F-q-13", &PLAIN_ROWS);
}

#[test]
fn kernel_q_attn() {
    m3::kernel("q_attn", &ROWS);
}

#[test]
fn kernel_q_attn_d() {
    m3::kernel("q_attn_d", &PLAIN_ROWS);
}
