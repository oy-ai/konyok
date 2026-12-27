// SPDX-License-Identifier: Apache-2.0

//! F-q-17, F-q-18 (H, T-M): the prefill fragments of `q_moe` (`mk/q_moe_pre.rs`,
//! `mk/q_moe_tiles.rs`), oracle (b) on the q rows ( §3.6). The decode fragments
//! (F-q-15, F-q-16) are checked by `mk_q_ffn_seam`.
//!
//! `kernel_q_moe` (the whole kernel, every call of the rows: decode = sync + F-q-16, prefill =
//! F-q-17 then F-q-18) is F-q-18's accept: F-q-18 reads F-q-17's locals from `c.l.tile`, which a
//! single-fragment run (`f_q_18`) only has once FIX-qfrag-replay replays the earlier fragments.

#![cfg(target_vendor = "apple")]

#[path = "common/m3.rs"]
mod m3;

/// `q4d-t8` joins when the MDF resolves without a PLE table (see `common/mk_q.rs`).
const ROWS: [&str; 2] = ["q38-t8", "q4-t8"];

#[test]
fn f_q_17() {
    m3::frag("q_moe", "F-q-17", &ROWS);
}

/// Needs FIX-qfrag-replay (see the file header).
#[test]
fn f_q_18() {
    m3::frag("q_moe", "F-q-18", &ROWS);
}

#[test]
fn kernel_q_moe() {
    m3::kernel("q_moe", &ROWS);
}
