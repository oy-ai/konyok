// SPDX-License-Identifier: Apache-2.0

//! Task M4-K07 (S): launch shapes and tuner candidates of the skeletons ← `q:kq_gemv_iq.rs:817–910,
//! 952–1175`, `q:universal.rs:601–784, 955–1119` (at `4c1df10`). Accept the `SkProblem` sweep on
//! cube-cpu. (Empty until K07.)
//!
//! Decided 12-11 (m4a): K07 waits for K01a/b and K03 (it tunes their knobs); then it is an H row
//! with `pub fn gemv_shape(caps, a) -> GemvShape` / `cmma_tile(caps, a) -> Tile` + the tuner
//! candidate lists, accept `sk_fast` green for every candidate (stub written with K01b's merge).
//! No `SkProblem` type: `tests/sk_fast.rs` and `tests/sk_exact.rs` are the harness.
//!
