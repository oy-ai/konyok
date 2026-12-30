// SPDX-License-Identifier: Apache-2.0

//! W1-10: parallel host copies.

#![cfg(target_vendor = "apple")]

use konyok_exec::metal::par::{host_pool, par_copy};

#[test]
fn copies() {
    let src: Vec<u8> = (0..(40 << 20) + 13).map(|i| (i % 253) as u8).collect();
    let mut dst = vec![0u8; src.len()];
    par_copy(&src, &mut dst);
    assert!(src == dst);
    par_copy(&[], &mut []);
    assert!(host_pool().current_num_threads() >= 1);
}
