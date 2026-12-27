// SPDX-License-Identifier: Apache-2.0

//! The pools of the device do not grow from chunk to chunk. The only test of its binary: every
//! test of a process shares the device's pools.
//!

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use konyok_ops::NumericsProfile;

const VOCAB: usize = 277;
const ROWS: usize = 48;
/// This many chunks in a row without a new page: the pools have what they need.
const CALM: usize = 25;
const MOST_CHUNKS: usize = 200;

/// After every chunk the device holds the bytes it held after the first one, and the pages the
/// pools took for them stop growing.
///
/// How many pages one chunk takes depends on timing: the device thread hands out a buffer again
/// once the host thread has dropped it, so a slower host makes it take another page. That set is
/// bounded (at most all values of one forward), so it is full after a while; pools that grow from
/// chunk to chunk never come to rest.
#[test]
fn the_pools_stop_growing() {
    let (device, _) = dev();
    if device.memory_pool_usage().is_none() {
        skipped("the device has no memory pool");
        return;
    }
    let options = tiny_opts(NumericsProfile::F32);
    let graph = open_graph("qwen35", &tiny("qwen35", true), &options);
    let chunk = prompt(ROWS, VOCAB);
    let mut in_use = None;
    let mut reserved = Vec::new();
    let mut calm = 0;
    while calm < CALM {
        let mut cache = new_cache(&graph);
        forward(&graph, &[(&chunk, false)], &mut [&mut cache]);
        drop(cache);
        let usage = device.memory_pool_usage().unwrap();
        let first = *in_use.get_or_insert(usage.bytes_in_use);
        assert_eq!(usage.bytes_in_use, first, "after {} chunks", reserved.len());
        let most = reserved.iter().max().copied().unwrap_or(0);
        calm = if usage.bytes_reserved > most {
            0
        } else {
            calm + 1
        };
        reserved.push(usage.bytes_reserved);
        assert!(reserved.len() < MOST_CHUNKS, "still growing: {reserved:?}");
    }
    println!("in use {in_use:?}, reserved {reserved:?}");
}
