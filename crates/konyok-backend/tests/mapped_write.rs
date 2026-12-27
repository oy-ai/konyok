// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Two writes into one buffer land in the order they were issued, whichever stream queued the
//! first. On a Vulkan device with unified memory the second write may go through the mapping, while
//! the first still waits for a submit; an idle queue does not show that. The backport this guards is
//! in `vendor/cubecl-wgpu/HH-PATCH.md`.
//!
//! Vulkan only (`--features vulkan`); on a discrete GPU both writes take the queue and the test
//! passes either way. One test per binary: the mapped path needs an idle queue.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg(feature = "vulkan")]

use burn::tensor::Tensor;
use konyok_backend::burn_cubecl::CubeBackend;
use konyok_backend::cubecl::bytes::Bytes;
use konyok_backend::cubecl_environment::stream::StreamId;

/// Bytes of the buffer; the first write is longer by the padding, which the mapping refuses, so it
/// always takes the queue.
const LEN: usize = 5;
const PADDED: usize = 8;

#[test]
fn the_last_write_lands_last() {
    let device = konyok_backend::open(&"vulkan:0".parse().unwrap()).unwrap();
    let probe = Tensor::<1>::ones([1], &device);
    let client = probe.try_into_primitive::<CubeBackend>().unwrap().client;
    let first = StreamId { value: 2_000_001 };
    let other = StreamId { value: 2_000_002 };
    for (round, second) in [first, other, first, other].into_iter().enumerate() {
        let buffer = first.executes(|| {
            let buffer = client.empty(LEN);
            client.write(&buffer, Bytes::from_bytes_vec(vec![1; PADDED]));
            buffer
        });
        second.executes(|| client.write(&buffer, Bytes::from_bytes_vec(vec![2; LEN])));
        let read = second.executes(|| client.read_one(buffer).unwrap());
        assert_eq!(
            &read[..],
            &[2; LEN],
            "round {round}, stream {}",
            second.value
        );
    }
}
