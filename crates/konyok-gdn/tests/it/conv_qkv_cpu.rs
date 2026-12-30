// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The fused conv + qkv kernel ends on the CubeCL CPU runtime: the bit-for-bit comparison of
//! `tests/kernels.rs` (`fused_conv_qkv_is_bit_identical_to_the_two_kernels`) on the `cpu` device
//! only, under a 120 s wall clock, so a kernel that makes every unit of a cube spin at a barrier
//! fails the test instead of hanging the run.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

use crate::common;

use common::{Rng, ctx, host, t};
use konyok_ops::NumericsProfile;

const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

#[test]
fn fused_conv_qkv_ends_on_the_cpu_runtime() {
    if konyok_backend::BackendRegistry::get("cpu").is_none() {
        println!("the build has no CubeCL CPU runtime, the test does nothing");
        return;
    }
    let (done_sender, done_receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        fused_conv_qkv_bit_check();
        done_sender.send(()).unwrap();
    });
    match done_receiver.recv_timeout(TIMEOUT) {
        Ok(()) => {}
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("the fused conv + qkv did not finish within 120 s on the CubeCL CPU runtime");
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            panic!("the worker thread of fused_conv_qkv_ends_on_the_cpu_runtime panicked");
        }
    }
}

fn fused_conv_qkv_bit_check() {
    let conv = konyok_gdn::ShortConvRegistry::require("short_conv_cube").unwrap();
    let (device, caps) = konyok_backend::open_with_caps(&"cpu".parse().unwrap()).unwrap();
    let kernel_ctx = ctx(caps, NumericsProfile::F32);
    let mut random = Rng::new(19);
    for &(key_heads, value_heads, head_size, tokens) in &[
        (2usize, 4usize, 128usize, 3usize),
        (2, 4, 128, 70),
        (16, 48, 128, 512),
        (1, 2, 64, 9),
    ] {
        let channels = (2 * key_heads + value_heads) * head_size;
        let conv_data = random.vec(tokens * channels, 1.5);
        let window_data = random.vec(3 * channels, 1.5);
        let weight_data = random.vec(channels * 4, 0.5);
        let Some((query, key, value, next_window)) = conv
            .forward_qkv(
                t(&conv_data, [tokens, channels], &device),
                t(&window_data, [3, channels], &device),
                t(&weight_data, [channels, 4], &device),
                [key_heads, value_heads, head_size],
                1e-6,
                &kernel_ctx,
            )
            .unwrap()
        else {
            panic!(
                "the cpu runtime gave no fused conv + qkv for {key_heads} + {value_heads} heads \
                 of {head_size}, {tokens} tokens"
            );
        };
        let (conv_out, plain_window) = conv
            .forward(
                t(&conv_data, [1, tokens, channels], &device),
                t(&window_data, [1, 3, channels], &device),
                t(&weight_data, [channels, 4], &device),
                &kernel_ctx,
            )
            .unwrap();
        let Some((plain_query, plain_key, plain_value)) = konyok_ops::tensor::gdn_qkv(
            &conv_out.reshape([tokens, channels]),
            key_heads,
            value_heads,
            head_size,
            1e-6,
        )
        .unwrap() else {
            panic!("konyok_ops::tensor::gdn_qkv gave no fused path on the cpu runtime");
        };
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(
            bits(host(query)),
            bits(host(plain_query)),
            "cpu q: {key_heads} + {value_heads} heads of {head_size}, {tokens} tokens"
        );
        assert_eq!(
            bits(host(key)),
            bits(host(plain_key)),
            "cpu k: {key_heads} + {value_heads} heads of {head_size}, {tokens} tokens"
        );
        assert_eq!(
            bits(host(value)),
            bits(host(plain_value)),
            "cpu v: {key_heads} + {value_heads} heads of {head_size}, {tokens} tokens"
        );
        assert_eq!(
            bits(host(next_window)),
            bits(host(plain_window.reshape([3, channels]))),
            "cpu window: {key_heads} + {value_heads} heads of {head_size}, {tokens} tokens"
        );
    }
    println!("cpu: the fused conv + qkv ends and matches the two kernels bit for bit");
}
