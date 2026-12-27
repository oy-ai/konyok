// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! A read after a Metal command buffer that failed is an error. The GPU may give up on a buffer
//! under memory pressure or beside another process's fault, and the launches in it never wrote
//! their outputs: handing out those bytes is a wrong answer nobody sees.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg(target_os = "macos")]

use cubecl::prelude::*;
use cubecl_environment::stream::StreamId;
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::{AutoCompiler, WgpuDevice, WgpuRuntime, lost_work, native};

const WORDS: usize = 1 << 10;

#[cube(launch)]
fn add_one(input: &[u32], out: &mut [u32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1u32;
    }
}

#[test]
fn a_read_after_a_failed_command_buffer_is_an_error() {
    native::install();
    let client = WgpuRuntime::<AutoCompiler>::client(&WgpuDevice::default());
    let input = client.create_from_slice(u32::as_bytes(&[6; WORDS]));
    let launch = || {
        let out = client.empty(WORDS * 4);
        // SAFETY: `input` holds `WORDS` words.
        let from = unsafe { BufferArg::from_raw_parts(input.clone(), WORDS) };
        // SAFETY: `out` holds `WORDS` words.
        let to = unsafe { BufferArg::from_raw_parts(out.clone(), WORDS) };
        let cubes = CubeCount::new_1d(WORDS as u32 / 64);
        add_one::launch(&client, cubes, CubeDim::new_1d(64), from, to);
        out
    };
    let result = || client.read_one(launch());
    let right = |bytes: &[u8]| u32::from_bytes(bytes).iter().all(|word| *word == 7);
    let bystander = client.create_from_slice(u32::as_bytes(&[1, 2]));
    let other = StreamId { value: 3_000_001 };
    let elsewhere = || other.executes(|| client.read_one(bystander.clone()));
    elsewhere().expect("the device is healthy");
    assert!(right(&result().expect("the device is healthy")));

    let lost = lost_work();
    native::fail_next_buffer();
    let error = result().expect_err("the launch's command buffer failed");
    assert!(
        error.to_string().contains("work on the GPU failed"),
        "{error}"
    );
    assert_eq!(lost_work(), lost + 1);
    elsewhere().expect_err("another stream may read what the launch should have written");

    elsewhere().expect("each stream reports the failure once");
    assert!(right(&result().expect("the next launch runs again")));

    native::fail_next_buffer();
    launch();
    let sync = cubecl::future::block_on(client.sync());
    sync.expect_err("a sync reports the failure too");
}
