// SPDX-License-Identifier: Apache-2.0

//! R03-mt3: a capture the driver refuses costs that one step (it runs eagerly), not the process
//! and not the model's buffers: no panic, no `Err`, logits bit-equal to eager; the runner records
//! again later (`replays() > 0`); three refusals in a row turn replay off for that model.
//!
//! The refusal is real (`konyok_ops::graph::doom_next_captures`: an allocation inside the open
//! window, so cubecl dooms it and claims every buffer the window wrote: "The bytes were never
//! written"), unlike `fail_next_capture`, which drops a graph that sealed fine.
//!
//!
//! Its own binary: the replay switch and counter are process-wide.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;
use common::*;
use konyok_graph::{CausalLm, LoadOptions, Model};
use konyok_ops::NumericsProfile;
use konyok_ops::graph as hg;

const STEPS: u32 = 32;

/// Logits (bits) of a prompt of `n0` tokens and `STEPS` single-token decode steps.
fn decode(lm: &dyn CausalLm, n0: usize, salt: u32) -> Vec<Vec<u32>> {
    let mut c = new_cache(lm);
    let mut out = forward(lm, &[(&prompt(n0, 277), false)], &mut [&mut c]);
    for j in 0..STEPS {
        out.extend(forward(
            lm,
            &[(&[(j * 7 + salt) % 277], false)],
            &mut [&mut c],
        ));
    }
    out.iter()
        .map(|v| v.iter().map(|x| x.to_bits()).collect())
        .collect()
}

fn model(tag: &str) -> Box<dyn Model> {
    let over = [
        ("qwen35.ssm.state_size", 32),
        ("qwen35.ssm.time_step_rank", 4),
        ("qwen35.ssm.inner_size", 128),
    ];
    let opts = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    load_graph("qwen35", &tiny_with("qwen35", true, tag, &over), &opts)
}

fn same(what: &str, on: &[Vec<u32>], off: &[Vec<u32>]) {
    for (i, (x, y)) in on.iter().zip(off).enumerate() {
        if x != y {
            let max = x
                .iter()
                .zip(y)
                .map(|(p, q)| (f32::from_bits(*p) - f32::from_bits(*q)).abs())
                .fold(0f32, f32::max);
            eprintln!("{what} step {i}: max abs diff {max:e}");
        }
    }
    assert!(on == off, "{what}: replayed logits differ from eager");
}

#[test]
#[ignore = "R03-mt3: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn refused_capture_runs_that_step_eagerly() {
    let (device, _) = dev();
    assert!(
        hg::is_cuda(&device),
        "needs a CUDA device, got {}",
        device_name()
    );
    let a = model("-d32");
    let b = model("-d32r");
    let (la, lb) = (a.as_causal_lm().unwrap(), b.as_causal_lm().unwrap());

    konyok_exec::replay::set_on(Some(false));
    hg::set_mode(Some(false));
    let ea = decode(la, 9, 3);
    let eb = decode(lb, 5, 11);

    konyok_exec::replay::set_on(Some(true));
    hg::set_mode(Some(true));

    hg::doom_next_captures(1);
    let r0 = hg::replays();
    let ra = decode(la, 9, 3);
    let na = hg::replays() - r0;
    assert_eq!(hg::doom_next_captures(0), 0, "model a never captured");
    same("model a (one refused capture)", &ra, &ea);
    assert!(
        na > 0,
        "model a: nothing replayed after one refused capture"
    );

    hg::doom_next_captures(3);
    let r0 = hg::replays();
    let rb = decode(lb, 5, 11);
    let nb = hg::replays() - r0;
    same("model b (three refused captures)", &rb, &eb);
    assert_eq!(
        hg::doom_next_captures(0),
        0,
        "model b made fewer than three captures"
    );
    assert_eq!(
        nb, 0,
        "model b: replayed after three refused captures in a row"
    );
    let r0 = hg::replays();
    same("model b (off)", &decode(lb, 5, 11), &eb);
    assert_eq!(
        hg::replays() - r0,
        0,
        "model b: replay came back after it was turned off"
    );

    let r0 = hg::replays();
    same("model a (again)", &decode(la, 9, 3), &ea);
    assert!(
        hg::replays() - r0 > 0,
        "model a: replay off after model b's refusals"
    );

    hg::set_mode(None);
    konyok_exec::replay::set_on(None);
}
