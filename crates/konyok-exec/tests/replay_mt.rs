// SPDX-License-Identifier: Apache-2.0

//! R03-mt: two graph models in one process, each decoding on its own OS thread with replay on,
//! neither panics and both give the eager logits bit for bit (and steps were replayed).
//!
//! Before R03-mt a second thread's capture fails with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`
//! (cubecl-cuda begins captures in `CU_STREAM_CAPTURE_MODE_GLOBAL`), the failed capture leaves
//! the model's buffers poisoned and the next download panics instead of falling back to eager.
//! Fixed by R03-mt1 (`to_host` returns `Err`) + R03-mt2 (`konyok_ops::graph::capture_guard`, the
//! process-wide capture lock, and one CubeCL stream for the process on CUDA); R03-mt3
//! (`replay_refused`) makes a refused capture cost one eager step.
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

/// Logits (bits) of a prompt of `n0` tokens and 12 single-token decode steps.
fn decode(lm: &dyn CausalLm, n0: usize, salt: u32) -> Vec<Vec<u32>> {
    let mut c = new_cache(lm);
    let mut out = forward(lm, &[(&prompt(n0, 277), false)], &mut [&mut c]);
    for j in 0..12u32 {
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

fn model(tag: &str, rank: u64) -> Box<dyn Model> {
    let over = [
        ("qwen35.ssm.state_size", 32),
        ("qwen35.ssm.time_step_rank", rank),
        ("qwen35.ssm.inner_size", 32 * rank),
    ];
    let opts = LoadOptions {
        n_ctx: 256,
        numerics: NumericsProfile::F32,
        ..LoadOptions::default()
    };
    load_graph("qwen35", &tiny_with("qwen35", true, tag, &over), &opts)
}

#[test]
#[ignore = "R03-mt: a CUDA device (KONYOK_EXEC_DEVICE=cuda:0, --features cuda)"]
fn two_threads_two_models_replay_equal_eager() {
    let (device, _) = dev();
    assert!(
        hg::is_cuda(&device),
        "needs a CUDA device, got {}",
        device_name()
    );
    let a = model("-d32", 4);
    let b = model("-d32w", 8);
    let (la, lb) = (a.as_causal_lm().unwrap(), b.as_causal_lm().unwrap());
    let (ca, cb) = ((9, 3), (5, 11));

    konyok_exec::replay::set_on(Some(false));
    hg::set_mode(Some(false));
    let ea = decode(la, ca.0, ca.1);
    let eb = decode(lb, cb.0, cb.1);

    konyok_exec::replay::set_on(Some(true));
    hg::set_mode(Some(true));
    let r0 = hg::replays();
    let (ra, rb) = std::thread::scope(|s| {
        let ta = s.spawn(|| decode(la, ca.0, ca.1));
        let tb = s.spawn(|| decode(lb, cb.0, cb.1));
        (ta.join(), tb.join())
    });
    let n = hg::replays() - r0;
    hg::set_mode(None);
    konyok_exec::replay::set_on(None);

    let (ra, rb) = match (ra, rb) {
        (Ok(a), Ok(b)) => (a, b),
        (a, b) => panic!(
            "a decode thread panicked (model a: {}, model b: {})",
            if a.is_ok() { "ok" } else { "PANIC" },
            if b.is_ok() { "ok" } else { "PANIC" }
        ),
    };
    for (name, on, off) in [("a", &ra, &ea), ("b", &rb, &eb)] {
        for (i, (x, y)) in on.iter().zip(off).enumerate() {
            if x != y {
                let max = x
                    .iter()
                    .zip(y)
                    .map(|(p, q)| (f32::from_bits(*p) - f32::from_bits(*q)).abs())
                    .fold(0f32, f32::max);
                eprintln!("model {name} step {i}: max abs diff {max:e}");
            }
        }
    }
    assert!(
        ra == ea,
        "model a: threaded replayed logits differ from eager"
    );
    assert!(
        rb == eb,
        "model b: threaded replayed logits differ from eager"
    );
    assert!(n > 0, "no step was replayed with two decoding threads");
}
