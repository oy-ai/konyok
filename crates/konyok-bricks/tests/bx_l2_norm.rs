// SPDX-License-Identifier: Apache-2.0

//! DB2 (BX-l2_norm): attr `mode` `clamp` (default, today's ggml form) | `add`: `x / sqrt(Σx² + eps)`
//! per group of `over` (nGPT, dory `lib.rs::l2_norm_block`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;

#[test]
fn l2_norm_mode_infer_accepts() {
    ok("l2_norm", "mode=add | a T,8 | a T,8 | ");
    ok("l2_norm", "mode=clamp eps=1e-6 | a T,8 | a T,8 | ");
    ok("l2_norm", "mode=add over=4 | a T,2,4 | a T,2,4 | ");
}

#[test]
fn l2_norm_mode_infer_rejects() {
    for a in ["mode=max", "mode=1", "mode=add eps=0"] {
        no("l2_norm", a, "a T,8");
    }
}

#[test]
fn l2_norm_mode_eval_matches_reference() {
    let x: Vec<f32> = rnd(48, 95).iter().map(|v| v * 0.05).collect();
    let ins = [fv(&[3, 16], x.clone())];
    for (a, over, eps) in [
        ("mode=add eps=1e-3", 16, 1e-3),
        ("mode=add over=4 eps=1e-2", 4, 1e-2),
    ] {
        let want: Vec<f32> = x
            .chunks(over)
            .flat_map(|g| {
                let ss: f64 = g.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let r = 1.0 / (ss + eps).sqrt();
                g.iter().map(move |&v| (f64::from(v) * r) as f32)
            })
            .collect();
        close(f32_of(&run("l2_norm", a, &ins, &[])[0]).1, &want, 1e-5);
    }
    let plain = run("l2_norm", "eps=1e-3", &ins, &[]);
    assert_eq!(run("l2_norm", "mode=clamp eps=1e-3", &ins, &[]), plain);
    assert_ne!(run("l2_norm", "mode=add eps=1e-3", &ins, &[]), plain);
}
