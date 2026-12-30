// SPDX-License-Identifier: Apache-2.0

//! GDN and short-conv kernels against llama.cpp-hh's CPU ops on real bonsai activations (spike E1g).
//!
//! Data: `tools/gdn-dump/run.sh` dumps every GATED_DELTA_NET / SSM_CONV call of six bonsai layers
//! (192 prefill tokens in ubatches of 64 + 64 greedy decode steps = 256 recurrent steps per layer).
//! The full dumps live in `$KONYOK_GDN_GOLDEN` or `$KONYOK_GOLDEN_DIR/gdn` (~2.5 GB, never committed); a
//! one-layer, one-value-head subset (`tests/data/fork-subset`, made by `make_subset` below) is
//! committed so CI always runs the comparison.
//!
//! The kernels run on the fork's inputs of every call but carry THEIR OWN state from call to call
//! (starting from the fork's initial state, zero), so 256 steps of error accumulate exactly as they
//! would in the engine; tolerances and the drift rule are in `tests/preregistration.toml`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

use crate::common;

use common::*;
use konyok_gdn::{GdnGates, GdnInputs, GdnShape};
use konyok_ops::NumericsProfile;
use std::path::Path;

struct LayerReport {
    max_out: f32,
    max_state: f32,
    first64: f32,
    last64: f32,
    steps: usize,
}

fn run_layer(
    root: &Path,
    layer: usize,
    kernel: &'static dyn konyok_gdn::GdnKernel,
    dev: &burn::tensor::Device,
    caps: konyok_backend::BackendCaps,
) -> LayerReport {
    let calls = calls(root, layer, "gdn");
    assert!(!calls.is_empty(), "layer {layer}: no calls");
    let [d, hk, _, _] = calls[0].ne("q").unwrap();
    let hv = calls[0].ne("v").unwrap()[1];
    let shape = GdnShape {
        d_state: d,
        n_k_heads: hk,
        n_v_heads: hv,
        d_conv: 4,
    };
    let dt_bias = calls[0].load("dt_bias");
    let a = calls[0].load("a");
    let mut state = calls[0].load("state");
    let ctx = ctx(caps, NumericsProfile::F32);
    let mut step_errs = Vec::new();
    let mut max_state = 0.0f32;
    for call in &calls {
        let seq = call.ne("q").unwrap()[2];
        let inputs = GdnInputs {
            q: t(&call.load("q"), [1, seq, hk, d], dev),
            k: t(&call.load("k"), [1, seq, hk, d], dev),
            v: t(&call.load("v"), [1, seq, hv, d], dev),
            gates: GdnGates::Raw {
                alpha: t(&call.load("g"), [1, seq, hv], dev),
                beta: t(&call.load("beta"), [1, seq, hv], dev),
                dt_bias: t(&dt_bias, [hv], dev),
                a: t(&a, [hv], dev),
            },
            state: t(&state, [1, hv, d, d], dev),
        };
        let (o, s) = kernel.forward(&shape, inputs, &ctx).unwrap();
        let (o, s) = (host(o), host(s));
        let (attn, fork_state) = if call.has("dst") {
            let dst = call.load("dst");
            let n = seq * hv * d;
            (dst[..n].to_vec(), Some(dst[n..].to_vec()))
        } else {
            (
                call.load("attn"),
                call.has("state_out").then(|| call.load("state_out")),
            )
        };
        for tt in 0..seq {
            let r = tt * hv * d..(tt + 1) * hv * d;
            step_errs.push(rel(&o[r.clone()], &attn[r]));
        }
        if let Some(fs) = fork_state {
            max_state = max_state.max(rel(&s, &fs));
        }
        state = s;
    }
    let steps = step_errs.len();
    let max_out = step_errs.iter().fold(0.0f32, |m, e| m.max(*e));
    let first64 = step_errs[..64.min(steps)]
        .iter()
        .fold(0.0f32, |m, e| m.max(*e));
    let last64 = step_errs[steps.saturating_sub(64)..]
        .iter()
        .fold(0.0f32, |m, e| m.max(*e));
    LayerReport {
        max_out,
        max_state,
        first64,
        last64,
        steps,
    }
}

fn check_root(root: &Path, label: &str) {
    let layers = layers(root);
    assert!(
        !layers.is_empty(),
        "{label}: no layers under {}",
        root.display()
    );
    let want_steps = tol("oracle", "steps") as usize;
    for (dev_name, dev, caps) in devices() {
        for kernel in gdn_kernels(caps) {
            let sec = if kernel.id() == "gdn_reference" {
                "reference_vs_fork"
            } else {
                "kernel_vs_fork"
            };
            let (bar, factor, floor) = (
                tol(sec, "rel"),
                tol(sec, "drift_factor"),
                tol(sec, "drift_floor"),
            );
            for &layer in &layers {
                let r = run_layer(root, layer, kernel, &dev, caps);
                println!(
                    "{label} {dev_name} {} L{layer}: steps {} max_out {:.3e} max_state {:.3e} first64 {:.3e} last64 {:.3e} (bar {bar:.0e})",
                    kernel.id(),
                    r.steps,
                    r.max_out,
                    r.max_state,
                    r.first64,
                    r.last64
                );
                assert_eq!(r.steps, want_steps, "{label} L{layer}: step count");
                assert!(
                    r.max_out <= bar,
                    "{label} {dev_name} {} L{layer}: output rel {:.3e} > {bar:.0e}",
                    kernel.id(),
                    r.max_out
                );
                assert!(
                    r.max_state <= bar,
                    "{label} {dev_name} {} L{layer}: state rel {:.3e} > {bar:.0e}",
                    kernel.id(),
                    r.max_state
                );
                assert!(
                    r.last64 <= factor * r.first64.max(floor),
                    "{label} {dev_name} {} L{layer}: drift {:.3e} > {factor} x max({:.3e}, {floor:.0e})",
                    kernel.id(),
                    r.last64,
                    r.first64
                );
            }
        }
    }
}

fn check_conv_root(root: &Path, label: &str) {
    for (dev_name, dev, caps) in devices() {
        for kernel in conv_kernels(caps) {
            let sec = if kernel.id() == "short_conv_reference" {
                "short_conv_reference_vs_fork"
            } else {
                "short_conv_kernel_vs_fork"
            };
            let bar = tol(sec, "rel");
            for layer in layers(root) {
                let calls = calls(root, layer, "conv");
                let mut worst = 0.0f32;
                let mut carried: Option<Vec<f32>> = None;
                for call in &calls {
                    let [taps, ch, _, _] = call.ne("w").unwrap();
                    let [ncs, _, _, _] = call.ne("x").unwrap();
                    let w = taps - 1;
                    let seq = ncs - w;
                    let xin = call.load("x");
                    let mut window = vec![0.0f32; w * ch];
                    let mut x = vec![0.0f32; seq * ch];
                    for c in 0..ch {
                        for p in 0..ncs {
                            let val = xin[c * ncs + p];
                            if p < w {
                                window[p * ch + c] = val;
                            } else {
                                x[(p - w) * ch + c] = val;
                            }
                        }
                    }
                    if let Some(prev) = &carried {
                        assert_eq!(prev, &window, "{label} L{layer}: carried window");
                    }
                    let weight = call.load("w");
                    let (o, nw) = kernel
                        .forward(
                            t(&x, [1, seq, ch], &dev),
                            t(&window, [1, w, ch], &dev),
                            t(&weight, [ch, taps], &dev),
                            &ctx(caps, NumericsProfile::F32),
                        )
                        .unwrap();
                    let dst = call.load("dst");
                    worst = worst.max(rel(&host(o), &dst));
                    carried = Some(host(nw));
                }
                println!(
                    "{label} {dev_name} {} L{layer}: conv calls {} max rel {worst:.3e} (bar {bar:.0e})",
                    kernel.id(),
                    calls.len()
                );
                assert!(
                    worst <= bar,
                    "{label} {dev_name} {} L{layer}: conv rel {worst:.3e}",
                    kernel.id()
                );
            }
        }
    }
}

#[test]
fn subset_gdn_matches_fork() {
    check_root(&subset_root(), "subset");
}

#[test]
fn subset_short_conv_matches_fork() {
    check_conv_root(&subset_root(), "subset");
}

/// The full dumps (all heads, six layers) when present; skipped otherwise (the job-runner job and the
/// verifier set `KONYOK_GDN_GOLDEN`).
#[test]
fn full_dumps_match_fork() {
    match dump_root() {
        Some(root) => {
            check_root(&root, "full");
            check_conv_root(&root, "full");
        }
        None => println!("SKIPPED: no full dumps (set KONYOK_GDN_GOLDEN)"),
    }
}

/// Extract the committed subset from the full dumps: layer 41, value head 17 (q/k head 17 % 16 = 1;
/// grouped mapping would read head 5), conv channels 0..32 of each of q, k, v.
/// `KONYOK_GDN_GOLDEN=... cargo test -p konyok-gdn --test it fork_golden:: make_subset -- --ignored`
#[test]
#[ignore]
fn make_subset() {
    let root = dump_root().expect("set KONYOK_GDN_GOLDEN");
    let out = subset_root();
    let (layer, h) = (41usize, 17usize);
    let _ = std::fs::remove_dir_all(&out);
    let write = |dir: &Path, name: &str, data: &[f32]| {
        std::fs::create_dir_all(dir).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.f32")), bytes).unwrap();
    };
    let calls = calls(&root, layer, "gdn");
    let n_calls = calls.len();
    for (ci, call) in calls.iter().enumerate() {
        let [d, hk, seq, _] = call.ne("q").unwrap();
        let hv = call.ne("v").unwrap()[1];
        let kh = h % hk;
        let dir = out.join(format!("L{layer}/gdn/c{ci}"));
        let pick = |x: &[f32], heads: usize, head: usize, width: usize| -> Vec<f32> {
            (0..seq)
                .flat_map(|tt| x[(tt * heads + head) * width..][..width].to_vec())
                .collect()
        };
        write(&dir, "q", &pick(&call.load("q"), hk, kh, d));
        write(&dir, "k", &pick(&call.load("k"), hk, kh, d));
        write(&dir, "v", &pick(&call.load("v"), hv, h, d));
        write(&dir, "g", &pick(&call.load("g"), hv, h, 1));
        write(&dir, "beta", &pick(&call.load("beta"), hv, h, 1));
        write(&dir, "dt_bias", &call.load("dt_bias")[h..h + 1]);
        write(&dir, "a", &call.load("a")[h..h + 1]);
        write(&dir, "attn", &pick(&call.load("attn"), hv, h, d));
        let mut files = vec![
            ("q", [d, 1, seq, 1]),
            ("k", [d, 1, seq, 1]),
            ("v", [d, 1, seq, 1]),
            ("g", [1, 1, seq, 1]),
            ("beta", [1, 1, seq, 1]),
            ("dt_bias", [1, 1, 1, 1]),
            ("a", [1, 1, 1, 1]),
            ("attn", [d, 1, seq, 1]),
        ];
        if ci == 0 {
            write(
                &dir,
                "state",
                &call.load("state")[h * d * d..(h + 1) * d * d],
            );
            files.push(("state", [d, d, 1, 1]));
        }
        if (ci == 2 || ci == 3 || ci + 1 == n_calls) && call.has("state_out") {
            write(
                &dir,
                "state_out",
                &call.load("state_out")[h * d * d..(h + 1) * d * d],
            );
            files.push(("state_out", [d, d, 1, 1]));
        }
        let meta = serde_json::json!({
            "layer": layer, "call": ci, "op": "gated_delta_net", "subset_of_head": h,
            "files": files.iter().map(|(n, ne)| (n.to_string(), serde_json::json!({"ne": ne}))).collect::<serde_json::Map<_, _>>(),
        });
        std::fs::write(
            dir.join("meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap(),
        )
        .unwrap();
    }
    let chans: Vec<usize> = (0..32).chain(2048..2080).chain(4096..4128).collect();
    for (ci, call) in calls_conv(&root, layer).iter().enumerate() {
        let [taps, ch, _, _] = call.ne("w").unwrap();
        let [ncs, _, _, _] = call.ne("x").unwrap();
        let seq = ncs - (taps - 1);
        let dir = out.join(format!("L{layer}/conv/c{ci}"));
        let x = call.load("x");
        let w = call.load("w");
        let dst = call.load("dst");
        let xs: Vec<f32> = chans
            .iter()
            .flat_map(|&c| x[c * ncs..(c + 1) * ncs].to_vec())
            .collect();
        let ws: Vec<f32> = chans
            .iter()
            .flat_map(|&c| w[c * taps..(c + 1) * taps].to_vec())
            .collect();
        let ds: Vec<f32> = (0..seq)
            .flat_map(|tt| chans.iter().map(move |&c| (tt, c)))
            .map(|(tt, c)| dst[tt * ch + c])
            .collect();
        write(&dir, "x", &xs);
        write(&dir, "w", &ws);
        write(&dir, "dst", &ds);
        let n = chans.len();
        let meta = serde_json::json!({
            "layer": layer, "call": ci, "op": "ssm_conv", "subset_channels": "0..32, 2048..2080, 4096..4128",
            "files": {"x": {"ne": [ncs, n, 1, 1]}, "w": {"ne": [taps, n, 1, 1]}, "dst": {"ne": [n, seq, 1, 1]}},
        });
        std::fs::write(
            dir.join("meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap(),
        )
        .unwrap();
    }
    let prov = std::fs::read_to_string(root.join("provenance.json")).unwrap();
    std::fs::write(out.join("provenance.json"), prov).unwrap();
}

fn calls_conv(root: &Path, layer: usize) -> Vec<Call> {
    calls(root, layer, "conv")
}
