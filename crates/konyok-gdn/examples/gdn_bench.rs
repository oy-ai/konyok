// SPDX-License-Identifier: Apache-2.0

//! Time every GDN kernel available on a device at bonsai's GDN shapes (16 k-heads, 48 v-heads,
//! d 128) — the engine side of the gdn job-runner job (`job-runner/jobs/engine-gdn-cuda.sh`), whose
//! llama.cpp-hh side is `test-backend-ops perf -o GATED_DELTA_NET` with `BONSAI_PERF=1`.
//!
//! `gdn_bench <device> [runs]` prints one JSON line per (kernel, case): median / min microseconds
//! per call over `runs` timed calls after 3 warm-up calls, each call synchronised.
#![allow(clippy::print_stdout)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_gdn::{GdnGates, GdnInputs, GdnShape};
use konyok_ops::{KernelCtx, NumericsProfile};
use std::time::Instant;

fn rnd(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn t<const D: usize>(v: Vec<f32>, dims: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v, dims), dev)
}

fn inputs(shape: &GdnShape, b: usize, s: usize, dev: &Device) -> GdnInputs {
    let mut seed = 7u64;
    let (hk, hv, d) = (shape.n_k_heads, shape.n_v_heads, shape.d_state);
    let norm = |mut v: Vec<f32>| {
        for r in v.chunks_mut(d) {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            r.iter_mut().for_each(|x| *x /= n);
        }
        v
    };
    GdnInputs {
        q: t(
            norm(rnd(b * s * hk * d, &mut seed, 1.0)),
            [b, s, hk, d],
            dev,
        ),
        k: t(
            norm(rnd(b * s * hk * d, &mut seed, 1.0)),
            [b, s, hk, d],
            dev,
        ),
        v: t(rnd(b * s * hv * d, &mut seed, 1.0), [b, s, hv, d], dev),
        gates: GdnGates::Raw {
            alpha: t(rnd(b * s * hv, &mut seed, 3.0), [b, s, hv], dev),
            beta: t(rnd(b * s * hv, &mut seed, 3.0), [b, s, hv], dev),
            dt_bias: t(rnd(hv, &mut seed, 1.0), [hv], dev),
            a: t(vec![-1.0; hv], [hv], dev),
        },
        state: t(rnd(b * hv * d * d, &mut seed, 0.05), [b, hv, d, d], dev),
    }
}

fn main() -> konyok_core::Result<()> {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    let args: Vec<String> = std::env::args().collect();
    let sel = args.get(1).map(String::as_str).unwrap_or("flex");
    let runs: usize = args.get(2).and_then(|r| r.parse().ok()).unwrap_or(20);
    let (dev, caps) = konyok_backend::open_with_caps(&sel.parse()?)?;
    let shape = GdnShape {
        d_state: 128,
        n_k_heads: 16,
        n_v_heads: 48,
        d_conv: 4,
    };
    let ctx = KernelCtx {
        caps,
        numerics: NumericsProfile::F32,
    };
    let cases = [
        (1usize, 1usize),
        (1, 3),
        (5, 1),
        (128, 1),
        (512, 1),
        (1024, 1),
    ];
    for k in konyok_gdn::GdnRegistry::all() {
        if k.priority(&ctx).is_none() || (k.needs_cubecl() && !caps.cubecl_kernels) {
            continue;
        }
        if !k.needs_cubecl() && sel != "flex" {
            continue;
        }
        for &(s, b) in &cases {
            let inp = inputs(&shape, b, s, &dev);
            let mut times = Vec::with_capacity(runs);
            for i in 0..runs + 3 {
                let x = inp.clone();
                dev.sync()
                    .map_err(|e| konyok_core::Error::Backend(format!("{e:?}")))?;
                let t0 = Instant::now();
                let (o, st) = k.forward(&shape, x, &ctx)?;
                dev.sync()
                    .map_err(|e| konyok_core::Error::Backend(format!("{e:?}")))?;
                let us = t0.elapsed().as_secs_f64() * 1e6;
                drop((o, st));
                if i >= 3 {
                    times.push(us);
                }
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "{{\"kernel\": \"{}\", \"device\": \"{sel}\", \"seq\": {s}, \"batch\": {b}, \"median_us\": {:.2}, \"min_us\": {:.2}, \"runs\": {runs}}}",
                k.id(),
                times[times.len() / 2],
                times[0]
            );
        }
    }
    Ok(())
}
