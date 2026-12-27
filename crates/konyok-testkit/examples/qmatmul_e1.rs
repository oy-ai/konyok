// SPDX-License-Identifier: Apache-2.0

//! Spike E1 (task quant, owner_task X98): `qmatmul_cube` on a real device — correctness against the
//! host reference and median-of-10 speed at bonsai's PQ2_0 shapes. Run by the job-runner job
//! `job-runner/jobs/engine-quant-e1.sh` (never directly on the shared GPU); the job compares the
//! timings with llama.cpp-hh's `test-backend-ops perf` (BONSAI_PERF=1) from the same job.
//!
//! Usage: `qmatmul_e1 <device> <out.json> [oracle.bin]` (device e.g. `cuda:0`, or `cpu` for a dry
//! run on the CubeCL CPU runtime). Pre-registered checks (written before any GPU run):
//! * correctness: every oracle case (5 real bonsai PQ2_0 tensors, their Q2_0 repack, random
//!   Q2_0/PQ2_0/Q8_0) and every extra token count (1..=8 GEMV, > 8 GEMM) under `GgmlCuda` and `F32`
//!   matches `qmatmul_reference` (host) within |Δ| ≤ 1e-6 + 1e-5·|ref|;
//! * speed: per shape, 10 repetitions of (20 back-to-back calls + one device sync); the median
//!   per-call time is reported (the job divides llama.cpp-hh's µs/run by it).

#![allow(clippy::print_stdout, clippy::expect_used, clippy::unwrap_used)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_backend::BackendCaps;
use konyok_core::SharedBytes;
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::oracle::{OracleCase, load_vecdot_oracle, parse_vecdot_oracle};
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight, QuantRegistry, format_for_ggml};
use serde_json::json;
use std::time::Instant;

fn linked() -> [&'static str; 2] {
    konyok_core::link_plugins!(konyok_format_prism, konyok_backend_cuda)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn random_weight(rng: &mut Rng, fmt_id: &str, rows: usize, cols: usize) -> QWeight {
    let fmt = QuantRegistry::require(fmt_id).expect("format");
    let bb = fmt.block_bytes();
    let mut w: Vec<u8> = (0..rows * cols / fmt.block_elems() * bb)
        .map(|_| rng.next() as u8)
        .collect();
    for blk in w.chunks_exact_mut(bb) {
        let d = half::f16::from_f32((rng.next() % 400) as f32 / 10000.0 - 0.02);
        blk[..2].copy_from_slice(&d.to_le_bytes());
    }
    QWeight {
        name: format!("{fmt_id}-{rows}x{cols}"),
        format: fmt,
        rows,
        cols,
        host: SharedBytes::from_vec(w),
        device: None,
        ternary: false,
    }
}

fn random_x(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (rng.next() % 20001) as f32 / 10000.0 - 1.0;
            if i % 71 == 0 { v * 25.0 } else { v }
        })
        .collect()
}

fn run(
    k: &dyn QMatmulKernel,
    dev: &Device,
    caps: BackendCaps,
    w: &QWeight,
    x: &[f32],
    tokens: usize,
    p: NumericsProfile,
) -> Vec<f32> {
    let ctx = KernelCtx { caps, numerics: p };
    let w = k.prepare(w.clone(), dev).expect("prepare");
    let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [tokens, w.cols]), dev);
    k.matmul(&w, xt, &ctx)
        .expect("matmul")
        .try_to_vec_as::<f32>()
        .expect("read back")
}

fn main() {
    let _ = linked();
    let args: Vec<String> = std::env::args().collect();
    let spec = args.get(1).map_or("cuda:0", String::as_str);
    let out_path = args.get(2).map_or("e1.json", String::as_str);
    let (dev, caps) = konyok_backend::open_with_caps(&spec.parse().expect("device")).expect("open");
    let cube = QMatmulRegistry::require("qmatmul_cube")
        .expect("built with a cube runtime (e.g. --features konyok-backend-cuda/cuda)");
    let reference = QMatmulRegistry::require("qmatmul_reference").expect("reference");
    let host = konyok_backend::open_with_caps(&"flex".parse().expect("flex")).expect("flex");

    let mut cases: Vec<OracleCase> = match args.get(3) {
        Some(p) => parse_vecdot_oracle(&std::fs::read(p).expect("oracle")).expect("oracle"),
        None => load_vecdot_oracle().expect("oracle"),
    };
    let mut rng = Rng(0xE1);
    for (fmt_id, rows, cols, tokens) in [
        ("pq2_0", 64usize, 5120usize, 1usize),
        ("pq2_0", 33, 17408, 3),
        ("pq2_0", 48, 5120, 8),
        ("pq2_0", 40, 5120, 40),
        ("q2_0", 20, 5120, 5),
        ("q8_0", 20, 1024, 2),
        ("q8_0", 20, 1024, 17),
    ] {
        let w = random_weight(&mut rng, fmt_id, rows, cols);
        let x = random_x(&mut rng, tokens * cols);
        cases.push(OracleCase {
            name: format!("extra/{}-t{tokens}", w.name),
            wtype: w.format.ggml_type().expect("ggml type"),
            rows,
            cols,
            tokens,
            w: w.host.as_slice().to_vec(),
            x,
            act_type: konyok_core::GgmlType(0),
            act: Vec::new(),
            y: Vec::new(),
        });
    }
    let mut checks = Vec::new();
    let mut all_ok = true;
    let mut gemv_q8_bit_exact = true;
    for p in [NumericsProfile::GgmlCuda, NumericsProfile::F32] {
        for case in &cases {
            let fmt = format_for_ggml(case.wtype).expect("format");
            if !cube.supports(fmt) {
                continue;
            }
            let w = QWeight {
                name: case.name.clone(),
                format: fmt,
                rows: case.rows,
                cols: case.cols,
                host: SharedBytes::from_vec(case.w.clone()),
                device: None,
                ternary: false,
            };
            let want = run(reference, &host.0, host.1, &w, &case.x, case.tokens, p);
            let got = run(cube, &dev, caps, &w, &case.x, case.tokens, p);
            let (mut max_abs, mut worst_ratio, mut exact) = (0.0f32, 0.0f32, 0usize);
            for (g, r) in got.iter().zip(&want) {
                let d = (g - r).abs();
                max_abs = max_abs.max(d);
                worst_ratio = worst_ratio.max(d / (1e-6 + 1e-5 * r.abs()));
                exact += usize::from(g.to_bits() == r.to_bits());
            }
            let ok = got.len() == want.len() && worst_ratio <= 1.0;
            all_ok &= ok;
            if p == NumericsProfile::GgmlCuda && case.tokens <= 8 {
                gemv_q8_bit_exact &= exact == got.len();
            }
            checks.push(
                json!({"profile": format!("{p:?}"), "case": case.name, "n": got.len(),
                "max_abs": max_abs, "worst_tol_ratio": worst_ratio, "bit_exact": exact, "ok": ok}),
            );
        }
    }
    println!(
        "correctness: {} checks, all ok = {all_ok}, GgmlCuda GEMV bit-exact to MMVQ = {gemv_q8_bit_exact}",
        checks.len()
    );

    let shapes: [(usize, usize, &str); 8] = [
        (17408, 5120, "ffn_up/gate"),
        (5120, 17408, "ffn_down"),
        (10240, 5120, "gdn attn_qkv"),
        (6144, 5120, "attn_gate"),
        (5120, 6144, "ssm_out/attn_output"),
        (12288, 5120, "attn_q"),
        (1024, 5120, "attn_k/v"),
        (248320, 5120, "output"),
    ];
    let mut speed = Vec::new();
    for (m, k, what) in shapes {
        for tokens in [1usize, 3] {
            for p in [NumericsProfile::GgmlCuda, NumericsProfile::F32] {
                let w = cube
                    .prepare(random_weight(&mut rng, "pq2_0", m, k), &dev)
                    .expect("prepare");
                let ctx = KernelCtx { caps, numerics: p };
                let x = Tensor::<2>::from_data(
                    TensorData::new(random_x(&mut rng, tokens * k), [tokens, k]),
                    &dev,
                );
                for _ in 0..3 {
                    let _ = cube.matmul(&w, x.clone(), &ctx).expect("warmup");
                }
                dev.sync().expect("sync");
                let calls = 20;
                let mut per_call_us = Vec::new();
                for _ in 0..10 {
                    let t0 = Instant::now();
                    for _ in 0..calls {
                        let _ = cube.matmul(&w, x.clone(), &ctx).expect("matmul");
                    }
                    dev.sync().expect("sync");
                    per_call_us.push(t0.elapsed().as_secs_f64() * 1e6 / f64::from(calls));
                }
                per_call_us.sort_by(f64::total_cmp);
                let median = (per_call_us[4] + per_call_us[5]) / 2.0;
                println!("{what:>20} m={m} n={tokens} k={k} {p:?}: median {median:.1} us/call");
                speed.push(json!({"what": what, "m": m, "n": tokens, "k": k,
                    "profile": format!("{p:?}"), "median_us": median, "runs_us": per_call_us}));
            }
        }
    }
    let report = json!({
        "device": spec, "kernel": cube.id(), "correct": all_ok,
        "gemv_q8_bit_exact_mmvq": gemv_q8_bit_exact,
        "tolerance": "|d| <= 1e-6 + 1e-5*|ref| vs qmatmul_reference (host)",
        "checks": checks, "speed": speed,
    });
    std::fs::write(out_path, serde_json::to_vec_pretty(&report).expect("json"))
        .expect("write report");
    if !all_ok {
        std::process::exit(1);
    }
}
