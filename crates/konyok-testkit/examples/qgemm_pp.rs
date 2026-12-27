// SPDX-License-Identifier: Apache-2.0

//! Prefill GEMM bench (task fix-prefill-qgemm-bank-conflicts, owner_task X98): `qmatmul_cube`'s
//! GEMM path (> 8 tokens) on a real device — exactness against the documented float order and
//! speed at bonsai's PQ2_0 shapes for 16, 128 and 512 tokens. Run by the job-runner job
//! `job-runner/jobs/engine-prefill-qgemm.sh` (never directly on the shared GPU); the job runs this
//! binary built from the change (twice: A/A) and built from the base commit, and compares.
//!
//! Usage: `qgemm_pp <device> <out.json>` (device e.g. `cuda:0`, or `cpu` for a dry run on the
//! CubeCL CPU runtime). Pre-registered checks (written before any GPU run):
//! * exactness: every output of every case (PQ2_0, Q2_0, Q8_0; 9..512 tokens; partial tiles and
//!   a partial last K stage) under `GgmlCuda` equals `cube::order::gemm_q8_row` on the host's
//!   Q8_1 emulation and under `F32` equals `cube::order::gemm_f32_row`; `correct` = every output
//!   within |Δ| ≤ 1e-6 + 1e-5·|twin| (the E1 tolerance), `bit_exact` counts identical bits;
//! * a call the fast int8 GEMM served (`cube::mmq`, counted by `mmq::launches`; the F32 profiles'
//!   default on CUDA) sums Q8_1 activations in another order, so its twin is `gemm_q8_row` within the
//!   conformance tolerance of the quantised kernels, |Δ| ≤ 1e-6 + 1e-5·|twin| + 2·ε·√K·Σ|`d_w·d_a·w·q`|
//!   (ε = 2⁻²⁴); `max_abs_exact` and `twin_abs_exact` are each order's distance to the exact
//!   (f64) Q8_1 dot product;
//! * the same with `KONYOK_QGEMM_MMA=0` (the dp4a GEMM, `tensor_core_launches` = 0) and with
//!   `KONYOK_GEMM_Q8=exact` (no fast int8 GEMM: every check bit-exact);
//! * speed: per shape and token count, 7 repetitions of (calls back-to-back + one device sync),
//!   `calls` sized from a first timed call so that a repetition takes ~100 ms (1..=20); the median
//!   per-call time is reported, and `pp512_matmul_ms` = Σ over bonsai's 64 blocks + the output
//!   head of the 512-token medians (48 GDN blocks: attn_qkv, attn_gate, ssm_out, 2× ffn_up/gate,
//!   ffn_down; 16 attention blocks: attn_q, 2× attn_k/v, attn_output, the three FFN matmuls).

#![allow(clippy::print_stdout, clippy::expect_used, clippy::unwrap_used)]

konyok_backend::with_cube! {
mod bench {
    use burn::tensor::{Device, Tensor, TensorData};
    use konyok_backend::BackendCaps;
    use konyok_core::SharedBytes;
    use konyok_ops::{KernelCtx, NumericsProfile};
    use konyok_quant::act::quantize_q8_1_cuda;
    use konyok_quant::cube::{CubeCodec, order};
    use konyok_quant::{QMatmulRegistry, QWeight, QuantRegistry, row_bytes};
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

    pub fn main() {
        let _ = linked();
        let args: Vec<String> = std::env::args().collect();
        let spec = args.get(1).map_or("cuda:0", String::as_str);
        let out_path = args.get(2).map_or("qgemm.json", String::as_str);
        let (dev, caps): (Device, BackendCaps) =
            konyok_backend::open_with_caps(&spec.parse().expect("device")).expect("open");
        let cube = QMatmulRegistry::require("qmatmul_cube")
            .expect("built with a cube runtime (e.g. --features konyok-backend-cuda/cuda)");
        let quick = std::env::var("QGEMM_QUICK").is_ok_and(|v| v == "1");

        let mut rng = Rng(0x5eed_9e33);
        let mut checks = Vec::new();
        let mut all_ok = true;
        let cases: &[(&str, usize, usize, usize)] = if quick {
            &[("pq2_0", 70, 1152, 40), ("q8_0", 33, 640, 21)]
        } else {
            &[
                ("pq2_0", 200, 5120, 512),
                ("pq2_0", 70, 1152, 40),
                ("pq2_0", 129, 2048, 9),
                ("q2_0", 33, 640, 21),
                ("q2_0", 19, 1088, 140),
                ("q8_0", 65, 1024, 137),
            ]
        };
        for &(fmt_id, rows, cols, tokens) in cases {
            let w = random_weight(&mut rng, fmt_id, rows, cols);
            let x = random_x(&mut rng, tokens * cols);
            let codec = CubeCodec::of(w.format).expect("cube codec");
            let rb = row_bytes(w.format, cols).expect("row bytes");
            let wb = w.host.as_slice();
            let wp = cube.prepare(w.clone(), &dev).expect("prepare");
            for p in [NumericsProfile::GgmlCuda, NumericsProfile::F32] {
                let ctx = KernelCtx { caps, numerics: p };
                let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
                let before = konyok_quant::cube::mmq::launches();
                let got = cube
                    .matmul(&wp, xt, &ctx)
                    .expect("matmul")
                    .try_to_vec_as::<f32>()
                    .expect("read back");
                let fast = konyok_quant::cube::mmq::launches() > before;
                let accumulation = f64::from(f32::EPSILON) * (cols as f64).sqrt();
                let (mut exact, mut worst, mut max_abs) = (0usize, 0.0f64, 0.0f64);
                let (mut max_abs_exact, mut twin_abs_exact) = (0.0f64, 0.0f64);
                for t in 0..tokens {
                    let xr = &x[t * cols..(t + 1) * cols];
                    let a = quantize_q8_1_cuda(xr);
                    for r in 0..rows {
                        let wr = &wb[r * rb..(r + 1) * rb];
                        let want = if p == NumericsProfile::GgmlCuda || fast {
                            order::gemm_q8_row(codec, wr, &a)
                        } else {
                            order::gemm_f32_row(codec, wr, xr)
                        };
                        let g = got[t * rows + r];
                        exact += usize::from(g.to_bits() == want.to_bits());
                        let d = f64::from((g - want).abs());
                        max_abs = max_abs.max(d);
                        let mut tol = 1e-6 + 1e-5 * f64::from(want.abs());
                        if fast {
                            let (mut dot, mut magnitude) = (0.0f64, 0.0f64);
                            for (c, y) in a.iter().enumerate() {
                                let (scale, codes) = order::chunk(codec, wr, c);
                                let (mut sum, mut size) = (0i64, 0i64);
                                for (&code, &q) in codes.iter().zip(&y.qs) {
                                    let prod = i64::from(code) * i64::from(q);
                                    sum += prod;
                                    size += prod.abs();
                                }
                                let both = f64::from(scale) * f64::from(y.d);
                                dot += both * sum as f64;
                                magnitude += both.abs() * size as f64;
                            }
                            tol += accumulation * magnitude;
                            max_abs_exact = max_abs_exact.max((f64::from(g) - dot).abs());
                            twin_abs_exact = twin_abs_exact.max((f64::from(want) - dot).abs());
                        }
                        worst = worst.max(d / tol);
                    }
                }
                let n = rows * tokens;
                let ok = got.len() == n && worst <= 1.0;
                all_ok &= ok;
                println!(
                    "{} t{tokens} {p:?} fast {fast}: {exact}/{n} bit-exact, max |d| {max_abs:.3e}, \
                     worst {worst:.3}, |d| to exact {max_abs_exact:.3e} (twin {twin_abs_exact:.3e}), ok = {ok}",
                    w.name
                );
                checks.push(
                    json!({"case": format!("{}-t{tokens}", w.name), "profile": format!("{p:?}"),
                    "fast_int8_gemm": fast, "n": n, "bit_exact": exact, "max_abs": max_abs,
                    "worst_ratio": worst, "max_abs_exact": max_abs_exact,
                    "twin_abs_exact": twin_abs_exact, "ok": ok}),
                );
            }
        }
        println!(
            "exactness: {} checks, all ok = {all_ok}; tensor-core GEMM launches so far: {}",
            checks.len(),
            konyok_quant::cube::mma_launches()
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
        let token_counts: &[usize] = if quick { &[16] } else { &[16, 128, 512] };
        let mut speed = Vec::new();
        for (m, k, what) in shapes {
            let w = cube
                .prepare(random_weight(&mut rng, "pq2_0", m, k), &dev)
                .expect("prepare");
            for &tokens in token_counts {
                let mut profiles = vec![NumericsProfile::GgmlCuda];
                if tokens == 512 && what == "ffn_up/gate" {
                    profiles.push(NumericsProfile::F32);
                }
                for p in profiles {
                    let ctx = KernelCtx { caps, numerics: p };
                    let x = Tensor::<2>::from_data(
                        TensorData::new(random_x(&mut rng, tokens * k), [tokens, k]),
                        &dev,
                    );
                    let _ = cube.matmul(&w, x.clone(), &ctx).expect("warmup");
                    dev.sync().expect("sync");
                    let t0 = Instant::now();
                    let _ = cube.matmul(&w, x.clone(), &ctx).expect("timed");
                    dev.sync().expect("sync");
                    let first = t0.elapsed().as_secs_f64();
                    let calls = ((0.1 / first.max(1e-6)) as u32).clamp(1, 20);
                    let mut per_call_us = Vec::new();
                    for _ in 0..7 {
                        let t0 = Instant::now();
                        for _ in 0..calls {
                            let _ = cube.matmul(&w, x.clone(), &ctx).expect("matmul");
                        }
                        dev.sync().expect("sync");
                        per_call_us.push(t0.elapsed().as_secs_f64() * 1e6 / f64::from(calls));
                    }
                    per_call_us.sort_by(f64::total_cmp);
                    let median = per_call_us[3];
                    let tmacs = (m * k * tokens) as f64 / median / 1e6;
                    println!(
                        "{what:>20} m={m} n={tokens} k={k} {p:?}: median {median:.1} us/call ({tmacs:.2} TMAC/s, {calls} calls)"
                    );
                    speed.push(json!({"what": what, "m": m, "n": tokens, "k": k,
                        "profile": format!("{p:?}"), "median_us": median, "tmac_per_s": tmacs,
                        "calls": calls, "runs_us": per_call_us}));
                }
            }
        }
        let per_model: [(&str, f64); 8] = [
            ("ffn_up/gate", 2.0 * 64.0),
            ("ffn_down", 64.0),
            ("gdn attn_qkv", 48.0),
            ("attn_gate", 48.0),
            ("ssm_out/attn_output", 64.0),
            ("attn_q", 16.0),
            ("attn_k/v", 2.0 * 16.0),
            ("output", 1.0),
        ];
        let pp512 = token_counts.contains(&512).then(|| {
            per_model
                .iter()
                .map(|(what, count)| {
                    let s = speed
                        .iter()
                        .find(|s| s["what"] == *what && s["n"] == 512 && s["profile"] == "GgmlCuda")
                        .expect("512-token median");
                    count * s["median_us"].as_f64().unwrap() / 1e3
                })
                .sum::<f64>()
        });
        if let Some(ms) = pp512 {
            println!("pp512 matmul estimate: {ms:.1} ms");
        }
        let report = json!({
            "device": spec, "kernel": cube.id(), "correct": all_ok,
            "tolerance": "|d| <= 1e-6 + 1e-5*|twin| vs cube::order::gemm_{q8,f32}_row (host); fast int8 GEMM: + 2*eps*sqrt(K)*sum|d_w*d_a*w*q| vs gemm_q8_row",
            "checks": checks, "speed": speed, "pp512_matmul_ms": pp512,
            "tensor_core_launches": konyok_quant::cube::mma_launches(),
            "fast_int8_gemm_launches": konyok_quant::cube::mmq::launches(),
            "konyok_qgemm_mma": konyok_quant::knobs::gemm::get().mma,
        });
        std::fs::write(out_path, serde_json::to_vec_pretty(&report).expect("json"))
            .expect("write report");
        if !all_ok {
            std::process::exit(1);
        }
    }
}
}

konyok_backend::with_cube! {
fn main() {
    bench::main();
}
}

konyok_backend::without_cube! {
fn main() {
    eprintln!("qgemm_pp needs a CubeCL runtime (e.g. --features konyok-backend-cuda/cuda)");
    std::process::exit(2);
}
}
