// SPDX-License-Identifier: Apache-2.0

//! konyok-quant's Metal MSL kernels (`qmatmul_msl_kq`) on k-quant and Q8_0 weights against the
//! f64-accumulated reference dot. Runs where a Metal device opens (build with
//! `--features konyok-backend/metal`); elsewhere it returns early. The launch shapes are not tuned
//! ([`Ranking::First`]): the kernels' own tests in konyok-quant check every shape the tuner may pick.

konyok_backend::with_cube! {
    use burn::tensor::{Tensor, TensorData};
    use konyok_core::SharedBytes;
    use konyok_kernel::tune::{Ranking, with_ranking};
    use konyok_ops::NumericsProfile;
    use konyok_ops::kernel::KernelCtx;
    use konyok_quant::{QMatmulRegistry, QWeight, QuantRegistry};

    fn weight(fmt: &str, rows: usize, cols: usize, seed: u32) -> QWeight {
        let f = QuantRegistry::require(fmt).unwrap();
        let (bb, be) = (f.block_bytes(), f.block_elems());
        let mut bytes: Vec<u8> = (0..rows * cols / be * bb)
            .map(|i| ((i as u32).wrapping_add(seed).wrapping_mul(2_654_435_761)).rotate_right(13) as u8)
            .collect();
        for (bi, blk) in bytes.chunks_exact_mut(bb).enumerate() {
            let d = half::f16::from_f32(0.01 + 0.001 * (bi % 7) as f32).to_le_bytes();
            let m = half::f16::from_f32(0.004).to_le_bytes();
            match fmt {
                "q6_k" | "q3_k" => blk[bb - 2..].copy_from_slice(&d),
                "q2_k" => {
                    blk[80..82].copy_from_slice(&d);
                    blk[82..84].copy_from_slice(&m);
                }
                "mxfp4" => blk[0] = 118 + (bi % 9) as u8,
                "q4_k" | "q5_k" | "q4_1" | "q5_1" => {
                    blk[..2].copy_from_slice(&d);
                    blk[2..4].copy_from_slice(&m);
                }
                _ => blk[..2].copy_from_slice(&d),
            }
        }
        QWeight { name: format!("w-{fmt}"), format: f, rows, cols, host: SharedBytes::from_vec(bytes), device: None, ternary: false }
    }

    fn check(fmts: &[&str], rows: &[usize], cols: usize, tokens: usize) {
        konyok_core::link_plugins!(konyok_format_kquant);
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let ctx = KernelCtx { caps, numerics: NumericsProfile::F32 };
        let kq = QMatmulRegistry::require("qmatmul_msl_kq").unwrap();
        let reference = QMatmulRegistry::require("qmatmul_reference").unwrap();
        let ws: Vec<QWeight> = fmts
            .iter()
            .zip(rows)
            .enumerate()
            .map(|(i, (f, &r))| kq.prepare(weight(f, r, cols, 17 * i as u32), &dev).unwrap())
            .collect();
        let xs: Vec<f32> = (0..tokens * cols).map(|i| ((i * 31 % 97) as f32 - 48.0) / 50.0).collect();
        let x = || Tensor::<2>::from_data(TensorData::new(xs.clone(), [tokens, cols]), &dev);
        let host = |t: Tensor<2>| t.into_data().try_into_vec_as::<f32>().unwrap();
        let refs: Vec<(&QWeight, Option<&Tensor<2>>)> = ws.iter().map(|w| (w, None)).collect();
        let products = with_ranking(Ranking::First, || kq.matmul_many_prepared(&refs, x(), &ctx)).unwrap();
        let got: Vec<Vec<f32>> = products.into_iter().map(host).collect();
        let rel = if tokens <= konyok_quant::cube::kq::GEMV_MAX_TOKENS { 1e-5 } else { 2.0 * 2f32.powi(-10) };
        for (w, g) in ws.iter().zip(&got) {
            let want = host(reference.matmul(w, x(), &ctx).unwrap());
            let dense = konyok_quant::dense::decode_dense(w).unwrap();
            let mut worst = 0f32;
            for (i, r) in want.iter().enumerate() {
                let (t, row) = (i / w.rows, i % w.rows);
                let mag: f32 = (0..cols).map(|c| (dense[row * cols + c] * xs[t * cols + c]).abs()).sum();
                let err = (g[i] - r).abs() / mag.max(1e-6);
                worst = worst.max(err);
                assert!(err <= rel, "{} t{tokens} [{t},{row}] {} vs {r} (mag {mag})", w.format.id(), g[i]);
            }
            eprintln!("{} {}x{cols} t{tokens}: worst rel err {worst:.3e}", w.format.id(), w.rows);
        }
    }

    /// The formats of the MoE mixes (DeepSeek V4.1 Flash, Hy4, Gemma-4) through the generic
    /// chunk kernels.
    const GEN: [&str; 14] = [
        "q2_k", "q3_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_nl", "iq4_xs", "q4_0", "q4_1", "q5_0", "q5_1",
        "mxfp4",
    ];

    #[test]
    fn gemv_generic_formats() {
        for f in GEN {
            check(&[f], &[37], 1024, 1);
            check(&[f], &[8], 2304, 3);
        }
        check(&["iq3_xxs", "iq3_s", "q3_k"], &[40, 17, 64], 768, 1);
        check(&["iq2_xxs", "mxfp4"], &[9, 70], 512, 2);
    }

    #[test]
    fn gemm_generic_formats() {
        for f in GEN {
            check(&[f], &[100], 1024, 70);
        }
        check(&["iq2_s", "iq3_xxs", "q8_0"], &[130, 64, 64], 768, 129);
    }

    #[test]
    fn gemv_single_formats() {
        for f in ["q4_k", "q5_k", "q6_k", "q8_0"] {
            check(&[f], &[37], 1024, 1);
            check(&[f], &[8], 512, 3);
        }
    }

    /// DeepSeek V4.1 Flash's Q8_0 (K split over the simdgroups), Q6_K and Q3_K GEMVs on its row
    /// lengths, odd row counts (partial tiles), 1 and 3 tokens.
    #[test]
    fn gemv_deepseek_formats() {
        check(&["q8_0"], &[37], 5120, 1);
        check(&["q8_0"], &[5], 1280, 3);
        check(&["q8_0"], &[3], 8192, 1);
        check(&["q6_k"], &[19], 6144, 1);
        check(&["q6_k"], &[7], 6144, 2);
        check(&["q3_k"], &[37], 5120, 1);
        check(&["q3_k"], &[9], 2304, 3);
        check(&["q8_0", "q6_k", "q3_k"], &[33, 9, 21], 2304, 1);
        check(&["q8_0", "q8_0"], &[2304, 3], 5120, 2);
    }

    /// The fused up + gate + SwiGLU GEMV (`matmul_swiglu_prepared`), K-split (Q8_0 + Q8_0, the
    /// DeepSeek shared expert) and mixed, against `silu(g) · u` of the reference matmuls.
    #[test]
    fn swiglu_gemv_formats() {
        konyok_core::link_plugins!(konyok_format_kquant);
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let ctx = KernelCtx { caps, numerics: NumericsProfile::F32 };
        let kq = QMatmulRegistry::require("qmatmul_msl_kq").unwrap();
        let reference = QMatmulRegistry::require("qmatmul_reference").unwrap();
        let host = |t: Tensor<2>| t.into_data().try_into_vec_as::<f32>().unwrap();
        for (fu, fg, rows, cols) in [("q8_0", "q8_0", 37, 5120), ("q8_0", "q6_k", 21, 2304), ("q3_k", "q3_k", 9, 2304)] {
            let up = kq.prepare(weight(fu, rows, cols, 3), &dev).unwrap();
            let gate = kq.prepare(weight(fg, rows, cols, 5), &dev).unwrap();
            let xs: Vec<f32> = (0..cols).map(|i| ((i * 31 % 97) as f32 - 48.0) / 50.0).collect();
            let x = || Tensor::<2>::from_data(TensorData::new(xs.clone(), [1, cols]), &dev);
            let fused = with_ranking(Ranking::First, || kq.matmul_swiglu_prepared(&up, &gate, x(), &ctx));
            let got = host(fused.unwrap().expect("fused GEMV"));
            let u = host(reference.matmul(&up, x(), &ctx).unwrap());
            let g = host(reference.matmul(&gate, x(), &ctx).unwrap());
            let mut worst = 0f32;
            for r in 0..rows {
                let want = g[r] / (1.0 + (-g[r]).exp()) * u[r];
                let err = (got[r] - want).abs() / want.abs().max(1e-3);
                worst = worst.max(err);
                assert!(err <= 1e-4, "{fu}+{fg} row {r}: {} vs {want}", got[r]);
            }
            eprintln!("swiglu {fu}+{fg} {rows}x{cols}: worst rel err {worst:.3e}");
        }
    }

    #[test]
    fn gemv_mixed_group() {
        check(&["q4_k", "q6_k", "q8_0"], &[40, 17, 64], 768, 1);
        check(&["q5_k", "q4_k"], &[9, 70], 512, 2);
    }

    #[test]
    fn gemm_single_formats() {
        for f in ["q4_k", "q5_k", "q6_k", "q8_0"] {
            check(&[f], &[100], 1024, 70);
        }
    }

    #[test]
    fn gemm_mixed_group() {
        check(&["q4_k", "q6_k", "q8_0"], &[130, 64, 64], 768, 129);
    }
}

konyok_backend::with_cube! {
    /// GEMV bandwidth per format and decode shape (ignored; `--ignored --nocapture` under the
    /// bench lock): one token, `iters` back-to-back launches, then one read-back.
    #[test]
    #[ignore]
    fn gemv_bandwidth() {
        konyok_core::link_plugins!(konyok_format_kquant);
        let Ok((dev, caps)) = konyok_backend::open_with_caps(&"metal:0".parse().unwrap()) else { return };
        let ctx = KernelCtx { caps, numerics: NumericsProfile::F32 };
        let kq = QMatmulRegistry::require("qmatmul_msl_kq").unwrap();
        let shapes: Vec<(&str, usize, usize)> = std::env::var("KQ_SHAPES")
            .ok()
            .map(|v| {
                v.split(';')
                    .map(|s| {
                        let p: Vec<&str> = s.split(',').collect();
                        (Box::leak(p[0].to_string().into_boxed_str()) as &str, p[1].parse().unwrap(), p[2].parse().unwrap())
                    })
                    .collect()
            })
            .unwrap_or_else(|| {
                vec![
                    ("q4_k", 17408, 5120),
                    ("q4_k", 5120, 17408),
                    ("q4_k", 10240, 5120),
                    ("q6_k", 17408, 5120),
                    ("q6_k", 5120, 6144),
                    ("q6_k", 248320, 5120),
                    ("q8_0", 5120, 6144),
                    ("q8_0", 1024, 5120),
                    ("q5_k", 5120, 17408),
                ]
            });
        let copies: usize = std::env::var("KQ_COPIES").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let tokens: usize = std::env::var("KQ_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        for (f, rows, cols) in shapes {
            let ws: Vec<QWeight> = (0..copies).map(|i| kq.prepare(weight(f, rows, cols, 1 + 17 * i as u32), &dev).unwrap()).collect();
            let w = &ws[0];
            let xs: Vec<f32> = (0..cols * tokens).map(|i| ((i * 31 % 97) as f32 - 48.0) / 50.0).collect();
            let x = Tensor::<2>::from_data(TensorData::new(xs, [tokens, cols]), &dev);
            let run = |n: usize| {
                let t0 = std::time::Instant::now();
                let mut last = None;
                for i in 0..n {
                    last = Some(kq.matmul(&ws[i % copies], x.clone(), &ctx).unwrap());
                }
                let _ = last.unwrap().into_data();
                t0.elapsed().as_secs_f64() / n as f64
            };
            run(2 * copies);
            let iters = ((2e9 / w.host.len() as f64).clamp(20.0, 2000.0) as usize).div_ceil(copies) * copies;
            let s = run(iters);
            eprintln!("{f} {rows}x{cols} t{tokens}: {:.1} us  {:.0} GB/s", s * 1e6, w.host.len() as f64 / s / 1e9);
        }
    }
}
