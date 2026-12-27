// SPDX-License-Identifier: Apache-2.0

//! konyok-quant's portable MoE kernels (`cube::moe_cube`, the Vulkan path) on k-quant and Q8_0 expert
//! banks against host references: the decoders bit for bit (up to one fused rounding), the router
//! exactly (ids) / to f32 rounding (weights), the decode GEMV-id modes and the prefill GEMM-id
//! chain within the f32 / half bounds. Runs on `KONYOK_TEST_DEVICE` (default: `metal:0`, then
//! `vulkan:0`; on Metal the portable kernels are forced in place of the MSL ones); elsewhere it
//! returns early.
#![allow(clippy::unwrap_used)]

/// Group `kquant.test` (6Kf9): this test's device. Env only (E3); defined here, its only reader.
#[derive(Debug, Clone, PartialEq, konyok_config::Knobs)]
#[knobs(section = "kquant.test")]
pub struct TestKnobs {
    /// Device of these tests (unset = `metal:0`, then `vulkan:0`).
    #[knob(env_only, legacy = "KONYOK_TEST_DEVICE", rule = "parse")]
    pub device: Option<String>,
}

/// The process's `kquant.test`.
#[allow(dead_code)]
fn knobs() -> &'static TestKnobs {
    konyok_config::section::<TestKnobs>()
}

#[test]
fn knob_vectors() {
    let tsv = include_str!("../../../tools/gates/knobs/konyok-format-kquant.fields.tsv");
    konyok_config::testing::check_tsv(tsv).unwrap();
}

konyok_backend::with_cube! {
    use burn::tensor::{Int, Tensor, TensorData};
    use konyok_core::SharedBytes;
    use konyok_quant::cube::moe::{self, DeviceBank};
    use konyok_quant::{QWeight, QuantRegistry};

    fn device() -> Option<burn::tensor::Device> {
        konyok_core::link_plugins!(konyok_format_kquant);
        let specs: Vec<String> = match knobs().device.clone() {
            Some(s) => vec![s],
            None => vec!["metal:0".into(), "vulkan:0".into()],
        };
        for s in specs {
            if let Ok(d) = konyok_backend::open(&s.parse().unwrap()) {
                eprintln!("device {s}");
                return Some(d);
            }
        }
        eprintln!("no GPU device: skipped");
        None
    }

    /// Pseudo-random blocks with sane scales (as metal_kq.rs).
    fn bytes(fmt: &str, n_blocks: usize, seed: u32) -> Vec<u8> {
        let f = QuantRegistry::require(fmt).unwrap();
        let bb = f.block_bytes();
        let mut b: Vec<u8> = (0..n_blocks * bb)
            .map(|i| ((i as u32).wrapping_add(seed).wrapping_mul(2_654_435_761)).rotate_right(13) as u8)
            .collect();
        for (bi, blk) in b.chunks_exact_mut(bb).enumerate() {
            let d = half::f16::from_f32(0.01 + 0.001 * (bi % 7) as f32).to_le_bytes();
            match fmt {
                "q6_k" => blk[bb - 2..].copy_from_slice(&d),
                "q8_0" => blk[..2].copy_from_slice(&d),
                _ => {
                    blk[..2].copy_from_slice(&d);
                    blk[2..4].copy_from_slice(&half::f16::from_f32(0.004).to_le_bytes());
                }
            }
        }
        b
    }

    struct Bank {
        fmt: &'static str,
        n_expert: usize,
        rows: usize,
        cols: usize,
        host: Vec<u8>,
        dense: Vec<f32>,
        dev: DeviceBank,
    }

    fn bank(fmt: &'static str, n_expert: usize, rows: usize, cols: usize, seed: u32, dev: &burn::tensor::Device) -> Bank {
        let f = QuantRegistry::require(fmt).unwrap();
        let host = bytes(fmt, n_expert * rows * cols / f.block_elems(), seed);
        let w = QWeight { name: fmt.into(), format: f, rows: n_expert * rows, cols, host: SharedBytes::from_vec(host.clone()), device: None, ternary: false };
        let dense = konyok_quant::dense::decode_dense(&w).unwrap();
        let dbank = DeviceBank::upload(f, &SharedBytes::from_vec(host.clone()), n_expert, rows, cols, dev).unwrap().unwrap();
        Bank { fmt, n_expert, rows, cols, host, dense, dev: dbank }
    }

    fn xs(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| (((i + seed) * 31 % 97) as f32 - 48.0) / 50.0).collect()
    }

    fn host(t: Tensor<2>) -> Vec<f32> {
        t.into_data().try_into_vec_as::<f32>().unwrap()
    }

    /// f64 dot of expert e's row r with x, and Σ|w·x|.
    fn dot(b: &Bank, e: usize, r: usize, x: &[f32]) -> (f64, f64) {
        let row = &b.dense[(e * b.rows + r) * b.cols..(e * b.rows + r + 1) * b.cols];
        let s = row.iter().zip(x).map(|(&a, &v)| f64::from(a) * f64::from(v)).sum();
        let m = row.iter().zip(x).map(|(&a, &v)| (f64::from(a) * f64::from(v)).abs()).sum();
        (s, m)
    }

    fn silu(v: f64) -> f64 {
        v / (1.0 + (-v).exp())
    }

    /// Softmax → top-k (lowest id on ties) → renormalised weights (the plugin's `route_host`).
    fn route_host(lg: &[f32], e: usize, k: usize) -> (Vec<usize>, Vec<f32>) {
        let mut ids = Vec::new();
        let mut wts = Vec::new();
        for row in lg.chunks(e) {
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = row.iter().map(|&v| (v - m).exp()).collect();
            let s: f32 = p.iter().sum();
            let p: Vec<f32> = p.iter().map(|v| v * (1.0 / s)).collect();
            let mut idx: Vec<usize> = (0..e).collect();
            idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
            let sum: f32 = idx[..k].iter().map(|&i| p[i]).sum();
            for &i in &idx[..k] {
                ids.push(i);
                wts.push(p[i] / sum.max(6.103_515_6e-5));
            }
        }
        (ids, wts)
    }

    fn ids_tensor(ids: &[usize], t: usize, k: usize, dev: &burn::tensor::Device) -> Tensor<2, Int> {
        let v: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
        Tensor::<2, Int>::from_data(TensorData::new(v, [t, k]), dev)
    }

    fn tensor(v: Vec<f32>, shape: [usize; 2], dev: &burn::tensor::Device) -> Tensor<2> {
        Tensor::<2>::from_data(TensorData::new(v, shape), dev)
    }

    #[test]
    fn decoders_match_ggml() {
        let Some(dev) = device() else { return };
        moe::with_portable(true, || {
            for (fmt, cols) in [("q4_k", 512usize), ("q5_k", 512), ("q6_k", 768), ("q8_0", 96)] {
                let b = bank(fmt, 3, 5, cols, 7, &dev);
                let got = moe::decode_probe(&b.dev).unwrap();
                assert_eq!(got.len(), b.dense.len());
                let mut worst = 0f32;
                for (i, (&g, &w)) in got.iter().zip(&b.dense).enumerate() {
                    let tol = 4.0 * f32::EPSILON * (w.abs() + 1.0);
                    assert!((g - w).abs() <= tol, "{fmt} value {i}: {g} vs {w}");
                    worst = worst.max((g - w).abs());
                }
                eprintln!("{fmt}: {} values, worst |d| {worst:e}", got.len());
                let _ = (&b.host, b.fmt, b.n_expert);
            }
        });
    }

    #[test]
    fn route_matches_host() {
        let Some(dev) = device() else { return };
        moe::with_portable(true, || {
            for (t, e, k) in [(5usize, 256usize, 8usize), (3, 64, 4), (2, 512, 8), (1, 40, 3)] {
                let mut lg = xs(t * e, 3);
                for (i, v) in lg.iter_mut().enumerate() {
                    *v = *v * 3.0 + ((i * 7919) % 13) as f32 * 0.37;
                }
                lg[1] = lg[0];
                let r = moe::route(&tensor(lg.clone(), [t, e], &dev), k, true, 0.0).unwrap().unwrap();
                let ids: Vec<i32> = r.ids.into_data().try_into_vec::<i32>().unwrap();
                let w = host(r.weights);
                let (hi, hw) = route_host(&lg, e, k);
                for i in 0..t * k {
                    assert_eq!(ids[i] as usize, hi[i], "t{t} e{e} k{k} slot {i}");
                    assert!((w[i] - hw[i]).abs() <= 2e-6 * hw[i].abs().max(1e-3), "weight {i}: {} vs {}", w[i], hw[i]);
                }
            }
        });
    }

    /// Decode: plain and SwiGLU GEMV-id over the bank, then the down + combine GEMV with the gated
    /// shared expert (Q8_0), against f64 references.
    #[test]
    fn gemv_id_modes() {
        let Some(dev) = device() else { return };
        moe::with_portable(true, || {
            for (fu, fg, fd) in [("q4_k", "q4_k", "q5_k"), ("q5_k", "q5_k", "q6_k"), ("q6_k", "q4_k", "q8_0")] {
                let (ne, ff, emb, k) = (6usize, 512usize, 768usize, 3usize);
                let up = bank(fu, ne, ff, emb, 1, &dev);
                let gate = bank(fg, ne, ff, emb, 2, &dev);
                let down = bank(fd, ne, emb, ff, 3, &dev);
                for t in [1usize, 3] {
                    let x = xs(t * emb, 5);
                    let ids: Vec<usize> = (0..t * k).map(|i| (i * 5 + 1) % ne).collect();
                    let it = ids_tensor(&ids, t, k, &dev);
                    let got = host(moe::gemv_id(&up.dev, None, &tensor(x.clone(), [t, emb], &dev), &it, k).unwrap());
                    let mid = host(moe::gemv_id(&up.dev, Some(&gate.dev), &tensor(x.clone(), [t, emb], &dev), &it, k).unwrap());
                    let mut midh = vec![0f32; t * k * ff];
                    for z in 0..t * k {
                        let xr = &x[(z / k) * emb..(z / k + 1) * emb];
                        for r in 0..ff {
                            let (u, mu) = dot(&up, ids[z], r, xr);
                            let (g, mg) = dot(&gate, ids[z], r, xr);
                            let p = got[z * ff + r];
                            assert!((f64::from(p) - u).abs() <= 1e-5 * mu.max(1e-6), "{fu} plain z{z} r{r}: {p} vs {u}");
                            let want = silu(g) * u;
                            let tol = 1e-5 * (mu * (silu(g).abs() + 1.0) + mg * u.abs()).max(1e-6);
                            let m = mid[z * ff + r];
                            assert!((f64::from(m) - want).abs() <= tol, "{fu}/{fg} swiglu z{z} r{r}: {m} vs {want}");
                            midh[z * ff + r] = m;
                        }
                    }
                    let shw = bank("q8_0", 1, emb, ff, 9, &dev);
                    let fmt = QuantRegistry::require("q8_0").unwrap();
                    let sw = QWeight {
                        name: "shexp".into(),
                        format: fmt,
                        rows: emb,
                        cols: ff,
                        host: SharedBytes::from_vec(shw.host.clone()),
                        device: Some(konyok_quant::cube::upload_words(&shw.host, &dev)),
                        ternary: false,
                    };
                    let smid = xs(t * ff, 11);
                    let gl: Vec<f32> = (0..t).map(|i| 0.3 - 0.5 * i as f32).collect();
                    let wts: Vec<f32> = (0..t * k).map(|i| 0.2 + 0.1 * (i % 4) as f32).collect();
                    let route = moe::Route { ids: it.clone(), weights: tensor(wts.clone(), [t, k], &dev), k };
                    let midt = tensor(midh.clone(), [t * k, ff], &dev);
                    let smt = tensor(smid.clone(), [t, ff], &dev);
                    let glt = tensor(gl.clone(), [t, 1], &dev);
                    let sh = moe::SharedDown { weight: &sw, mid: &smt, gate: &glt };
                    let out = host(moe::down_combine(&down.dev, &midt, &route, Some(sh)).unwrap().unwrap());
                    for tt in 0..t {
                        for r in 0..emb {
                            let mut want = 0f64;
                            let mut mag = 0f64;
                            for s in 0..k {
                                let z = tt * k + s;
                                let (d, md) = dot(&down, ids[z], r, &midh[z * ff..(z + 1) * ff]);
                                want += f64::from(wts[z]) * d;
                                mag += f64::from(wts[z]) * md;
                            }
                            let (d, md) = dot(&shw, 0, r, &smid[tt * ff..(tt + 1) * ff]);
                            let gs = 1.0 / (1.0 + (-f64::from(gl[tt])).exp());
                            want += gs * d;
                            mag += gs * md;
                            let o = f64::from(out[tt * emb + r]);
                            assert!((o - want).abs() <= 1e-5 * mag.max(1e-6), "{fd} down t{tt} r{r}: {o} vs {want}");
                        }
                    }
                    eprintln!("{fu}/{fg}/{fd} t{t}: gemv-id modes ok");
                }
            }
        });
    }

    /// Dense Q8_0 through `qmatmul_cube` where the universal kernels are selected: the GEMM (and
    /// with `KONYOK_Q8_UNI=gemm,gemv` the GEMV) on the portable `moe_cube` kernels, vs the f64 dot.
    #[test]
    fn dense_q8_on_the_portable_kernels() {
        use konyok_quant::QMatmulRegistry;
        use konyok_quant::cube::universal;
        let Some(dev) = device() else { return };
        let caps = konyok_backend::BackendCaps { cubecl_kernels: true, ..Default::default() };
        let ctx = konyok_ops::kernel::KernelCtx { caps, numerics: konyok_ops::NumericsProfile::F32 };
        let cube = QMatmulRegistry::require("qmatmul_cube").unwrap();
        universal::with_selected(universal::UniSelect::All, || {
            for (rows, cols, t) in [(192usize, 512usize, 70usize), (64, 2048, 9), (128, 1024, 1), (64, 512, 3)] {
                let b = bank("q8_0", 1, rows, cols, 31, &dev);
                let w = QWeight { name: "q8".into(), format: QuantRegistry::require("q8_0").unwrap(), rows, cols, host: SharedBytes::from_vec(b.host.clone()), device: None, ternary: false };
                let w = cube.prepare(w, &dev).unwrap();
                let x = xs(t * cols, 2);
                let got = host(cube.matmul(&w, tensor(x.clone(), [t, cols], &dev), &ctx).unwrap());
                let rel = if t > 8 { 4.0 * 2f64.powi(-10) } else { 1e-5 };
                for tt in 0..t {
                    for r in 0..rows {
                        let (d, m) = dot(&b, 0, r, &x[tt * cols..(tt + 1) * cols]);
                        let e = (f64::from(got[tt * rows + r]) - d).abs() / m.max(1e-6);
                        assert!(e <= rel, "q8 {rows}x{cols} t{t} [{tt},{r}]: {e:e}");
                    }
                }
            }
        });
    }

    /// The register-tiled plain GEMM (`plain_gemm_reg`, `KONYOK_PLAIN_GEMM=reg`) is bit-identical to
    /// the 16 × 16 tiled one (`KONYOK_PLAIN_GEMM=tiled16`): the same fma chain per output (F32
    /// profile, f32 weights).
    #[test]
    fn plain_gemm_reg_matches_tiled() {
        use konyok_quant::QMatmulRegistry;
        let Some(dev) = device() else { return };
        let caps = konyok_backend::BackendCaps { cubecl_kernels: true, ..Default::default() };
        let ctx = konyok_ops::kernel::KernelCtx { caps, numerics: konyok_ops::NumericsProfile::F32 };
        let plain = QMatmulRegistry::require("qmatmul_plain_cube").unwrap();
        for (rows, cols, t) in [(256usize, 2048usize, 77usize), (32, 2048, 9), (100, 300, 130), (1, 2048, 64)] {
            let wv = xs(rows * cols, 5);
            let hb: Vec<u8> = wv.iter().flat_map(|v| (v * 0.37).to_le_bytes()).collect();
            let w = QWeight { name: "f32".into(), format: QuantRegistry::require("f32").unwrap(), rows, cols, host: SharedBytes::from_vec(hb), device: None, ternary: false };
            let w = plain.prepare(w, &dev).unwrap();
            let x = xs(t * cols, 3);
            let run = |mode: &'static str| {
                konyok_quant::cube::plain::with_gemm(mode, || host(plain.matmul(&w, tensor(x.clone(), [t, cols], &dev), &ctx).unwrap()))
            };
            let a = run("tiled16");
            let b = run("reg");
            let diff = a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            assert_eq!(diff, 0, "plain {rows}x{cols} t{t}: {diff} outputs differ");
        }
    }

    /// Dense kernels of the decode / prefill hot path on a Qwen3.6 layer's shapes (ignored: a
    /// bench): Q8_0 GEMM t512 (portable GEMM-id, `KONYOK_Q8_CTILE`), Q8_0 GEMV t1, F32 router GEMM t512.
    #[test]
    #[ignore]
    fn moe_bench_dense() {
        use konyok_quant::QMatmulRegistry;
        use konyok_quant::cube::universal;
        let Some(dev) = device() else { return };
        let caps = konyok_backend::BackendCaps { cubecl_kernels: true, ..Default::default() };
        let ctx = konyok_ops::kernel::KernelCtx { caps, numerics: konyok_ops::NumericsProfile::F32 };
        let cube = QMatmulRegistry::require("qmatmul_cube").unwrap();
        let plain = QMatmulRegistry::require("qmatmul_plain_cube").unwrap();
        let time = |f: &dyn Fn() -> Tensor<2>, n: usize| {
            let _ = f().device().sync();
            let t0 = std::time::Instant::now();
            let mut last = None;
            for _ in 0..n { last = Some(f()); }
            let _ = last.unwrap().device().sync();
            t0.elapsed().as_secs_f64() / n as f64
        };
        universal::with_selected(universal::UniSelect::All, || {
            for (rows, cols) in [(8192usize, 2048usize), (2048, 4096), (248320, 2048)] {
                let b = bytes("q8_0", rows * cols / 32, 9);
                let w = QWeight { name: "q8".into(), format: QuantRegistry::require("q8_0").unwrap(), rows, cols, host: SharedBytes::from_vec(b), device: None, ternary: false };
                let w = cube.prepare(w, &dev).unwrap();
                for t in [512usize, 1] {
                    if rows > 100_000 && t > 1 { continue; }
                    let x = tensor(xs(t * cols, 2), [t, cols], &dev);
                    let n = if t == 1 { 200 } else { 10 };
                    let s = time(&|| cube.matmul(&w, x.clone(), &ctx).unwrap(), n);
                    if t == 1 {
                        eprintln!("gemv-id dense q8_0 {rows}x{cols} t1: {:.1} us, {:.0} GB/s", s * 1e6, (rows * cols / 32 * 34) as f64 / s / 1e9);
                    } else {
                        eprintln!("gemm-id dense q8_0 {rows}x{cols} t{t}: {:.0} us, {:.2} TFLOPS", s * 1e6, 2.0 * (t * rows * cols) as f64 / s / 1e12);
                    }
                }
            }
        });
        let (rows, cols, t) = (256usize, 2048usize, 512usize);
        let hb: Vec<u8> = xs(rows * cols, 5).iter().flat_map(|v| (v * 0.37).to_le_bytes()).collect();
        let w = QWeight { name: "f32".into(), format: QuantRegistry::require("f32").unwrap(), rows, cols, host: SharedBytes::from_vec(hb), device: None, ternary: false };
        let w = plain.prepare(w, &dev).unwrap();
        let x = tensor(xs(t * cols, 2), [t, cols], &dev);
        let s = time(&|| plain.matmul(&w, x.clone(), &ctx).unwrap(), 10);
        eprintln!("gemm-id plain f32 {rows}x{cols} t{t}: {:.0} us, {:.2} TFLOPS", s * 1e6, 2.0 * (t * rows * cols) as f64 / s / 1e12);
    }

    /// Prefill chain: route → device buckets → GEMM-id (up, gate; rows read through the grouped
    /// order) → SwiGLU → GEMM-id (down) → combine with the shared expert, against the f64 chain on
    /// the same routing, within the half bound (operands rounded to half: ~2·2⁻¹⁰ of Σ|w·x| per
    /// GEMM, the second GEMM also sees the first one's error).
    #[test]
    fn gemm_id_chain() {
        gemm_id_chain_on(true);
    }

    /// [`gemm_id_chain`] on the hand-written MSL kernels (on Metal): the tensor-op GEMM-id where
    /// the GPU has tensor ops, the simdgroup 8×8 one on the Metal 3 path (M1–M4, or
    /// `CUBECL_METAL_TENSOR_OPS=0`).
    #[test]
    fn gemm_id_chain_msl() {
        gemm_id_chain_on(false);
    }

    fn gemm_id_chain_on(portable: bool) {
        let Some(dev) = device() else { return };
        moe::with_portable(portable, || {
            let (ne, ff, emb, k) = (8usize, 256usize, 512usize, 3usize);
            for (fu, fd, t) in [("q4_k", "q5_k", 70usize), ("q5_k", "q6_k", 33), ("q4_k", "q6_k", 200)] {
                let up = bank(fu, ne, ff, emb, 21, &dev);
                let gate = bank(fu, ne, ff, emb, 22, &dev);
                let down = bank(fd, ne, emb, ff, 23, &dev);
                let x = xs(t * emb, 1);
                let mut lg = xs(t * ne, 4);
                for (i, v) in lg.iter_mut().enumerate() {
                    *v *= 1.0 + (i % 5) as f32;
                }
                let route = moe::route(&tensor(lg.clone(), [t, ne], &dev), k, true, 0.0).unwrap().unwrap();
                let ids: Vec<usize> = route.ids.clone().into_data().try_into_vec::<i32>().unwrap().into_iter().map(|v| v as usize).collect();
                let wts = host(route.weights.clone());
                let b = moe::device_buckets(&route, ne).unwrap();
                let xt = tensor(x.clone(), [t, emb], &dev);
                let inp = moe::gemm_id_gather_dev(&xt, &b, ff).unwrap().unwrap();
                let (gu, gg) = moe::gemm_id_pair(&up.dev, &gate.dev, &inp).unwrap();
                let inp2 = moe::gemm_id_swiglu_dev(&gg, &gu, &b, emb).unwrap().unwrap();
                let yg = moe::gemm_id(&down.dev, &inp2).unwrap();
                if let Some(inp3) = moe::gemm_id_swiglu_pair(&up.dev, &gate.dev, &inp, &b).unwrap() {
                    let a = host(yg.clone());
                    let f = host(moe::gemm_id(&down.dev, &inp3).unwrap());
                    let diff = a.iter().zip(&f).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    assert_eq!(diff, 0, "{fu}/{fd} t{t}: fused pair differs in {diff} of {}", a.len());
                    eprintln!("{fu}/{fd} t{t}: fused gate/up pair bit-identical");
                }
                let sh = xs(t * emb, 8);
                let g: Vec<f32> = (0..t).map(|i| 0.1 * (i % 7) as f32 - 0.3).collect();
                let out = host(moe::combine_gathered(&yg, &b.inv, &route.weights, Some((&tensor(sh.clone(), [t, emb], &dev), &tensor(g.clone(), [t, 1], &dev)))).unwrap());
                let inv: Vec<usize> = b.inv.clone().into_data().try_into_vec::<i32>().unwrap().into_iter().map(|v| v as usize).collect();
                let gu_h = host(gu);
                let gg_h = host(gg);
                let yg_h = host(yg);
                let mut seen = vec![false; t * k];
                for &p in &inv {
                    assert!(!seen[p], "inv is not a permutation");
                    seen[p] = true;
                }
                let mode = konyok_quant::knobs::moe::get().int8;
                let int8 = mode == Some(true) || (mode != Some(false) && knobs().device.as_deref().is_some_and(|d| d.starts_with("vulkan")));
                let bound = if int8 { 0.05 } else { 4.0 * 2f64.powi(-10) };
                let mut worst = 0f64;
                for tt in 0..t {
                    let xr = &x[tt * emb..(tt + 1) * emb];
                    let mut acc = vec![0f64; emb];
                    let mut mag = vec![0f64; emb];
                    for s in 0..k {
                        let z = tt * k + s;
                        let e = ids[z];
                        let p = inv[z];
                        let mut mid = vec![0f32; ff];
                        for r in 0..ff {
                            let (u, mu) = dot(&up, e, r, xr);
                            let (gv, mg) = dot(&gate, e, r, xr);
                            let eu = (f64::from(gu_h[p * ff + r]) - u).abs() / mu.max(1e-6);
                            let eg = (f64::from(gg_h[p * ff + r]) - gv).abs() / mg.max(1e-6);
                            worst = worst.max(eu).max(eg);
                            assert!(eu <= bound && eg <= bound, "{fu} up/gate t{tt} s{s} r{r}: {eu:e} {eg:e}");
                            mid[r] = (silu(f64::from(gg_h[p * ff + r])) * f64::from(gu_h[p * ff + r])) as f32;
                        }
                        for r in 0..emb {
                            let (d, md) = dot(&down, e, r, &mid);
                            let ed = (f64::from(yg_h[p * emb + r]) - d).abs() / md.max(1e-6);
                            worst = worst.max(ed);
                            assert!(ed <= bound, "{fd} down t{tt} s{s} r{r}: {ed:e}");
                            acc[r] += f64::from(wts[z]) * f64::from(yg_h[p * emb + r]);
                            mag[r] += (f64::from(wts[z]) * f64::from(yg_h[p * emb + r])).abs();
                        }
                    }
                    let gs = 1.0 / (1.0 + (-f64::from(g[tt])).exp());
                    for r in 0..emb {
                        let want = acc[r] + gs * f64::from(sh[tt * emb + r]);
                        let o = f64::from(out[tt * emb + r]);
                        assert!((o - want).abs() <= 1e-5 * (mag[r] + 1.0), "combine t{tt} r{r}: {o} vs {want}");
                    }
                }
                eprintln!("{fu}/{fd} t{t} (portable {portable}, int8 {int8}): GEMM-id chain ok, worst {worst:.2e} of sum |w x|");
            }
        });
    }
}

konyok_backend::with_cube! {
    /// GEMM-id / GEMV-id timing on a Qwen3.6-35B-A3B layer (256 experts × 512 × 2048 Q4_K up,
    /// down 2048 × 512 Q5_K, top 8): `--ignored --nocapture`, `KONYOK_TEST_DEVICE`, `KONYOK_MOE_CTILE`.
    #[test]
    #[ignore]
    fn moe_bench() {
        use burn::tensor::{Tensor, TensorData};
        use konyok_core::SharedBytes;
        use konyok_quant::QuantRegistry;
        use konyok_quant::cube::moe::{self, DeviceBank};
        konyok_core::link_plugins!(konyok_format_kquant);
        let spec = knobs().device.clone().unwrap_or_else(|| "metal:0".into());
        let Ok(dev) = konyok_backend::open(&spec.parse().unwrap()) else { return };
        let (ne, ff, emb, k) = (256usize, 512usize, 2048usize, 8usize);
        let mk = |fmt: &str, rows: usize, cols: usize| {
            let f = QuantRegistry::require(fmt).unwrap();
            let n = ne * rows * cols / f.block_elems() * f.block_bytes();
            let mut b: Vec<u8> = (0..n).map(|i| ((i as u32).wrapping_mul(2_654_435_761)).rotate_right(13) as u8).collect();
            for blk in b.chunks_exact_mut(f.block_bytes()) {
                blk[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
                if fmt != "q6_k" { blk[2..4].copy_from_slice(&half::f16::from_f32(0.004).to_le_bytes()); }
            }
            DeviceBank::upload(f, &SharedBytes::from_vec(b), ne, rows, cols, &dev).unwrap().unwrap()
        };
        let up = mk("q4_k", ff, emb);
        let down = mk("q5_k", emb, ff);
        moe::with_portable(true, || {
            for t in [512usize, 1] {
                let x = Tensor::<2>::from_data(TensorData::new((0..t * emb).map(|i| ((i * 31 % 97) as f32 - 48.0) / 50.0).collect::<Vec<f32>>(), [t, emb]), &dev);
                let lg = Tensor::<2>::from_data(TensorData::new((0..t * ne).map(|i| ((i * 7919 % 1013) as f32) / 100.0).collect::<Vec<f32>>(), [t, ne]), &dev);
                let route = moe::route(&lg, k, true, 0.0).unwrap().unwrap();
                let sync = |y: Tensor<2>| { let _ = y.device().sync(); drop(y); };
                if t > 8 {
                    let b = moe::device_buckets(&route, ne).unwrap();
                    let inp = moe::gemm_id_gather_dev(&x, &b, ff).unwrap().unwrap();
                    let mid = Tensor::<2>::from_data(TensorData::new(vec![0.01f32; t * k * ff], [t * k, ff]), &dev);
                    let inp2 = moe::gemm_id_prepare_dev(&mid, &b, emb).unwrap();
                    if moe::gemm_id_swiglu_pair(&up, &up, &inp, &b).unwrap().is_some() {
                        let n = 10;
                        let t0 = std::time::Instant::now();
                        let mut last = None;
                        for _ in 0..n { last = moe::gemm_id_swiglu_pair(&up, &up, &inp, &b).unwrap(); }
                        drop(last);
                        let _ = dev.sync();
                        let s = t0.elapsed().as_secs_f64() / n as f64;
                        eprintln!("{spec} gemm-id gate+up+swiglu q4_k t{t}: {:.0} us, {:.2} TFLOPS", s * 1e6, 4.0 * (t * k * ff * emb) as f64 / s / 1e12);
                        let t0 = std::time::Instant::now();
                        let mut last2 = None;
                        for _ in 0..n { let (a, g) = moe::gemm_id_pair(&up, &up, &inp).unwrap(); last2 = moe::gemm_id_swiglu_dev(&g, &a, &b, emb).unwrap(); }
                        drop(last2);
                        let _ = dev.sync();
                        let s = t0.elapsed().as_secs_f64() / n as f64;
                        eprintln!("{spec} gemm-id pair + swiglu (2 launches) q4_k t{t}: {:.0} us", s * 1e6);
                    }
                    for (name, bank, i, kk, rows) in [("up q4_k", &up, &inp, emb, ff), ("down q5_k", &down, &inp2, ff, emb)] {
                        sync(moe::gemm_id(bank, i).unwrap());
                        let n = 10;
                        let t0 = std::time::Instant::now();
                        let mut last = None;
                        for _ in 0..n { last = Some(moe::gemm_id(bank, i).unwrap()); }
                        sync(last.unwrap());
                        let s = t0.elapsed().as_secs_f64() / n as f64;
                        eprintln!("{spec} gemm-id {name} t{t}: {:.0} us, {:.2} TFLOPS", s * 1e6, 2.0 * (t * k * rows * kk) as f64 / s / 1e12);
                    }
                } else {
                    sync(moe::gemv_id(&up, Some(&up), &x, &route.ids, k).unwrap());
                    let n = 200;
                    let t0 = std::time::Instant::now();
                    let mut last = None;
                    for _ in 0..n { last = Some(moe::gemv_id(&up, Some(&up), &x, &route.ids, k).unwrap()); }
                    sync(last.unwrap());
                    let s = t0.elapsed().as_secs_f64() / n as f64;
                    let bytes = 2.0 * (k * ff * emb) as f64 * 144.0 / 256.0;
                    eprintln!("{spec} gemv-id swiglu q4_k t1: {:.1} us, {:.0} GB/s", s * 1e6, bytes / s / 1e9);
                }
            }
        });
    }
}
