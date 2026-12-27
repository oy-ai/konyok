// SPDX-License-Identifier: Apache-2.0

//! A focused probe of the quantised GEMM path: one shape, one token count — exactness against the
//! documented float order and speed. It exists so a kernel change can be measured in seconds
//! instead of a full model load; [`qgemm_pp`](../../konyok-testkit/examples/qgemm_pp.rs) stays the
//! broad bench (bonsai's whole shape list).
//!
//! Usage: `qgemm_probe <device> <rows> <cols> <tokens> [reps] [profile]`, e.g.
//! `qgemm_probe metal:0 5120 17408 91 15 f32`. `profile` is `f32` (default) or `ggml_cuda`.
//! Prints `median <us> us/call  <tmac> TMAC/s  <bit-exact>/<sampled> bit-exact` and exits non-zero
//! when an output leaves the E1 tolerance `|d| <= 1e-6 + 1e-5·|twin|`.

#![allow(clippy::print_stdout, clippy::expect_used, clippy::unwrap_used)]

konyok_backend::with_cube! {
mod probe {
    use burn::tensor::{Device, Tensor, TensorData};
    use konyok_backend::BackendCaps;
    use konyok_core::SharedBytes;
    use konyok_ops::{KernelCtx, NumericsProfile};
    use konyok_quant::act::quantize_q8_1_cuda;
    use konyok_quant::cube::{CubeCodec, CubeQMatmul, GemvKernel, order};
    use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight, QuantRegistry, row_bytes};
    use std::time::Instant;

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
            let d: u16 = 0x2400 + (rng.next() % 0x100) as u16;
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
        let _ = konyok_plugins::linked();
        let a: Vec<String> = std::env::args().collect();
        let spec = a.get(1).map_or("metal:0", String::as_str);
        let rows: usize = a.get(2).map_or("5120", String::as_str).parse().expect("rows");
        let cols: usize = a.get(3).map_or("17408", String::as_str).parse().expect("cols");
        let tokens: usize = a.get(4).map_or("91", String::as_str).parse().expect("tokens");
        let reps: usize = a.get(5).map_or("15", String::as_str).parse().expect("reps");
        let profile = match a.get(6).map_or("f32", String::as_str) {
            "ggml_cuda" => NumericsProfile::GgmlCuda,
            _ => NumericsProfile::F32,
        };
        let f32_threads: Option<u32> = a.get(7).map(|t| t.parse().expect("threads"));
        let (dev, caps): (Device, BackendCaps) =
            konyok_backend::open_with_caps(&spec.parse().expect("device")).expect("open");
        let cube = CubeQMatmul;
        assert!(
            QMatmulRegistry::get("qmatmul_cube").is_some(),
            "built with a cube runtime (e.g. --features metal)"
        );

        let mut rng = Rng(0x5eed_9e33);
        let w = random_weight(&mut rng, "pq2_0", rows, cols);
        let x = random_x(&mut rng, tokens * cols);
        let codec = CubeCodec::of(w.format).expect("cube codec");
        let rb = row_bytes(w.format, cols).expect("row bytes");
        let wb = w.host.as_slice();
        let wp = cube.prepare(w.clone(), &dev).expect("prepare");
        let ctx = KernelCtx { caps, numerics: profile };
        let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
        let run = || cube.matmul_with_threads(&wp, xt.clone(), &ctx, GemvKernel::Auto, f32_threads);
        let got = run().expect("matmul").try_to_vec_as::<f32>().expect("read back");

        let (mut exact, mut checked, mut worst, mut max_abs) = (0usize, 0usize, 0.0f64, 0.0f64);
        let mut ok = got.len() == rows * tokens;
        let (tr, tt) = (rows.min(64), tokens.min(16));
        for t in (0..tokens).step_by((tokens / tt.max(1)).max(1)) {
            let xr = &x[t * cols..(t + 1) * cols];
            let aq = quantize_q8_1_cuda(xr);
            for r in (0..rows).step_by((rows / tr.max(1)).max(1)) {
                let wr = &wb[r * rb..(r + 1) * rb];
                let want = match profile {
                    NumericsProfile::GgmlCuda => order::gemm_q8_row(codec, wr, &aq),
                    _ => order::gemm_f32_row(codec, wr, xr),
                };
                let g = got[t * rows + r];
                exact += usize::from(g.to_bits() == want.to_bits());
                checked += 1;
                let d = f64::from((g - want).abs());
                max_abs = max_abs.max(d);
                worst = worst.max(d / (1e-6 + 1e-5 * f64::from(want.abs())));
            }
        }
        ok &= worst <= 1.0;

        let _ = run().expect("warmup");
        dev.sync().expect("sync");
        let mut per_call = Vec::new();
        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = run().expect("timed");
            dev.sync().expect("sync");
            per_call.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        per_call.sort_by(f64::total_cmp);
        let median = per_call[per_call.len() / 2];
        let tmacs = (rows * cols * tokens) as f64 / median / 1e6;
        let thr = f32_threads.map_or_else(|| "auto".to_string(), |t| t.to_string());
        println!(
            "{spec} pq2_0 {rows}x{cols} t{tokens} {profile:?} thr{thr}: median {median:.1} us/call, \
             {tmacs:.2} TMAC/s, {exact}/{checked} bit-exact, max |d| {max_abs:.3e}, ok = {ok}"
        );

        if std::env::args().any(|a| a == "ref") {
            let wf = Tensor::<2>::from_data(
                TensorData::new(random_x(&mut rng, cols * rows), [cols, rows]),
                &dev,
            );
            let xf = Tensor::<2>::from_data(TensorData::new(x.clone(), [tokens, cols]), &dev);
            let _ = xf.clone().matmul(wf.clone());
            dev.sync().expect("sync");
            let mut ref_us = Vec::new();
            for _ in 0..reps {
                let t0 = Instant::now();
                let _ = xf.clone().matmul(wf.clone());
                dev.sync().expect("sync");
                ref_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            ref_us.sort_by(f64::total_cmp);
            let rm = ref_us[ref_us.len() / 2];
            let rt = (rows * cols * tokens) as f64 / rm / 1e6;
            println!(
                "{spec} f32-ref {rows}x{cols} t{tokens}: median {rm:.1} us/call, {rt:.2} TMAC/s \
                 ({:.2}x)", rt / tmacs
            );
        }
        if !ok {
            std::process::exit(1);
        }
    }
}
}

konyok_backend::with_cube! {
fn main() {
    probe::main();
}
}

konyok_backend::without_cube! {
fn main() {
    eprintln!("qgemm_probe needs a CubeCL runtime (e.g. --features metal)");
    std::process::exit(2);
}
}
