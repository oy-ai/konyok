// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 26B-A4B decode GEMVs (Q8_0 attention and dense FFN weights, hidden 2816, global layers
//! with 2 KV heads of 512: k = 1024 rows): every tuning candidate of every shape the model runs
//! finishes and matches the f64 dot, and the cold tuner picks one for each. The first forward of
//! that model on Apple M-series hung inside the cold tuner (`konyok-kq-cube-gemv`, a key no other model has);
//! this is the kernel-level repro, without a server. Each launch is synced on its own and
//! announced on stderr first, so a hang names its candidate. `G4_ONLY=rows,k,tokens[,candidate]`
//! runs one shape (one candidate) per process. Metal only (skips elsewhere).

use super::*;
use burn::tensor::{Int, Tensor as BTensor, TensorData};
use burn_cubecl::CubeBackend;
use std::io::Write;

/// (rows, k) of every Q8_0 GEMV of Gemma 4 26B-A4B (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`).
const GEMMA_SHAPES: [(usize, usize); 9] = [
    (1024, 2816),
    (8192, 2816),
    (2816, 8192),
    (2048, 2816),
    (4096, 2816),
    (2816, 4096),
    (2112, 2816),
    (2816, 2112),
    (64, 2816),
];

fn metal() -> Option<(burn::tensor::Device, cubecl::client::Client)> {
    let dev = konyok_backend::open(&"metal:0".parse().ok()?).ok()?;
    let probe = BTensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
    let pc: CubeTensor = probe.try_into_primitive::<CubeBackend>().ok()?;
    plane_width(&pc.client)?;
    Some((dev, pc.client))
}

fn say(s: String) {
    let mut e = std::io::stderr().lock();
    let _ = writeln!(e, "{s}");
    let _ = e.flush();
}

/// `G4_ONLY=rows,k,tokens[,candidate]`.
fn only() -> Option<Vec<usize>> {
    let v = std::env::var("G4_ONLY").ok()?;
    Some(v.split(',').filter_map(|p| p.trim().parse().ok()).collect())
}

/// The weight and activations of one shape, uploaded, and the f64 reference.
struct Case {
    w: CubeTensor,
    x: CubeTensor,
    want: Vec<f64>,
    mag: Vec<f64>,
}

fn case(dev: &burn::tensor::Device, rng: &mut Rng, rows: usize, k: usize, tokens: usize) -> Case {
    let fmt = GemvFmt::Q8_0;
    let bytes = random_weight(rng, fmt, rows, k);
    let xv: Vec<f32> = (0..tokens * k).map(|_| rng.unit()).collect();
    let rb = fmt.row_bytes(k);
    let (mut want, mut mag) = (vec![0f64; tokens * rows], vec![0f64; tokens * rows]);
    for r in 0..rows {
        let weights = dequant_row(fmt, &bytes[r * rb..(r + 1) * rb]);
        for t in 0..tokens {
            for (c, &wv) in weights.iter().enumerate() {
                let v = wv * f64::from(xv[t * k + c]);
                want[t * rows + r] += v;
                mag[t * rows + r] += v.abs();
            }
        }
    }
    let w: CubeTensor = BTensor::<1, Int>::try_into_primitive::<CubeBackend>(
        super::super::upload_words(&bytes, dev),
    )
    .unwrap();
    let x = konyok_kernel::upload_f32(dev, xv, tokens, k).unwrap();
    Case { w, x, want, mag }
}

fn check(c: &Case, got: &[f32], what: &str, k: usize) {
    for (i, (&g, (&e, &m))) in got.iter().zip(c.want.iter().zip(&c.mag)).enumerate() {
        let tol = 4.0 * k as f64 * 2f64.powi(-24) * m + 1e-6;
        assert!(
            g.is_finite() && (f64::from(g) - e).abs() <= tol,
            "{what}: out[{i}] = {g}, want {e} (tol {tol})"
        );
    }
}

/// Every candidate of every Gemma 4 shape, one synced launch each (`[g4]` lines on stderr).
#[test]
fn gemma_every_candidate_finishes_and_matches() {
    let Some((dev, client)) = metal() else {
        eprintln!("no Metal device with a fixed plane width: skipped");
        return;
    };
    let plane_dim = plane_width(&client).unwrap();
    let cands = GemvCfg::candidates(GemvFmt::Q8_0, plane_dim, max_units(&client));
    say(format!("[g4] {} candidates", cands.len()));
    let only = only();
    let shapes: Vec<(usize, usize, usize)> = match &only {
        Some(o) if o.len() >= 3 => vec![(o[0], o[1], o[2])],
        _ => GEMMA_SHAPES
            .iter()
            .flat_map(|&(r, k)| [1usize, 3, 8].map(|t| (r, k, t)))
            .collect(),
    };
    let mut rng = Rng(2026);
    for (rows, k, tokens) in shapes {
        let c = case(&dev, &mut rng, rows, k, tokens);
        let pick: Vec<&GemvCfg> = match only.as_ref().and_then(|o| o.get(3)) {
            Some(&i) => cands.get(i).into_iter().collect(),
            None => cands.iter().collect(),
        };
        for cfg in pick {
            say(format!("[g4] Q8_0 {rows}x{k} t{tokens} {cfg}"));
            let out = kernel_output(
                client.clone(),
                c.x.device.clone(),
                [tokens, rows].into(),
                DType::F32,
            );
            gemv_with(*cfg, GemvFmt::Q8_0, &c.w, &c.x, &out, rows, k, tokens).unwrap();
            let got = konyok_kernel::read_f32(out).unwrap();
            check(&c, &got, &format!("{rows}x{k} t{tokens} {cfg}"), k);
        }
    }
}

/// The cold tuner itself (stamped timing, cold copies) on the Gemma 4 shapes, as the first decode
/// runs it: `gemv` with no forced shape.
#[test]
fn gemma_cold_tuner_picks_every_shape() {
    let Some((dev, _client)) = metal() else {
        eprintln!("no Metal device with a fixed plane width: skipped");
        return;
    };
    if !cold_tune_on() || !super::super::universal::tune_on() {
        eprintln!("cold tuning is off in this environment: skipped");
        return;
    }
    let shapes: Vec<(usize, usize, usize)> = match only() {
        Some(o) if o.len() >= 3 => vec![(o[0], o[1], o[2])],
        _ => GEMMA_SHAPES
            .iter()
            .flat_map(|&(r, k)| [1usize, 2, 8].map(|t| (r, k, t)))
            .collect(),
    };
    let mut rng = Rng(4);
    for (rows, k, tokens) in shapes {
        let c = case(&dev, &mut rng, rows, k, tokens);
        say(format!("[g4] tune Q8_0 {rows}x{k} t{tokens}"));
        let out = with_cfg(None, || gemv(GemvFmt::Q8_0, &c.w, &c.x, rows, k, tokens)).unwrap();
        let got = konyok_kernel::read_f32(out).unwrap();
        check(&c, &got, &format!("tuned {rows}x{k} t{tokens}"), k);
    }
}
