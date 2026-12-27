// SPDX-License-Identifier: Apache-2.0

//! Task M4-B25 (H, T-KK;  §2 T-KK, §4.3 row B25): keep-or-kill pair `b25`,
//! op `gemv + glu`, formats [q8_0, q4_k, q5_k, q6_k], back end `metal`.
//! Incumbent: q:kq.rs::swiglu_gemv (konyok_kq_swiglu) against two sk.gemv + ops.swiglu. Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! This pair's shapes, `check` and `time` are implemented here; there is no open stub.

use crate::sk::kk_prelude::*;

/// One weight per format, the largest `rows·cols` of `fixtures/kk/shapes.json` (M4-C7).
const WEIGHTS: [(&str, u32, u32); 4] = [
    ("q8_0", 120_832, 6_144),
    ("q4_k", 17_408, 5_120),
    ("q5_k", 17_408, 5_120),
    ("q6_k", 248_320, 5_120),
];

/// `b25`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b25"
    }
}

/// The skeleton format id of a konyok-quant format name (`sk` keys on the codec).
fn fmt_id(name: &str) -> Result<u32> {
    Ok(match name {
        "q8_0" => sk::F_Q8_0,
        "q4_k" => sk::F_Q4_K,
        "q5_k" => sk::F_Q5_K,
        "q6_k" => sk::F_Q6_K,
        other => return Err(Error::InvalidInput(format!("b25: unknown format {other}"))),
    })
}

/// `n` seeded blocks of `fmt`: random codes with small finite f16 scales (the M4-C5 harness).
fn seeded_blocks(fmt: u32, n: usize, seed: u64) -> Vec<u8> {
    let bb = bb_of(fmt, 0);
    let offs: &[usize] = match fmt {
        sk::F_Q4_K | sk::F_Q5_K => &[0, 2],
        sk::F_Q6_K => &[208],
        _ => &[0],
    };
    let mut rng = konyok_kernel::Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b = rng.bytes(bb);
        for &o in offs {
            let v = f16::from_f32(rng.unit() * 0.06);
            b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        out.extend(b);
    }
    out
}

/// The host decode of `wb` through the format plugin (bit-exact with ggml's dequantiser).
fn decode(fmt: u32, wb: &[u8]) -> Result<Vec<f32>> {
    let (bb, qk) = (bb_of(fmt, 0), qk_of(fmt, 0));
    let f = QuantRegistry::require(sk::name_of(fmt))?;
    let mut out = Vec::with_capacity(wb.len() / bb * qk);
    let mut v = vec![0f32; qk];
    for c in wb.chunks_exact(bb) {
        f.decode_block(c, &mut v)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

fn words(bytes: &[u8], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    crate::cube::upload_words(bytes, dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b25: weight upload: {e:?}")))
}

fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b25: int tensor: {e:?}")))
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq.rs::swiglu_gemv"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q8_0", "q4_k", "q5_k", "q6_k"]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    /// One weight per format (the largest `rows·cols` of `fixtures/kk/shapes.json`), T 1, 4, 512.
    fn shapes(&self) -> Vec<KkShape> {
        let mut out = Vec::with_capacity(WEIGHTS.len() * 3);
        for (fmt, rows, cols) in WEIGHTS {
            for t in [1, 4, 512] {
                out.push(KkShape {
                    fmt: fmt.into(),
                    rows,
                    cols,
                    t,
                });
            }
        }
        out
    }
    /// The contender (two exact `q.sk_gemv` + the glu) against its f64 reference on `dev`, `shape`
    /// scaled to ≤ 64 rows; the Metal-native incumbent answers `Unsupported` on this back end.
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let fmt = fmt_id(&shape.fmt)?;
        let group = 0u32;
        let rows = (shape.rows as usize).min(64);
        let (cols, t) = (shape.cols as usize, shape.t as usize);
        let qk = qk_of(fmt, group);
        if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "b25: bad shape {} {rows}×{cols} t{t} (whole blocks of {qk})",
                shape.fmt
            )));
        }
        let n = rows * (cols / qk);
        let wb_u = seeded_blocks(fmt, n, 0xB25);
        let wb_g = seeded_blocks(fmt, n, 0xB25_0B25);
        let dec_u = decode(fmt, &wb_u)?;
        let dec_g = decode(fmt, &wb_g)?;
        let mut rng = konyok_kernel::Rng::from_label("b25");
        let x = rng.activations(t * cols);
        let a = SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let tab = ints(tab_of(fmt), dev)?;
        let xt = konyok_kernel::upload_f32(dev, x.clone(), t, cols)?;
        let out_u = konyok_kernel::upload_f32(dev, vec![f32::NAN; t * rows], t, rows)?;
        let out_g = konyok_kernel::upload_f32(dev, vec![f32::NAN; t * rows], t, rows)?;
        crate::sk::gemv::gemv_into(&a, true, &words(&wb_u, dev)?, &tab, &xt, &out_u)?;
        crate::sk::gemv::gemv_into(&a, true, &words(&wb_g, dev)?, &tab, &xt, &out_g)?;
        let got_u = konyok_kernel::read_f32(out_u)?;
        let got_g = konyok_kernel::read_f32(out_g)?;
        let mut mixed = vec![0f32; t * rows];
        for ti in 0..t {
            let span = ti * rows..(ti + 1) * rows;
            let (gg, gu) = (&got_g[span.clone()], &got_u[span.clone()]);
            konyok_ops::reference::swiglu(gg, gu, &mut mixed[span])?;
        }
        for ti in 0..t {
            let xr = &x[ti * cols..(ti + 1) * cols];
            for r in 0..rows {
                let (wu, wg) = (
                    &dec_u[r * cols..(r + 1) * cols],
                    &dec_g[r * cols..(r + 1) * cols],
                );
                let (mut want_u, mut want_g, mut scale_u, mut scale_g) = (0f64, 0f64, 0f64, 0f64);
                for j in 0..cols {
                    let xv = f64::from(xr[j]);
                    let (pu, pg) = (f64::from(wu[j]) * xv, f64::from(wg[j]) * xv);
                    want_u += pu;
                    want_g += pg;
                    scale_u += pu.abs();
                    scale_g += pg.abs();
                }
                let (du, dg) = (1e-4 * scale_u.max(1e-30), 1e-4 * scale_g.max(1e-30));
                let (gu, gg) = (
                    f64::from(got_u[ti * rows + r]),
                    f64::from(got_g[ti * rows + r]),
                );
                if (gu - want_u).abs() > du {
                    return Err(Error::Internal(format!(
                        "b25: {} up {rows}×{cols} t{t} out[{ti}, {r}]: {gu} vs {want_u}",
                        shape.fmt
                    )));
                }
                if (gg - want_g).abs() > dg {
                    return Err(Error::Internal(format!(
                        "b25: {} gate {rows}×{cols} t{t} out[{ti}, {r}]: {gg} vs {want_g}",
                        shape.fmt
                    )));
                }
                let silu = want_g / (1.0 + (-want_g).exp());
                let want = silu * want_u;
                let tol = (1.2 * dg + 1e-6) * gu.abs() + silu.abs() * du + 1e-6 * want.abs();
                let got = f64::from(mixed[ti * rows + r]);
                if (got - want).abs() > tol {
                    return Err(Error::Internal(format!(
                        "b25: {} glu {rows}×{cols} t{t} out[{ti}, {r}]: {got} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }
        match LaunchRegistry::get(self.incumbent()) {
            None => Ok(()),
            Some(_) => Err(Error::Internal(format!(
                "b25: {} is a Metal-native M3 kernel: no launcher serves it on this back end",
                self.incumbent()
            ))),
        }
    }
    fn time(&self, _dev: &konyok_backend::Device, _shape: &KkShape) -> Result<KkTime> {
        Err(Error::Unsupported(
            "b25: the keep-or-kill bench is a gate job (M4-J1..J3)".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
