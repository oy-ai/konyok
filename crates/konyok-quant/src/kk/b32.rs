// SPDX-License-Identifier: Apache-2.0

//! Task M4-B32 (H, T-KK;  §2 T-KK, §4.3 row B32): keep-or-kill pair `b32`,
//! op `gemm`, formats [q8_0, q4_k, q5_k, q6_k], back end `cube`.
//! Incumbent: q:kq_cube.rs::qgemm_cmma_q4k_h. Contender: the skeleton `q.sk_gemm_cmma` (M4-K08..K13).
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

/// `b32`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b32"
    }
}

/// A `[n]` i32 tensor on `dev`.
fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Unsupported("b32: not a cube device".into()))
}

/// Packed words of `bytes` (+ the two zero guard words of the upload) on `dev`.
fn words(bytes: &[u8], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let mut w: Vec<i32> = bytes
        .chunks(4)
        .map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            i32::from_le_bytes(b)
        })
        .collect();
    w.extend([0, 0]);
    ints(w, dev)
}

/// The `konyok_quant::sk` format id of a keep-or-kill format name.
fn fmt_id(name: &str) -> Result<u32> {
    Ok(match name {
        "q8_0" => sk::F_Q8_0,
        "q4_k" => sk::F_Q4_K,
        "q5_k" => sk::F_Q5_K,
        "q6_k" => sk::F_Q6_K,
        other => return Err(Error::Unsupported(format!("b32: format {other}"))),
    })
}

/// The byte offsets of the f16 scale fields of a block (set to small finite values below).
fn scale_fields(fmt: u32) -> &'static [usize] {
    match fmt {
        sk::F_Q8_0 => &[0],
        sk::F_Q4_K | sk::F_Q5_K => &[0, 2],
        sk::F_Q6_K => &[208],
        _ => &[],
    }
}

/// `n` seeded blocks of `fmt` with finite scales.
fn seeded_blocks(fmt: u32, n: usize, seed: u64) -> Vec<u8> {
    let bb = bb_of(fmt, 0);
    let mut rng = konyok_kernel::Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b = rng.bytes(bb);
        for &o in scale_fields(fmt) {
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
    if !wb.len().is_multiple_of(bb) {
        return Err(Error::Internal(format!(
            "b32: {} bytes is not whole blocks of {bb}",
            wb.len()
        )));
    }
    let f = crate::QuantRegistry::require(sk::name_of(fmt))?;
    let mut out = Vec::with_capacity(wb.len() / bb * qk);
    let mut v = vec![0f32; qk];
    for c in wb.chunks_exact(bb) {
        f.decode_block(c, &mut v)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemm_cmma"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq_cube.rs::qgemm_cmma_q4k_h"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q8_0", "q4_k", "q5_k", "q6_k"]
    }
    fn backend(&self) -> &'static str {
        "cube"
    }
    /// One weight per format (the largest `rows·cols` of `fixtures/kk/shapes.json`), T 1, 4, 512.
    fn shapes(&self) -> Vec<KkShape> {
        let weights = [
            ("q8_0", 120_832, 6_144),
            ("q4_k", 17_408, 5_120),
            ("q5_k", 17_408, 5_120),
            ("q6_k", 248_320, 5_120),
        ];
        let mut out = Vec::with_capacity(weights.len() * 3);
        for (fmt, rows, cols) in weights {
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

    /// The contender (`q.sk_gemm_cmma`) against its f64 reference on `dev`, `shape` scaled to ≤ 64
    /// rows; the incumbent is a Metal-native kernel, so on cube-cpu it answers `Unsupported`.
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let fmt = fmt_id(&shape.fmt)?;
        let group = 0u32;
        let rows = (shape.rows as usize).min(64);
        let (cols, t) = (shape.cols as usize, shape.t as usize);
        let qk = qk_of(fmt, group);
        if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "b32: bad shape {} {rows}×{cols} t{t} (whole blocks of {qk})",
                shape.fmt
            )));
        }
        let nb = cols / qk;
        let seed = 0xB32 ^ u64::from(fmt) ^ (rows as u64) << 8;
        let wb = seeded_blocks(fmt, rows * nb, seed);
        let dec = decode(fmt, &wb)?;
        let mut rng = konyok_kernel::Rng::from_label("b32");
        let x = rng.activations(t * cols);
        let a = SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let out = konyok_kernel::upload_f32(dev, vec![f32::NAN; t * rows], t, rows)?;
        crate::sk::gemm_cmma::gemm_cmma_into(
            &a,
            &words(&wb, dev)?,
            &ints(tab_of(fmt), dev)?,
            &konyok_kernel::upload_f32(dev, x.clone(), t, cols)?,
            &out,
        )?;
        let got = konyok_kernel::read_f32(out)?;
        let h = |v: f32| f16::from_f32(v).to_f32();
        for (ti, xr) in x.chunks_exact(cols).enumerate() {
            for (r, wr) in dec.chunks_exact(cols).enumerate() {
                let want: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(w, x)| f64::from(h(*w)) * f64::from(h(*x)))
                    .sum();
                let scale: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(w, x)| (f64::from(h(*w)) * f64::from(h(*x))).abs())
                    .sum::<f64>()
                    .max(1e-30);
                let g = f64::from(got[ti * rows + r]);
                if (g - want).abs() > 1e-4 * scale {
                    return Err(Error::Internal(format!(
                        "b32: {} {rows}×{cols} t{t} out[{ti}, {r}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }
        Ok(())
    }

    /// The bench is M4-J1..J3's GPU job; off the bench device `time` answers `Unsupported`.
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b32: timings are the M4-J1..J3 bench job".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
