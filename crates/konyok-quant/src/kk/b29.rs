// SPDX-License-Identifier: Apache-2.0

//! Task M4-B29 (H, T-KK;  §2 T-KK, §4.3 row B29): keep-or-kill pair `b29`,
//! op `gemm`, formats [q2_0, pq2_0], back end `cuda`.
//! Incumbent: q:mmq.rs::qgemm_q8_mma (mn). Contender: the skeleton `q.sk_gemm_cmma` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::sk::kk_prelude::*;
use konyok_backend::burn_cubecl::tensor::CubeTensor;

/// `n` seeded blocks of the affine 2-bit format (the harness's seeded blocks: random bytes with
/// the finite f16 scale of offset 0).
fn seeded_blocks(group: u32, n: usize, seed: u64) -> Vec<u8> {
    let bb = bb_of(sk::F_AFFINE2, group);
    let mut r = Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
        let d = half::f16::from_f32(r.unit() * 0.06);
        b[0..2].copy_from_slice(&d.to_le_bytes());
        out.extend(b);
    }
    out
}

/// The host decode of the blocks (the harness's decode: `QuantFormat::decode_block`).
fn decode(fmt: &str, group: u32, blocks: &[u8]) -> Result<Vec<f32>> {
    let f = QuantRegistry::require(fmt)?;
    let (bb, qk) = (bb_of(sk::F_AFFINE2, group), qk_of(sk::F_AFFINE2, group));
    let mut out = Vec::with_capacity(blocks.len() / bb * qk);
    let mut v = vec![0f32; qk];
    for c in blocks.chunks_exact(bb) {
        f.decode_block(c, &mut v)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

/// The seeded activations of the harness (`acts`).
fn acts(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.unit()).collect()
}

/// Packed words of `bytes` (+ the two guard words of the upload) on `dev`.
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
    let n = w.len();
    Tensor::<1, Int>::from_data(TensorData::new(w, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b29: weight upload: {e:?}")))
}

/// The `i32` words on `dev`.
fn ints(v: &[i32], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v.to_vec(), [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b29: tab upload: {e:?}")))
}

/// The `[rows, cols]` f32 tensor on `dev`.
fn floats(v: &[f32], rows: usize, cols: usize, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v.to_vec(), [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b29: float upload: {e:?}")))
}

/// The f32 values of `t` back on the host.
fn host(t: &CubeTensor) -> Result<Vec<f32>> {
    let b = t
        .client
        .read_one(t.handle.clone())
        .map_err(|e| Error::Backend(format!("b29: read back: {e}")))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&b).to_vec())
}

/// `b29`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b29"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemm_cmma"
    }
    fn incumbent(&self) -> &'static str {
        "q:mmq.rs::qgemm_q8_mma"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q2_0", "pq2_0"]
    }
    fn backend(&self) -> &'static str {
        "cuda"
    }
    fn shapes(&self) -> Vec<KkShape> {
        [("q2_0", 277u32, 128u32), ("pq2_0", 248320, 5120)]
            .iter()
            .flat_map(|(fmt, rows, cols)| {
                [1u32, 4, 512].map(move |t| KkShape {
                    fmt: (*fmt).to_string(),
                    rows: *rows,
                    cols: *cols,
                    t,
                })
            })
            .collect()
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let (fmt, group) = match shape.fmt.as_str() {
            "q2_0" => (sk::F_AFFINE2, 64u32),
            "pq2_0" => (sk::F_AFFINE2, 128),
            other => return Err(Error::InvalidInput(format!("b29: format {other}"))),
        };
        let rows = (shape.rows as usize).min(64);
        let (cols, t) = (shape.cols as usize, shape.t as usize);
        let qk = qk_of(fmt, group);
        if rows == 0 || cols == 0 || t == 0 || cols % qk != 0 {
            return Err(Error::InvalidInput(format!("b29: bad shape {shape:?}")));
        }
        let wb = seeded_blocks(group, rows * cols / qk, 0xC33A ^ u64::from(fmt));
        let dec = decode(&shape.fmt, group, &wb)?;
        let x = acts(t * cols, 17);
        let a = SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let out = floats(&vec![f32::NAN; t * rows], t, rows, dev)?;
        sk::gemm_cmma::gemm_cmma_into(
            &a,
            &words(&wb, dev)?,
            &ints(&sk::tab_of(fmt), dev)?,
            &floats(&x, t, cols, dev)?,
            &out,
        )?;
        let got = host(&out)?;
        let h = |v: f32| half::f16::from_f32(v).to_f32();
        for (i, g) in got.iter().enumerate() {
            let (ti, r) = (i / rows, i % rows);
            let (wr, xr) = (
                &dec[r * cols..(r + 1) * cols],
                &x[ti * cols..(ti + 1) * cols],
            );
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
            let g = f64::from(*g);
            if (g - want).abs() > 1e-4 * scale {
                return Err(Error::Internal(format!(
                    "b29: {} ({rows}, {cols}, {t}) out[{ti}, {r}]: {g} vs {want}",
                    shape.fmt
                )));
            }
        }
        if konyok_kernel::launch::LaunchRegistry::get(self.incumbent()).is_some() {
            return Err(Error::Internal(format!(
                "b29: a launcher {:?} is registered for the file::symbol incumbent",
                self.incumbent()
            )));
        }
        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b29: the bench is a gate job (M4-J1..J3)".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
