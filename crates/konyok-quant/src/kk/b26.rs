// SPDX-License-Identifier: Apache-2.0

//! Task M4-B26 (H, T-KK;  §2 T-KK, §4.3 row B26): keep-or-kill pair `b26`,
//! op `gemm`, formats [q2_0, pq2_0], back end `metal`.
//! Incumbent: q:tensor_ops.rs konyok_qgemm_tops (half, hilo, i8). Contender: the skeleton `q.sk_gemm_cmma` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::decode_2bit;
use crate::sk::kk_prelude::*;

/// `b26`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b26"
    }
}

/// The (skeleton format id, affine group) of a keep-or-kill format name.
fn fmt_group(name: &str) -> Result<(u32, u32)> {
    match name {
        "q2_0" => Ok((sk::F_AFFINE2, 64)),
        "pq2_0" => Ok((sk::F_AFFINE2, 128)),
        _ => Err(Error::InvalidInput(format!(
            "M4-B26: unknown format {name}"
        ))),
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemm_cmma"
    }
    fn incumbent(&self) -> &'static str {
        "q:tensor_ops.rs"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q2_0", "pq2_0"]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    fn shapes(&self) -> Vec<KkShape> {
        vec![
            KkShape {
                fmt: "q2_0".into(),
                rows: 277,
                cols: 128,
                t: 1,
            },
            KkShape {
                fmt: "q2_0".into(),
                rows: 277,
                cols: 128,
                t: 4,
            },
            KkShape {
                fmt: "q2_0".into(),
                rows: 277,
                cols: 128,
                t: 512,
            },
            KkShape {
                fmt: "pq2_0".into(),
                rows: 248_320,
                cols: 5120,
                t: 1,
            },
            KkShape {
                fmt: "pq2_0".into(),
                rows: 248_320,
                cols: 5120,
                t: 4,
            },
            KkShape {
                fmt: "pq2_0".into(),
                rows: 248_320,
                cols: 5120,
                t: 512,
            },
        ]
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let (fmt, group) = fmt_group(&shape.fmt)?;
        let rows = shape.rows.min(64);
        let cols = shape.cols;
        let t = shape.t;
        let qk = qk_of(fmt, group);
        if rows == 0 || cols == 0 || t == 0 {
            return Err(Error::InvalidInput(format!(
                "M4-B26: empty shape {shape:?}"
            )));
        }
        if !(cols as usize).is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "M4-B26: cols {cols} is not whole blocks of {qk}"
            )));
        }
        let nb = cols as usize / qk;
        let wb = seeded_blocks(fmt, group, rows as usize * nb, u64::from(group));
        let dec = decode_affine(&shape.fmt, group, &wb)?;
        let x = acts(t as usize * cols as usize, 17);
        let a = SkArgs {
            fmt,
            group,
            rows,
            cols,
            t,
        };
        let w = upload(&wb, dev)?;
        let tab = ints(sk::tab_of(fmt), dev)?;
        let xt = floats(x.clone(), t as usize, cols as usize, dev)?;
        let out = floats(
            vec![f32::NAN; t as usize * rows as usize],
            t as usize,
            rows as usize,
            dev,
        )?;
        crate::sk::gemm_cmma::gemm_cmma_into(&a, &w, &tab, &xt, &out)?;
        let got = host(&out)?;
        let h = |v: f32| f16::from_f32(v).to_f32();
        for ti in 0..t as usize {
            for r in 0..rows as usize {
                let wr = &dec[r * cols as usize..(r + 1) * cols as usize];
                let xr = &x[ti * cols as usize..(ti + 1) * cols as usize];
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
                let g = f64::from(got[ti * rows as usize + r]);
                if (g - want).abs() > 1e-4 * scale {
                    return Err(Error::Internal(format!(
                        "M4-B26: {} ({rows}, {cols}, {t}) out[{ti}, {r}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }
        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "M4-B26: timing is the J1..J3 bench gate job, not this device".into(),
        ))
    }
}

/// `n` seeded blocks of an affine2 format (random 2-bit codes, a small finite f16 scale).
fn seeded_blocks(fmt: u32, group: u32, n: usize, seed: u64) -> Vec<u8> {
    let bb = bb_of(fmt, group);
    let mut r = Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
        let v = f16::from_f32(r.unit() * 0.06);
        b[0..2].copy_from_slice(&v.to_le_bytes());
        out.extend(b);
    }
    out
}

/// The host decode of `blocks` (bit-exact with ggml's `dequantize_row_q2_0`).
fn decode_affine(id: &str, group: u32, blocks: &[u8]) -> Result<Vec<f32>> {
    let (bb, qk) = (bb_of(sk::F_AFFINE2, group), qk_of(sk::F_AFFINE2, group));
    let mut out = Vec::with_capacity(blocks.len() / bb * qk);
    let mut v = vec![0.0f32; qk];
    for c in blocks.chunks_exact(bb) {
        decode_2bit(id, c, &mut v, qk)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

/// Seeded activations in [-1, 1].
fn acts(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.unit()).collect()
}

/// Packed words of `bytes` (+ 2 zero words) as a CubeCL tensor.
fn upload(bytes: &[u8], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    crate::cube::upload_words(bytes, dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("M4-B26: weight upload: {e:?}")))
}

/// An i32 word tensor.
fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("M4-B26: int tensor: {e:?}")))
}

/// A `[rows, cols]` f32 tensor.
fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("M4-B26: f32 tensor: {e:?}")))
}

/// The f32 host contents of a tensor.
fn host(t: &CubeTensor) -> Result<Vec<f32>> {
    let b = t
        .client
        .read_one(t.handle.clone())
        .map_err(|e| Error::Internal(format!("M4-B26: device read: {e:?}")))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&b).to_vec())
}

konyok_core::register!(KkRegistry, Pair);
