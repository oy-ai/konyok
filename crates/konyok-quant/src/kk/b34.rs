// SPDX-License-Identifier: Apache-2.0

//! Task M4-B34 (H, T-KK;  §2 T-KK, §4.3 row B34): keep-or-kill pair `b34`,
//! op `gemm`, formats [f32, f16, bf16], back end `metal`.
//! Incumbent: q:tensor_ops.rs konyok_plain_gemm. Contender: the skeleton `q.sk_gemm_cmma` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::sk::kk_prelude::*;
use half::bf16;

use crate::sk::gemm_cmma::gemm_cmma_into;
use crate::sk::{F_BF16, F_F16, F_F32};

/// `b34`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b34"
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
        &["f32", "f16", "bf16"]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    fn shapes(&self) -> Vec<KkShape> {
        let mut v = Vec::new();
        for (fmt, rows, cols) in [
            ("f32", 384u32, 5120u32),
            ("f16", 5120, 9216),
            ("bf16", 248320, 5120),
        ] {
            for t in [1u32, 4, 512] {
                v.push(KkShape {
                    fmt: fmt.to_string(),
                    rows,
                    cols,
                    t,
                });
            }
        }
        v
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        contender_check(dev, shape)?;
        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b34: the bench is M4-J1..J3's gate job (Enc GPU times of the Metal-native incumbent)"
                .into(),
        ))
    }
}

/// The weight bytes packed as i32 words (+ 2 zero words of padding), as the skeleton's upload is.
fn words_of(bytes: &[u8]) -> Vec<i32> {
    let mut w: Vec<i32> = bytes
        .chunks(4)
        .map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            i32::from_le_bytes(b)
        })
        .collect();
    w.extend([0, 0]);
    w
}

fn cube_1d_i32(v: &[i32], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<1, Int>::from_data(TensorData::new(v.to_vec(), [v.len()]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b34: weight upload ({e:?})")))
}

fn cube_2d_f32(
    v: &[f32],
    rows: usize,
    cols: usize,
    dev: &konyok_backend::Device,
) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v.to_vec(), [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b34: activation upload ({e:?})")))
}

fn read_f32(t: &CubeTensor) -> Result<Vec<f32>> {
    let b = t
        .client
        .read_one(t.handle.clone())
        .map_err(|e| Error::Backend(format!("b34: read back ({e:?})")))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&b).to_vec())
}

/// The contender (`q.sk_gemm_cmma`) against its f64 reference on `dev`, on `shape` scaled to
/// ≤ 64 rows: the `SkProblem` harness of M4-C5 (the twin of `tests/sk_fast.rs::gemm_cmma`). Seeded
/// plain-format weights and activations on `dev`; the output within `rel 1e-4` of the f64 dot of
/// the half-rounded operands.
fn contender_check(dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
    let fmt = match shape.fmt.as_str() {
        "f32" => F_F32,
        "f16" => F_F16,
        "bf16" => F_BF16,
        other => return Err(Error::InvalidInput(format!("b34: unknown format {other}"))),
    };
    let group = 0u32;
    let rows = (shape.rows as usize).min(64);
    let cols = shape.cols as usize;
    let t = shape.t as usize;
    let qk = qk_of(fmt, group);
    if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(qk) {
        return Err(Error::InvalidInput(format!("b34: bad shape {shape:?}")));
    }

    let mut rng = Rng(0xC33A ^ u64::from(fmt));
    let elem = bb_of(fmt, group) / qk;
    let mut bytes: Vec<u8> = Vec::with_capacity(rows * cols * elem);
    let mut dec: Vec<f32> = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        let u = rng.unit();
        let (b, d) = match fmt {
            F_F32 => (u.to_le_bytes().to_vec(), u),
            F_F16 => {
                let h = f16::from_f32(u);
                (h.to_le_bytes().to_vec(), h.to_f32())
            }
            F_BF16 => {
                let h = bf16::from_f32(u);
                (h.to_le_bytes().to_vec(), h.to_f32())
            }
            _ => return Err(Error::InvalidInput(format!("b34: format {}", shape.fmt))),
        };
        bytes.extend_from_slice(&b);
        dec.push(d);
    }
    let mut rng_x = Rng(17);
    let x: Vec<f32> = (0..t * cols).map(|_| rng_x.unit()).collect();

    let w = cube_1d_i32(&words_of(&bytes), dev)?;
    let tab = cube_1d_i32(&tab_of(fmt), dev)?;
    let xt = cube_2d_f32(&x, t, cols, dev)?;
    let out = cube_2d_f32(&vec![f32::NAN; t * rows], t, rows, dev)?;
    let a = SkArgs {
        fmt,
        group,
        rows: rows as u32,
        cols: cols as u32,
        t: t as u32,
    };
    gemm_cmma_into(&a, &w, &tab, &xt, &out)?;
    let got = read_f32(&out)?;

    let h = |v: f32| f16::from_f32(v).to_f32();
    for ti in 0..t {
        for r in 0..rows {
            let wr = &dec[r * cols..(r + 1) * cols];
            let xr = &x[ti * cols..(ti + 1) * cols];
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
                    "b34: {fmt} ({rows}, {cols}, {t}) out[{ti}, {r}]: {g} vs {want}"
                )));
            }
        }
    }
    Ok(())
}

konyok_core::register!(KkRegistry, Pair);
