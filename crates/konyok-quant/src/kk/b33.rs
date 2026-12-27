// SPDX-License-Identifier: Apache-2.0

//! Task M4-B33 (H, T-KK;  §2 T-KK, §4.3 row B33): keep-or-kill pair `b33`,
//! op `gemm`, formats [f32, f16, bf16], back end `cube`.
//! Incumbent: q:plain.rs::plain_gemm / _reg / CubeK, q:skinny.rs (mn). Contender: the skeleton `q.sk_gemm_cmma` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! Implements the recipe above: the M4-B33 stub is replaced.

use crate::sk::kk_prelude::*;
use half::bf16;

/// `b33`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b33"
    }
}

/// The seeded blocks of a plain format (`tests/sk_common::seeded_blocks`): `nblocks` blocks of 16
/// values, their decoded f32 values and their packed bytes (16 LE f32s / f16s / bf16s per block).
fn seeded(fmt: u32, nblocks: usize, seed: u64) -> Result<(Vec<f32>, Vec<u8>)> {
    let mut r = Rng(seed);
    let mut vals = Vec::with_capacity(nblocks * 16);
    let mut bytes = Vec::with_capacity(nblocks * crate::sk::bb_of(fmt, 0));
    for _ in 0..nblocks * 16 {
        let u = r.unit();
        match fmt {
            crate::sk::F_F32 => {
                vals.push(u);
                bytes.extend_from_slice(&u.to_le_bytes());
            }
            crate::sk::F_F16 => {
                let v = f16::from_f32(u);
                vals.push(v.to_f32());
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            crate::sk::F_BF16 => {
                let v = bf16::from_f32(u);
                vals.push(v.to_f32());
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            _ => {
                return Err(Error::InvalidInput(format!(
                    "b33: {} is not a plain weight format",
                    crate::sk::name_of(fmt)
                )));
            }
        }
    }
    Ok((vals, bytes))
}

/// A host tensor of ints on the CubeCL device (the uploads of `tests/sk_common`).
fn cube1(t: Tensor<1, Int>, what: &str) -> Result<CubeTensor> {
    t.try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b33: {what}: not a CubeCL tensor ({e:?})")))
}

/// A host tensor of floats on the CubeCL device (the uploads of `tests/sk_common`).
fn cube2(t: Tensor<2>, what: &str) -> Result<CubeTensor> {
    t.try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b33: {what}: not a CubeCL tensor ({e:?})")))
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemm_cmma"
    }
    fn incumbent(&self) -> &'static str {
        "q:plain.rs::plain_gemm"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["f32", "f16", "bf16"]
    }
    fn backend(&self) -> &'static str {
        "cube"
    }
    fn shapes(&self) -> Vec<KkShape> {
        vec![
            KkShape {
                fmt: "f32".into(),
                rows: 384,
                cols: 5120,
                t: 1,
            },
            KkShape {
                fmt: "f32".into(),
                rows: 384,
                cols: 5120,
                t: 4,
            },
            KkShape {
                fmt: "f32".into(),
                rows: 384,
                cols: 5120,
                t: 512,
            },
            KkShape {
                fmt: "f16".into(),
                rows: 5120,
                cols: 9216,
                t: 1,
            },
            KkShape {
                fmt: "f16".into(),
                rows: 5120,
                cols: 9216,
                t: 4,
            },
            KkShape {
                fmt: "f16".into(),
                rows: 5120,
                cols: 9216,
                t: 512,
            },
            KkShape {
                fmt: "bf16".into(),
                rows: 248320,
                cols: 5120,
                t: 1,
            },
            KkShape {
                fmt: "bf16".into(),
                rows: 248320,
                cols: 5120,
                t: 4,
            },
            KkShape {
                fmt: "bf16".into(),
                rows: 248320,
                cols: 5120,
                t: 512,
            },
        ]
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let fmt = crate::sk::FORMATS
            .iter()
            .copied()
            .find(|f| crate::sk::name_of(*f) == shape.fmt.as_str())
            .ok_or_else(|| {
                Error::InvalidInput(format!("b33: unknown weight format {}", shape.fmt))
            })?;
        if !matches!(fmt, crate::sk::F_F32 | crate::sk::F_F16 | crate::sk::F_BF16) {
            return Err(Error::InvalidInput(format!(
                "b33: {} is not a plain weight format",
                shape.fmt
            )));
        }
        let qk = crate::sk::qk_of(fmt, 0);
        let (rows, cols, t) = (
            shape.rows.min(64) as usize,
            shape.cols as usize,
            shape.t as usize,
        );
        if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "b33: empty or ragged shape {shape:?}"
            )));
        }
        let (vals, wb) = seeded(
            fmt,
            rows * (cols / qk),
            0xC0FFEE ^ u64::from(fmt) ^ (rows as u64) << 8,
        )?;
        let mut r = Rng(77 + rows as u64);
        let x: Vec<f32> = (0..t * cols).map(|_| r.unit()).collect();
        let tab_v = crate::sk::tab_of(fmt);
        let ntab = tab_v.len();
        let out = cube2(
            Tensor::<2>::from_data(TensorData::new(vec![f32::NAN; t * rows], [t, rows]), dev),
            "out",
        )?;
        crate::sk::gemm_cmma::gemm_cmma_into(
            &crate::sk::gemv::SkArgs {
                fmt,
                group: 0,
                rows: shape.rows.min(64),
                cols: shape.cols,
                t: shape.t,
            },
            &cube1(crate::cube::upload_words(&wb, dev), "w")?,
            &cube1(
                Tensor::<1, Int>::from_data(TensorData::new(tab_v, [ntab]), dev),
                "tab",
            )?,
            &cube2(
                Tensor::<2>::from_data(TensorData::new(x.clone(), [t, cols]), dev),
                "x",
            )?,
            &out,
        )?;
        let got = bytemuck::cast_slice::<u8, f32>(
            &out.client
                .read_one(out.handle.clone())
                .map_err(|e| Error::Internal(format!("b33: reading the output: {e}")))?,
        )
        .to_vec();
        let h = |v: f32| f16::from_f32(v).to_f32();
        for ti in 0..t {
            for row in 0..rows {
                let (wr, xr) = (
                    &vals[row * cols..(row + 1) * cols],
                    &x[ti * cols..(ti + 1) * cols],
                );
                let want: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(w, xv)| f64::from(h(*w)) * f64::from(h(*xv)))
                    .sum();
                let scale: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(w, xv)| (f64::from(h(*w)) * f64::from(h(*xv))).abs())
                    .sum::<f64>()
                    .max(1e-30);
                let g = f64::from(got[ti * rows + row]);
                if (g - want).abs() > 1e-4 * scale {
                    return Err(Error::Internal(format!(
                        "b33: {} ({rows}, {cols}, {t}) out[{ti}, {row}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }
        match konyok_kernel::launch::LaunchRegistry::get(self.incumbent()) {
            Some(l) => Err(Error::Internal(format!(
                "b33: the incumbent's launcher {} exists but its launch is not wired",
                l.id()
            ))),
            None => Ok(()),
        }
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b33: the timings are the M4-J1..J3 bench gate job; Unsupported off the bench device"
                .into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
