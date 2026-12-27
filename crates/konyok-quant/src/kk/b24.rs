// SPDX-License-Identifier: Apache-2.0

//! Task M4-B24 (H, T-KK;  §2 T-KK, §4.3 row B24): keep-or-kill pair `b24`,
//! op `gemv`, formats [f32, f16, bf16], back end `metal`.
//! Incumbent: q:kq.rs::mv_f32. Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::sk::kk_prelude::*;
use konyok_kernel::Tol;

/// The rows `check` scales a shape to (the SkProblem harness of M4-C5 keeps the problem small).
const CHECK_MAX_ROWS: u32 = 64;

/// `b24`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b24"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq.rs::mv_f32"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["f32", "f16", "bf16"]
    }
    fn backend(&self) -> &'static str {
        "metal"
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
        contender(dev, shape)?;
        match LaunchRegistry::get(self.incumbent()) {
            None => Ok(()),
            Some(_) => Err(Error::Internal(format!(
                "b24: {} is a Metal-native M3 kernel: no launcher serves it on this back end",
                self.incumbent()
            ))),
        }
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(format!(
            "b24: the bench is a gate job (M4-J1..J3); {} is not timed on this device",
            self.backend()
        )))
    }
}

/// The contender on `shape` scaled to ≤ [`CHECK_MAX_ROWS`] rows: `q.sk_gemv` in the exact order
/// against its f64 reference, within [`Tol::Order`] of 1.0 (`cols · 2⁻²⁴ · Σ|w·x|`, the f32
/// summation bound of the SkProblem harness of M4-C5).
fn contender(dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
    let fmt = crate::sk::FORMATS
        .iter()
        .copied()
        .find(|f| crate::sk::name_of(*f) == shape.fmt)
        .ok_or_else(|| Error::InvalidInput(format!("b24: shape format {}", shape.fmt)))?;
    let rows = shape.rows.min(CHECK_MAX_ROWS) as usize;
    let (cols, t) = (shape.cols as usize, shape.t as usize);
    let qk = crate::sk::qk_of(fmt, 0);
    if !cols.is_multiple_of(qk) {
        return Err(Error::InvalidInput(format!(
            "b24: {} × {cols} is not whole blocks of {qk} values",
            shape.fmt
        )));
    }
    let mut rw = konyok_kernel::Rng::from_label(&format!("b24 w {fmt} {rows}"));
    let mut ra = konyok_kernel::Rng::from_label(&format!("b24 x {rows} {cols} {t}"));
    let vals: Vec<f32> = (0..rows * cols).map(|_| rw.unit()).collect();
    let x: Vec<f32> = ra.activations(t * cols);
    let w64: Vec<f64> = vals
        .iter()
        .map(|v| {
            f64::from(match fmt {
                crate::sk::F_F32 => *v,
                crate::sk::F_F16 => half::f16::from_f32(*v).to_f32(),
                _ => half::bf16::from_f32(*v).to_f32(),
            })
        })
        .collect();
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|v| match fmt {
            crate::sk::F_F32 => v.to_le_bytes().to_vec(),
            crate::sk::F_F16 => half::f16::from_f32(*v).to_le_bytes().to_vec(),
            _ => half::bf16::from_f32(*v).to_le_bytes().to_vec(),
        })
        .collect();
    let w = crate::cube::upload_words(&bytes, dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b24: weight upload: {e:?}")))?;
    let tab_v = crate::sk::tab_of(fmt);
    let n = tab_v.len();
    let tab = Tensor::<1, Int>::from_data(TensorData::new(tab_v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b24: table upload: {e:?}")))?;
    let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [t, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b24: activation upload: {e:?}")))?;
    let out_v = vec![f32::NAN; t * rows];
    let out = Tensor::<2>::from_data(TensorData::new(out_v, [t, rows]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Backend(format!("b24: output upload: {e:?}")))?;
    crate::sk::gemv::gemv_into(
        &crate::sk::gemv::SkArgs {
            fmt,
            group: 0,
            rows: shape.rows.min(CHECK_MAX_ROWS),
            cols: shape.cols,
            t: shape.t,
        },
        true,
        &w,
        &tab,
        &xt,
        &out,
    )?;
    let got = out
        .client
        .read_one(out.handle.clone())
        .map_err(|e| Error::Backend(format!("b24: reading the output: {e}")))?;
    let got: &[f32] = bytemuck::cast_slice(&got);
    let tol = Tol::Order(1.0).bound(cols);
    for ti in 0..t {
        for r in 0..rows {
            let (mut exact, mut mag) = (0f64, 0f64);
            for j in 0..cols {
                let v = w64[r * cols + j] * f64::from(x[ti * cols + j]);
                exact += v;
                mag += v.abs();
            }
            let g = f64::from(got[ti * rows + r]);
            if (g - exact).abs().partial_cmp(&(tol * mag)) != Some(std::cmp::Ordering::Less) {
                return Err(Error::Backend(format!(
                    "b24: {} ({}, {}, {}) out[{ti}, {r}]: {g} vs {exact} (Σ|w·x| = {mag})",
                    shape.fmt,
                    shape.rows.min(CHECK_MAX_ROWS),
                    cols,
                    t
                )));
            }
        }
    }
    Ok(())
}

konyok_core::register!(KkRegistry, Pair);
