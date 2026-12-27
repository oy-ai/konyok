// SPDX-License-Identifier: Apache-2.0

//! Task M4-B17 (H, T-KK;  §2 T-KK, §4.3 row B17): keep-or-kill pair `b17`,
//! op `gemv`, formats [q3_k], back end `metal`.
//! Incumbent: q:kq.rs::mv_q3k. Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! The `not_yet` / `STUB` markers of this task are replaced by the bodies below.

use crate::sk::kk_prelude::*;

/// `b17`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b17"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq.rs::mv_q3k"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q3_k"]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    fn shapes(&self) -> Vec<KkShape> {
        vec![
            KkShape {
                fmt: "q3_k".into(),
                rows: 17408,
                cols: 5120,
                t: 1,
            },
            KkShape {
                fmt: "q3_k".into(),
                rows: 17408,
                cols: 5120,
                t: 4,
            },
            KkShape {
                fmt: "q3_k".into(),
                rows: 17408,
                cols: 5120,
                t: 512,
            },
        ]
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let fmt = match shape.fmt.as_str() {
            "q3_k" => crate::sk::F_Q3_K,
            other => {
                return Err(Error::InvalidInput(format!(
                    "b17: format {other:?} is not q3_k"
                )));
            }
        };
        let group = 0u32;
        let rows = shape.rows.min(64) as usize;
        let cols = shape.cols as usize;
        let t = shape.t as usize;
        let qk = crate::sk::qk_of(fmt, group);
        let bb = crate::sk::bb_of(fmt, group);
        if !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "b17: cols {cols} is not a whole block of {qk}"
            )));
        }
        let nb = cols / qk;

        let wb = seeded_q3k(
            &mut Rng(0xFA57 ^ u64::from(fmt) ^ ((shape.rows as u64) << 8)),
            rows * nb,
        );
        let x = acts(&mut Rng(91 + u64::from(shape.rows)), t * cols);

        let f = crate::QuantRegistry::require(crate::sk::name_of(fmt))?;
        let mut dec = vec![0.0f32; rows * cols];
        let mut v = vec![0.0f32; qk];
        for (i, block) in wb.chunks_exact(bb).enumerate() {
            f.decode_block(block, &mut v)?;
            let (r, b) = (i / nb, i % nb);
            let o = r * cols + b * qk;
            dec[o..o + qk].copy_from_slice(&v);
        }

        let a = crate::sk::gemv::SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let w = words(&wb, dev)?;
        let tab = ints(crate::sk::tab_of(fmt), dev)?;
        let xt = floats(x.clone(), t, cols, dev)?;
        let out = floats(vec![f32::NAN; t * rows], t, rows, dev)?;
        crate::sk::gemv::gemv_into(&a, true, &w, &tab, &xt, &out)?;

        let raw = out
            .client
            .read_one(out.handle.clone())
            .map_err(|e| Error::Internal(format!("b17: read back: {e:?}")))?;
        let got = bytemuck::cast_slice::<u8, f32>(&raw);
        for ti in 0..t {
            for r in 0..rows {
                let (wr, xr) = (
                    &dec[r * cols..(r + 1) * cols],
                    &x[ti * cols..(ti + 1) * cols],
                );
                let want: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(w, x)| f64::from(*w) * f64::from(*x))
                    .sum();
                let scale: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(w, x)| (f64::from(*w) * f64::from(*x)).abs())
                    .sum::<f64>()
                    .max(1e-30);
                let g = f64::from(got[ti * rows + r]);
                if (g - want).abs() > 1e-4 * scale {
                    return Err(Error::Internal(format!(
                        "b17: out[{ti}, {r}] {g} vs {want} (bound {})",
                        1e-4 * scale
                    )));
                }
            }
        }

        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b17: cold medians are a Metal gate job (M4-J1..J3)".into(),
        ))
    }
}

/// `n` seeded q3_k blocks (110 bytes each): arbitrary bytes with the f16 scale at offset 108 kept
/// finite and small, so `decode_block` yields finite values.
fn seeded_q3k(r: &mut Rng, n: usize) -> Vec<u8> {
    const BB: usize = 110;
    let mut out = Vec::with_capacity(n * BB);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..BB).map(|_| r.next() as u8).collect();
        let s = half::f16::from_f32(r.unit() * 0.06).to_le_bytes();
        b[108..110].copy_from_slice(&s);
        out.extend(b);
    }
    out
}

/// Seeded activations.
fn acts(r: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| r.unit()).collect()
}

/// Packed words of `bytes` (+ 2 zero words) on `dev`.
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
        .map_err(|e| Error::Internal(format!("b17: weight is not a CubeCL tensor ({e:?})")))
}

/// `v` as an i32 tensor on `dev`.
fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b17: tab is not a CubeCL tensor ({e:?})")))
}

/// `v` as an f32 `rows × cols` tensor on `dev`.
fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b17: not a CubeCL tensor ({e:?})")))
}

konyok_core::register!(KkRegistry, Pair);
