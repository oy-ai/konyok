// SPDX-License-Identifier: Apache-2.0

//! Task M4-B35 (H, T-KK;  §2 T-KK, §4.3 row B35): keep-or-kill pair `b35`,
//! op `gemv_id`, formats [q8_0, q4_k, q5_k, q6_k], back end `metal`.
//! Incumbent: q:moe.rs konyok_moe_gemv, konyok_moe_down, konyok_moe_glu. Contender: the skeleton `q.sk_gemv_id` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::sk::kk_prelude::*;

use crate::sk::gemv::gemv_id_into;

/// `b35`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b35"
    }
}

/// Byte offsets of the f16 scale fields of a block (set to small finite values).
fn f16_fields(fmt: u32) -> &'static [usize] {
    match fmt {
        sk::F_Q4_K | sk::F_Q5_K => &[0, 2],
        sk::F_Q6_K => &[208],
        _ => &[0],
    }
}

/// The seeded weight blocks of `rows × cols` values of `format`: random codes with finite scales.
fn seeded(fmt: u32, format: &dyn QuantFormat, rows: usize, cols: usize) -> Result<Vec<u8>> {
    let (be, bb) = (format.block_elems(), format.block_bytes());
    if be == 0 || bb == 0 || !cols.is_multiple_of(be) {
        return Err(Error::InvalidInput(format!(
            "b35: {} does not divide {cols} values",
            format.id()
        )));
    }
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15 ^ u64::from(rows as u32);
    let mut next = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 33) as u32
    };
    let mut w: Vec<u8> = (0..rows * (cols / be) * bb).map(|_| next() as u8).collect();
    for blk in w.chunks_exact_mut(bb) {
        for &o in f16_fields(fmt) {
            let d = half::f16::from_f32(0.01 + 0.04 * ((next() % 1000) as f32 / 1000.0));
            blk[o..o + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    Ok(w)
}

/// The host decode of `bytes`.
fn decode(format: &dyn QuantFormat, bytes: &[u8]) -> Result<Vec<f32>> {
    let (be, bb) = (format.block_elems(), format.block_bytes());
    let mut v = vec![0f32; be];
    let mut out = Vec::with_capacity(bytes.len() / bb * be);
    for block in bytes.chunks_exact(bb) {
        format.decode_block(block, &mut v)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

/// `n` seeded activations in `[-1, 1)`.
fn acts(n: usize, seed: u64) -> Vec<f32> {
    let mut s = 0xC0FF_EE00 ^ seed;
    let mut next = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

/// `bytes` as packed i32 words (+ 2) on `dev`.
fn words(bytes: &[u8], dev: &Device) -> Result<CubeTensor> {
    crate::cube::upload_words(bytes, dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Internal("b35: the weight upload is not a CubeCL tensor".into()))
}

/// `v` as a `[rows, cols]` f32 tensor on `dev`.
fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Internal("b35: the tensor is not CubeCL".into()))
}

/// `v` as an i32 tensor on `dev`.
fn ints(v: Vec<i32>, dev: &Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Internal("b35: the table is not a CubeCL tensor".into()))
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv_id"
    }
    fn incumbent(&self) -> &'static str {
        "q:moe.rs"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q8_0", "q4_k", "q5_k", "q6_k"]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    fn shapes(&self) -> Vec<KkShape> {
        vec![
            KkShape {
                fmt: "q8_0".into(),
                rows: 120_832,
                cols: 6_144,
                t: 1,
            },
            KkShape {
                fmt: "q8_0".into(),
                rows: 120_832,
                cols: 6_144,
                t: 4,
            },
            KkShape {
                fmt: "q8_0".into(),
                rows: 120_832,
                cols: 6_144,
                t: 512,
            },
            KkShape {
                fmt: "q4_k".into(),
                rows: 5_120,
                cols: 17_408,
                t: 1,
            },
            KkShape {
                fmt: "q4_k".into(),
                rows: 5_120,
                cols: 17_408,
                t: 4,
            },
            KkShape {
                fmt: "q4_k".into(),
                rows: 5_120,
                cols: 17_408,
                t: 512,
            },
            KkShape {
                fmt: "q5_k".into(),
                rows: 5_120,
                cols: 17_408,
                t: 1,
            },
            KkShape {
                fmt: "q5_k".into(),
                rows: 5_120,
                cols: 17_408,
                t: 4,
            },
            KkShape {
                fmt: "q5_k".into(),
                rows: 5_120,
                cols: 17_408,
                t: 512,
            },
            KkShape {
                fmt: "q6_k".into(),
                rows: 248_320,
                cols: 5_120,
                t: 1,
            },
            KkShape {
                fmt: "q6_k".into(),
                rows: 248_320,
                cols: 5_120,
                t: 4,
            },
            KkShape {
                fmt: "q6_k".into(),
                rows: 248_320,
                cols: 5_120,
                t: 512,
            },
        ]
    }
    fn check(&self, dev: &Device, shape: &KkShape) -> Result<()> {
        let format = QuantRegistry::require(&shape.fmt)?;
        let (fmt, group) = sk::fmt_of(format.codec()).ok_or_else(|| {
            Error::Unsupported(format!("b35: format {} has no skeleton", shape.fmt))
        })?;
        let rows = shape.rows.min(64) as usize;
        let cols = shape.cols as usize;
        let t = shape.t as usize;
        if rows == 0 || cols == 0 || t == 0 {
            return Err(Error::InvalidInput(format!("b35: empty shape {shape:?}")));
        }
        let n_expert = 2usize;
        let k = 1usize;
        let bank = seeded(fmt, format, n_expert * rows, cols)?;
        let decoded = decode(format, &bank)?;
        let ids: Vec<i32> = (0..t * k).map(|j| (j % n_expert) as i32).collect();
        let x = acts(t * cols, 0x35 ^ u64::from(shape.rows));
        let a = SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };

        let out = floats(vec![f32::NAN; t * k * rows], t * k, rows, dev)?;
        gemv_id_into(
            &a,
            n_expert as u32,
            k as u32,
            true,
            &words(&bank, dev)?,
            &ints(sk::tab_of(fmt), dev)?,
            &floats(x.clone(), t, cols, dev)?,
            &ints(ids.clone(), dev)?,
            &out,
        )?;
        let got = konyok_kernel::read_f32(out)?;
        for j in 0..t * k {
            let e = ids[j] as usize;
            let ti = j / k;
            for r in 0..rows {
                let wr = &decoded[(e * rows + r) * cols..(e * rows + r + 1) * cols];
                let xr = &x[ti * cols..(ti + 1) * cols];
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
                let g = f64::from(got[j * rows + r]);
                if (g - want).abs() > 1e-4 * scale {
                    return Err(Error::Internal(format!(
                        "b35: {} ({rows}, {cols}, {t}) out[{j}, {r}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }

        Ok(())
    }
    fn time(&self, _dev: &Device, _shape: &KkShape) -> Result<KkTime> {
        Err(Error::Unsupported(
            "b35: the cold medians are a gate job (M4-J1..J3)".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
