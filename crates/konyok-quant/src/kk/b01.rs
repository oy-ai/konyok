// SPDX-License-Identifier: Apache-2.0

//! Task M4-B01 (H, T-KK;  §2 T-KK, §4.3 row B01): keep-or-kill pair `b01`,
//! op `gemv`, formats [q2_0, pq2_0], back end `metal`.
//! Incumbent: q:kernels.rs::qgemv_pairs (+ _multi, _tok, 2_plain2 ride on its verdict). Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! The `M4-B01` stubs are replaced by the recipe above.

use crate::sk::gemv::SkArgs;
use burn::tensor::{Tensor, TensorData};
use konyok_backend::burn_cubecl::CubeBackend;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_core::{Error, Plugin, Result};
use konyok_kernel::kk::{KeepOrKill, KkRegistry, KkShape, KkTime};

/// The seeded RNG of the M4-C5 harness (tests/sk_common): splitmix64 over one state.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

/// `n` seeded blocks of the affine 2-bit format: random 2-bit code bytes, the `f16` scale of
/// each block a small finite value (the seeded blocks of tests/sk_common, M4-C5).
fn seeded_blocks(r: &mut Rng, n: usize, bb: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
        let d = half::f16::from_f32(r.unit() * 0.06);
        b[..2].copy_from_slice(&d.to_le_bytes());
        out.extend(b);
    }
    out
}

/// The i32 words of `v` on `dev` (through `cube::upload_words`: the two zero words of the upload).
fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    crate::cube::upload_words(&bytes, dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Backend("b01: the words are not a CubeCL tensor".into()))
}

/// The packed words of `bytes` (+ the two zero words of the upload) on `dev`.
fn words(bytes: &[u8], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    crate::cube::upload_words(bytes, dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Backend("b01: the weight is not a CubeCL tensor".into()))
}

/// `[rows, cols]` f32 on `dev`.
fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Backend("b01: the activations are not a CubeCL tensor".into()))
}

/// The f32 words of `t` on the host.
fn host(t: &CubeTensor) -> Result<Vec<f32>> {
    let b = t
        .client
        .read_one(t.handle.clone())
        .map_err(|_| Error::Backend("b01: the read back failed".into()))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&b).to_vec())
}

/// The contender against its f64 reference on `dev` over `shape` (already scaled to <= 64 rows):
/// the harness of M4-C5 (tests/sk_fast.rs) — seeded weight and activations, `gemv_into` in the
/// exact order, the host decode of the same blocks, within `rel 1e-4` of the f64 dot.
fn contender_check(dev: &konyok_backend::Device, shape: &KkShape, fmt: u32, group: u32) -> Result<()> {
    let (rows, cols, t) = (shape.rows as usize, shape.cols as usize, shape.t as usize);
    let qk = crate::sk::qk_of(fmt, group);
    if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(qk) {
        return Err(Error::InvalidInput(format!(
            "b01: shape {shape:?} is not a skeleton problem"
        )));
    }
    let bb = crate::sk::bb_of(fmt, group);
    let mut r = Rng(0x0005_EED2_0260_0B01);
    let blocks = seeded_blocks(&mut r, rows * cols / qk, bb);
    let acts: Vec<f32> = (0..t * cols).map(|_| r.unit()).collect();
    let (w, tab, x, out) = (
        words(&blocks, dev)?,
        ints(crate::sk::tab_of(fmt), dev)?,
        floats(acts.clone(), t, cols, dev)?,
        floats(vec![0.0; t * rows], t, rows, dev)?,
    );
    crate::sk::gemv::gemv_into(
        &SkArgs {
            fmt,
            group,
            rows: shape.rows,
            cols: shape.cols,
            t: shape.t,
        },
        true,
        &w,
        &tab,
        &x,
        &out,
    )?;
    let f = crate::QuantRegistry::require(&shape.fmt)?;
    let mut w_dec = Vec::with_capacity(rows * cols);
    let mut v = vec![0f32; qk];
    for c in blocks.chunks_exact(bb) {
        f.decode_block(c, &mut v)?;
        w_dec.extend_from_slice(&v);
    }
    let got = host(&out)?;
    for ti in 0..t {
        for ri in 0..rows {
            let (wr, xr) = (
                &w_dec[ri * cols..(ri + 1) * cols],
                &acts[ti * cols..(ti + 1) * cols],
            );
            let want: f64 = wr
                .iter()
                .zip(xr)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let scale: f64 = wr
                .iter()
                .zip(xr)
                .map(|(a, b)| (f64::from(*a) * f64::from(*b)).abs())
                .sum::<f64>()
                .max(1e-30);
            let g = f64::from(got[ti * rows + ri]);
            if (g - want).abs() > 1e-4 * scale {
                return Err(Error::Backend(format!(
                    "b01: out[{ti}, {ri}] {g} vs the f64 dot {want} (rel 1e-4)"
                )));
            }
        }
    }
    Ok(())
}

/// `b01`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b01"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kernels.rs::qgemv_pairs"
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
                rows: 248320,
                cols: 5120,
                t: 1,
            },
            KkShape {
                fmt: "pq2_0".into(),
                rows: 248320,
                cols: 5120,
                t: 4,
            },
            KkShape {
                fmt: "pq2_0".into(),
                rows: 248320,
                cols: 5120,
                t: 512,
            },
        ]
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let rows = shape.rows.min(64);
        let scaled = KkShape {
            fmt: shape.fmt.clone(),
            rows,
            cols: shape.cols,
            t: shape.t,
        };
        let codec = crate::QuantRegistry::require(&scaled.fmt)?.codec();
        let (fmt, group) = crate::sk::fmt_of(codec).ok_or_else(|| {
            Error::InvalidInput(format!("b01: {} is not a skeleton format", scaled.fmt))
        })?;
        contender_check(dev, &scaled, fmt, group)?;
        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b01: the timings are the M4-J1..J3 bench job; none off the bench device".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
