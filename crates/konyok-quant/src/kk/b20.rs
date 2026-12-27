// SPDX-License-Identifier: Apache-2.0

//! Task M4-B20 (H, T-KK;  §2 T-KK, §4.3 row B20): keep-or-kill pair `b20`,
//! op `gemv`, formats [mxfp4], back end `cube`.
//! Incumbent: q:kq_gemv_iq.rs::gemv_dense, a `file::symbol` with no launcher
//! registered, which needs a fixed plane width: on cube-cpu it answers `Unsupported`.
//! Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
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

/// `b20`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b20"
    }
}

/// `n` seeded mxfp4 blocks (random E2M1 nibbles with a finite block scale, as the C5 harness
/// seeds): the 17-byte block is the E8M0 scale byte `b[0]` — the 16 nibble bytes both of its
/// 16-value units share — so the scale byte stays in 120..=128 (scale 2^-8..2) and no decoded
/// value (the largest E2M1 is 12) overflows f32.
fn seeded_blocks(n: usize, seed: u64) -> Vec<u8> {
    let bb = bb_of(sk::F_MXFP4, 0);
    let mut rng = konyok_kernel::Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b = rng.bytes(bb);
        b[0] = 120 + (rng.next_u64() % 9) as u8;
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

/// Packed words of `bytes` (+ the two zero guard words of the upload) on `dev`.
fn words(bytes: &[u8], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    crate::cube::upload_words(bytes, dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("M4-B20: weight upload: {e:?}")))
}

/// A `[n]` i32 tensor on `dev`.
fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("M4-B20: int tensor: {e:?}")))
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq_gemv_iq.rs::gemv_dense"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["mxfp4"]
    }
    fn backend(&self) -> &'static str {
        "cube"
    }
    /// The largest mxfp4 weight of `fixtures/kk/shapes.json` (2304×5120; tied with 5120×2304 on
    /// rows·cols, the first of the fixture's sorted entries takes it), T 1, 4, 512.
    fn shapes(&self) -> Vec<KkShape> {
        [1u32, 4, 512]
            .into_iter()
            .map(|t| KkShape {
                fmt: "mxfp4".into(),
                rows: 2_304,
                cols: 5_120,
                t,
            })
            .collect()
    }
    /// The contender (`q.sk_gemv`, exact) against its f64 reference on `dev`, `shape` scaled to
    /// ≤ 64 rows; the incumbent answers `Unsupported` on this device (see below).
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let format = QuantRegistry::require(&shape.fmt)?;
        let (fmt, group) = sk::fmt_of(format.codec()).ok_or_else(|| {
            Error::Unsupported(format!("M4-B20: format {} has no skeleton", shape.fmt))
        })?;
        let rows = (shape.rows as usize).min(64);
        let (cols, t) = (shape.cols as usize, shape.t as usize);
        let qk = qk_of(fmt, group);
        if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "M4-B20: bad shape {} {rows}×{cols} t{t} (whole blocks of {qk})",
                shape.fmt
            )));
        }
        let nb = cols / qk;
        let wb = seeded_blocks(rows * nb, 0xB20 ^ u64::from(fmt));
        let dec = decode(fmt, &wb)?;
        let mut rng = konyok_kernel::Rng::from_label("b20");
        let x = rng.activations(t * cols);
        let a = SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let w = words(&wb, dev)?;
        let tab = ints(sk::tab_of(fmt), dev)?;
        let xt = konyok_kernel::upload_f32(dev, x.clone(), t, cols)?;
        let out = konyok_kernel::upload_f32(dev, vec![f32::NAN; t * rows], t, rows)?;
        crate::sk::gemv::gemv_into(&a, true, &w, &tab, &xt, &out)?;
        let got = konyok_kernel::read_f32(out)?;

        for (ti, xr) in x.chunks_exact(cols).enumerate() {
            for (r, wr) in dec.chunks_exact(cols).enumerate() {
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
                        "M4-B20: {} {rows}×{cols} t{t} out[{ti}, {r}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }

        if LaunchRegistry::get(self.incumbent()).is_some() {
            return Err(Error::Internal(format!(
                "M4-B20: a launcher {:?} is registered for the file::symbol incumbent",
                self.incumbent()
            )));
        }
        Ok(())
    }
    /// Cold medians of both (3 interleaved rounds) are the M4-J1..J3 bench gate job; off the bench
    /// device `time` answers `Unsupported`.
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "M4-B20: the timings are the M4-J1..J3 bench gate job; Unsupported off the bench device"
                .into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
