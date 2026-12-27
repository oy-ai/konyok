// SPDX-License-Identifier: Apache-2.0

//! Task M4-B22 (H, T-KK;  §2 T-KK, §4.3 row B22): keep-or-kill pair `b22`,
//! op `gemv`, formats [q2_k, iq4_xs, iq4_nl, q4_0, q4_1, q5_0, q5_1], back end `metal`.
//! Incumbent: q:kq.rs generic g8_* bodies. Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! The `not_yet` stub and the `// STUB M4-B22` marker are replaced by the bodies below.

use crate::sk::kk_prelude::*;

/// `b22`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b22"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq.rs"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q2_k", "iq4_xs", "iq4_nl", "q4_0", "q4_1", "q5_0", "q5_1"]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    fn shapes(&self) -> Vec<KkShape> {
        let largest = [
            ("iq4_xs", 5120u32, 17408u32),
            ("iq4_nl", 5120, 17408),
            ("q5_1", 2816, 704),
        ];
        let mut v = Vec::new();
        for (fmt, rows, cols) in largest {
            if self.formats().contains(&fmt) {
                for t in [1u32, 4, 512] {
                    v.push(KkShape {
                        fmt: fmt.to_string(),
                        rows,
                        cols,
                        t,
                    });
                }
            }
        }
        v
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let rows = shape.rows.min(64);
        self.check_contender(dev, shape, rows)?;
        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b22: timings are the J1..J3 gate job".to_string(),
        ))
    }
}

impl Pair {
    /// The contender (`q.sk_gemv`'s wrapper, exact mode) against its f64 reference, rel 1e-4.
    fn check_contender(&self, dev: &konyok_backend::Device, shape: &KkShape, rows: u32) -> Result<()> {
        let fmt = match shape.fmt.as_str() {
            "q2_k" => sk::F_Q2_K,
            "iq4_xs" => sk::F_IQ4_XS,
            "iq4_nl" => sk::F_IQ4_NL,
            "q4_0" => sk::F_Q4_0,
            "q4_1" => sk::F_Q4_1,
            "q5_0" => sk::F_Q5_0,
            "q5_1" => sk::F_Q5_1,
            f => return Err(Error::InvalidInput(format!("b22: unknown format {f}"))),
        };
        let (cols, t, rows) = (shape.cols as usize, shape.t as usize, rows as usize);
        let qk = sk::qk_of(fmt, 0);
        if !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "b22: bad cols {} for qk {qk}",
                shape.cols
            )));
        }
        let wb = seeded_blocks(fmt, rows * cols / qk, 0xFA57 ^ u64::from(fmt));
        let dec = host_decode(fmt, &wb)?;
        let mut rnd = Rng(91 + rows as u64);
        let x: Vec<f32> = (0..t * cols).map(|_| rnd.unit()).collect();
        let a = SkArgs {
            fmt,
            group: 0,
            rows: rows as u32,
            cols: shape.cols,
            t: shape.t,
        };
        let out = floats(&vec![f32::NAN; t * rows], t, rows, dev)?;
        let (w, tab, xt) = (
            words(&wb, dev)?,
            ints(sk::tab_of(fmt), dev)?,
            floats(&x, t, cols, dev)?,
        );
        sk::gemv::gemv_into(&a, true, &w, &tab, &xt, &out)?;
        let got = host(&out)?;
        for ti in 0..t {
            for r in 0..rows {
                let (wr, xr) = (
                    &dec[r * cols..(r + 1) * cols],
                    &x[ti * cols..(ti + 1) * cols],
                );
                let (mut want, mut scale) = (0.0f64, 0.0f64);
                for (wv, xv) in wr.iter().zip(xr) {
                    let p = f64::from(*wv) * f64::from(*xv);
                    want += p;
                    scale += p.abs();
                }
                let g = f64::from(got[ti * rows + r]);
                if (g - want).abs() > 1e-4 * scale.max(1e-30) {
                    return Err(Error::InvalidInput(format!(
                        "b22: out[{ti}, {r}]: {g} vs {want} ({})",
                        shape.fmt
                    )));
                }
            }
        }
        Ok(())
    }
}

/// `n` seeded blocks of `fmt` (the M4-C5 scheme: random bytes, finite f16 scale fields).
fn seeded_blocks(fmt: u32, n: usize, seed: u64) -> Vec<u8> {
    let fields: &[usize] = match fmt {
        sk::F_Q4_1 | sk::F_Q5_1 => &[0, 2],
        sk::F_Q2_K => &[80, 82],
        _ => &[0],
    };
    let bb = sk::bb_of(fmt, 0);
    let mut rnd = Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| rnd.next() as u8).collect();
        for &o in fields {
            let v = half::f16::from_f32(rnd.unit() * 0.06);
            b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        out.extend(b);
    }
    out
}

/// The host decode of `blocks` (the format plugin, bit-exact with ggml's `dequantize_row_*`).
fn host_decode(fmt: u32, blocks: &[u8]) -> Result<Vec<f32>> {
    let f = QuantRegistry::require(sk::name_of(fmt))?;
    let (bb, qk) = (sk::bb_of(fmt, 0), sk::qk_of(fmt, 0));
    let mut v = vec![0f32; qk];
    let mut out = Vec::new();
    for c in blocks.chunks_exact(bb) {
        f.decode_block(c, &mut v)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

/// The packed words of `bytes` (+ the two zero words of the upload) on `dev`.
fn words(bytes: &[u8], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let mut w = Vec::with_capacity(bytes.len() / 4 + 1);
    for c in bytes.chunks(4) {
        let mut b = [0u8; 4];
        b[..c.len()].copy_from_slice(c);
        w.push(i32::from_le_bytes(b));
    }
    w.extend([0, 0]);
    let n = w.len();
    Tensor::<1, Int>::from_data(TensorData::new(w, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b22: weight upload: {e:?}")))
}

/// A vector of `i32` on `dev`.
fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b22: upload: {e:?}")))
}

/// A `[rows, cols]` f32 tensor on `dev`.
fn floats(v: &[f32], rows: usize, cols: usize, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v.to_vec(), [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b22: upload: {e:?}")))
}

/// The words of a tensor back on the host.
fn host(t: &CubeTensor) -> Result<Vec<f32>> {
    let b = t
        .client
        .read_one(t.handle.clone())
        .map_err(|e| Error::Internal(format!("b22: {e}")))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&b).to_vec())
}

konyok_core::register!(KkRegistry, Pair);
