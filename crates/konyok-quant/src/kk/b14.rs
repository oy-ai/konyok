// SPDX-License-Identifier: Apache-2.0

//! Task M4-B14 (H, T-KK;  §2 T-KK, §4.3 row B14): keep-or-kill pair `b14`,
//! op `gemv`, formats [q5_k], back end `metal`.
//! Incumbent: q:kq.rs::mv_q5k. Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! Replace every stub of this task (the two `not_yet` calls and the `// STUB` marker).

use crate::sk::kk_prelude::*;

/// `n` seeded blocks of q5_k: random bytes with the block's two f16 scales (`d`, `dmin`, at
/// bytes 0 and 2) set to small finite values — a NaN scale would make the decode, and the
/// comparison against it, meaningless.
fn seeded(n: usize, seed: u64) -> Vec<u8> {
    let bb = crate::sk::bb_of(crate::sk::F_Q5_K, 0);
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| rng.next() as u8).collect();
        for &o in &[0usize, 2] {
            let v = f16::from_f32(rng.unit() * 0.06);
            b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        out.extend(b);
    }
    out
}

/// The i32 words of `v` as a 1-D tensor on `dev`.
fn words_of(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b14: upload: {e:?}")))
}

/// The packed words of `bytes` (+ 2 guard words), as a skeleton launch takes them.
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
    words_of(w, dev)
}

/// The f32 matrix `[rows, cols]` on `dev`.
fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b14: upload: {e:?}")))
}

/// The f32 values of a tensor, on the host.
fn read(t: &CubeTensor) -> Result<Vec<f32>> {
    let b = t
        .client
        .read_one(t.handle.clone())
        .map_err(|e| Error::Internal(format!("b14: read: {e}")))?;
    let mut v = Vec::with_capacity(b.len() / 4);
    for c in b.as_chunks::<4>().0 {
        v.push(f32::from_le_bytes(*c));
    }
    Ok(v)
}

/// `b14`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b14"
    }
}

impl Pair {
    /// The kernel of `q.sk_gemv` (M4-K01's `gemv_into`, exact mode) on `shape` scaled to ≤ 64
    /// rows against its f64 reference within `rel 1e-4` — the `SkProblem` harness of M4-C5
    /// (`tests/sk_fast.rs -- gemv_fast`): seeded blocks, host decode, seeded activations.
    fn run_contender(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let (fmt, group) = (crate::sk::F_Q5_K, 0u32);
        let qk = crate::sk::qk_of(fmt, group);
        let (rows, cols, t) = (
            shape.rows.min(64) as usize,
            shape.cols as usize,
            shape.t as usize,
        );
        if rows == 0 || t == 0 || cols == 0 || !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "b14: shape {shape:?} is not a q5_k gemv problem"
            )));
        }
        let nb = cols / qk;
        let wb = seeded(rows * nb, 0xB14);
        let f = crate::QuantRegistry::require(crate::sk::name_of(fmt))?;
        if (f.block_bytes(), f.block_elems()) != (crate::sk::bb_of(fmt, group), qk) {
            return Err(Error::Internal(format!("b14: {} block layout", f.id())));
        }
        let mut dec = Vec::with_capacity(rows * cols);
        let mut v = vec![0f32; qk];
        for c in wb.chunks_exact(f.block_bytes()) {
            f.decode_block(c, &mut v)?;
            dec.extend_from_slice(&v);
        }
        let mut rng = Rng(0xB15);
        let x: Vec<f32> = (0..t * cols).map(|_| rng.unit()).collect();
        let a = crate::sk::gemv::SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let out = floats(vec![f32::NAN; t * rows], t, rows, dev)?;
        let w = words(&wb, dev)?;
        let tab = words_of(crate::sk::tab_of(fmt), dev)?;
        let xt = floats(x.clone(), t, cols, dev)?;
        crate::sk::gemv::gemv_into(&a, true, &w, &tab, &xt, &out)?;
        let got = read(&out)?;
        if got.len() != t * rows {
            return Err(Error::Internal(format!(
                "b14: {} outputs, expected {}",
                got.len(),
                t * rows
            )));
        }
        for ti in 0..t {
            for row in 0..rows {
                let (wr, xr) = (
                    &dec[row * cols..(row + 1) * cols],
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
                let g = f64::from(got[ti * rows + row]);
                if !g.is_finite() || (g - want).abs() > 1e-4 * scale {
                    return Err(Error::Internal(format!(
                        "b14: out[{ti}, {row}]: {} vs f64 {want} (q5_k {rows}x{cols}, t={t})",
                        got[ti * rows + row]
                    )));
                }
            }
        }
        Ok(())
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq.rs::mv_q5k"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q5_k"]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    fn shapes(&self) -> Vec<KkShape> {
        let shape = |t: u32| KkShape {
            fmt: "q5_k".to_string(),
            rows: 17408,
            cols: 5120,
            t,
        };
        vec![shape(1), shape(4), shape(512)]
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        self.run_contender(dev, shape)?;
        if konyok_kernel::launch::LaunchRegistry::get(self.incumbent()).is_some() {
            return Err(Error::Internal(format!(
                "b14: {:?} resolved as a launcher, but this pair's incumbent is a Metal-native kernel",
                self.incumbent()
            )));
        }
        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b14: the timings are the M4-J1..J3 gate job (the metal bench device)".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
