// SPDX-License-Identifier: Apache-2.0

//! Task M4-B23 (H, T-KK;  §2 T-KK, §4.3 row B23): keep-or-kill pair `b23`,
//! op `gemv`, formats [f32, f16, bf16], back end `cube`.
//! Incumbent: q:plain.rs::plain_gemv (+ _seg). Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::sk::kk_prelude::*;
use burn::tensor::Tensor as BTensor;
use konyok_kernel::{Rng, read_f32, upload_f32};

/// The relative tolerance of the f64 reference check (the `SkProblem` harness of M4-C5,
/// `tests/sk_fast.rs`).
const REL_TOL: f64 = 1e-4;

/// The four buffers of one problem on the device: `[w, tab, x, out]`.
type Buffers = (CubeTensor, CubeTensor, CubeTensor, CubeTensor);

/// `b23`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b23"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:plain.rs::plain_gemv"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["f32", "f16", "bf16"]
    }
    fn backend(&self) -> &'static str {
        "cube"
    }
    fn shapes(&self) -> Vec<KkShape> {
        let s = |fmt: &'static str, rows: u32, cols: u32| {
            [1, 4, 512].map(move |t| KkShape {
                fmt: fmt.into(),
                rows,
                cols,
                t,
            })
        };
        s("f32", 384, 5120)
            .into_iter()
            .chain(s("f16", 5120, 9216))
            .chain(s("bf16", 248320, 5120))
            .collect()
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let fmt = sk::FORMATS
            .iter()
            .copied()
            .find(|&f| sk::name_of(f) == shape.fmt.as_str())
            .ok_or_else(|| {
                Error::InvalidInput(format!("b23: {} is not a skeleton format", shape.fmt))
            })?;
        let (rows, cols, t) = (
            shape.rows.min(64) as usize,
            shape.cols as usize,
            shape.t as usize,
        );
        if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(sk::qk_of(fmt, 0)) {
            return Err(Error::InvalidInput(format!("b23: bad shape {shape:?}")));
        }
        let a = SkArgs {
            fmt,
            group: 0,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let label = format!("b23/{}-{}x{}-t{}", sk::name_of(fmt), rows, cols, t);
        let vals = Rng::from_label(&format!("{label}/w")).activations(rows * cols);
        let (bytes, dec) = plain(fmt, &vals)?;
        let xs = Rng::from_label(&format!("{label}/x")).activations(t * cols);
        let (w, tab, xt, out) = problem(dev, &a, &bytes, &sk::tab_of(fmt), &xs)?;
        sk::gemv::gemv_into(&a, true, &w, &tab, &xt, &out)?;
        let got = read_f32(out)?;
        for (ti, row) in got.chunks(rows).enumerate() {
            let xr = &xs[ti * cols..(ti + 1) * cols];
            for (r, &g) in row.iter().enumerate() {
                let wr = &dec[r * cols..(r + 1) * cols];
                let (dot, mag) = wr
                    .iter()
                    .zip(xr)
                    .fold((0f64, 0f64), |(dot, mag), (&w, &x)| {
                        let p = f64::from(w) * f64::from(x);
                        (dot + p, mag + p.abs())
                    });
                let g = f64::from(g);
                if (g - dot).abs() > REL_TOL * mag.max(1e-30) {
                    return Err(Error::Internal(format!(
                        "b23: {} ({rows}×{cols}, t {t}) out[{ti}, {r}]: {g} vs the f64 reference {dot}",
                        sk::name_of(fmt)
                    )));
                }
            }
        }
        match LaunchRegistry::get(self.incumbent()) {
            Some(l) => {
                let client = match dev.as_dispatch() {
                    burn::backend::DispatchDevice::Cube(d) => d.client(),
                    _ => return Err(Error::Unsupported("b23: not a CubeCL device".into())),
                };
                let caps = konyok_backend::devcaps::dev_caps(
                    &client,
                    &konyok_backend::BackendCaps {
                        kind: konyok_backend::DeviceKind::Cpu,
                        cubecl_kernels: true,
                        ..Default::default()
                    },
                );
                let cx = LaunchCx {
                    client: &client,
                    device: dev,
                    caps: &caps,
                };
                let args = [fmt, 0, rows as u32, cols as u32, t as u32, 1];
                let out = upload_f32(dev, vec![f32::NAN; t * rows], t, rows)?;
                let bufs = [w, tab, xt, out];
                match l.launch(&cx, &args, &bufs) {
                    Ok(()) => Ok(()),
                    Err(Error::Unsupported(_)) => Ok(()),
                    Err(e) => Err(e),
                }
            }
            None => Ok(()),
        }
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b23: the keep-or-kill bench is a gate job (M4-J1..J3)".into(),
        ))
    }
}

/// The values as the format stores and the device sees them: the packed bytes of the weight
/// (a plain format is one little-endian element per value, `sk`'s plain blocks) and the
/// rounded values, the operands of the f64 reference.
fn plain(fmt: u32, v: &[f32]) -> Result<(Vec<u8>, Vec<f32>)> {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    let mut dec = Vec::with_capacity(v.len());
    match fmt {
        sk::F_F32 => {
            for &x in v {
                bytes.extend(x.to_le_bytes());
                dec.push(x);
            }
        }
        sk::F_F16 => {
            for &x in v {
                let h = half::f16::from_f32(x);
                bytes.extend(h.to_le_bytes());
                dec.push(h.to_f32());
            }
        }
        sk::F_BF16 => {
            for &x in v {
                let h = half::bf16::from_f32(x);
                bytes.extend(h.to_le_bytes());
                dec.push(h.to_f32());
            }
        }
        _ => {
            return Err(Error::InvalidInput(format!(
                "b23: {} is not a plain format",
                sk::name_of(fmt)
            )));
        }
    }
    Ok((bytes, dec))
}

/// The launch's buffers: the packed weight words (+ the two zero words of the upload), the
/// format's grid table, the `[t, cols]` activations and the `[t, rows]` output (NaN).
fn problem(
    dev: &konyok_backend::Device,
    a: &SkArgs,
    bytes: &[u8],
    tab: &[i32],
    xs: &[f32],
) -> Result<Buffers> {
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
    let w = BTensor::<1, Int>::from_data(TensorData::new(w, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Unsupported("b23: not a cube device".into()))?;
    let n = tab.len();
    let tab = BTensor::<1, Int>::from_data(TensorData::new(tab.to_vec(), [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Unsupported("b23: not a cube device".into()))?;
    let xt = upload_f32(dev, xs.to_vec(), a.t as usize, a.cols as usize)?;
    let out = upload_f32(
        dev,
        vec![f32::NAN; a.t as usize * a.rows as usize],
        a.t as usize,
        a.rows as usize,
    )?;
    Ok((w, tab, xt, out))
}

konyok_core::register!(KkRegistry, Pair);
