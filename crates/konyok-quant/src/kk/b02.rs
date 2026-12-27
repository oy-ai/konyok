// SPDX-License-Identifier: Apache-2.0

//! Task M4-B02 (H, T-KK;  §2 T-KK, §4.3 row B02): keep-or-kill pair `b02`,
//! op `gemv`, formats [q2_0, pq2_0], back end `cuda`.
//! Incumbent: q:q8f.rs::qgemv_q8f / qgemv_q8s. Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::sk::kk_prelude::*;

use crate::sk::gemv::gemv_into;

/// The launcher of the incumbent (`qgemv_q8f`), M4-L69's `dev/q8f_gemv.rs`.
const INCUMBENT_LAUNCHER: &str = "q.q8f_gemv";

/// `b02`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b02"
    }
}

/// The seeded weight blocks (`rows × cols`) of `format`: random codes with a finite f16 scale.
fn seeded(format: &dyn QuantFormat, rows: usize, cols: usize) -> Result<Vec<u8>> {
    let (be, bb) = (format.block_elems(), format.block_bytes());
    if be == 0 || bb == 0 || !cols.is_multiple_of(be) {
        return Err(Error::InvalidInput(format!(
            "b02: {} does not divide {cols} values",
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
        if bb >= 2 {
            let d = half::f16::from_f32(0.01 + 0.04 * ((next() % 1000) as f32 / 1000.0));
            blk[..2].copy_from_slice(&d.to_le_bytes());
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
        .map_err(|_| Error::Internal("b02: the weight upload is not a CubeCL tensor".into()))
}

/// `v` as a `[rows, cols]` f32 tensor on `dev`.
fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Internal("b02: the tensor is not CubeCL".into()))
}

/// `v` as an i32 tensor on `dev`.
fn ints(v: Vec<i32>, dev: &Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Internal("b02: the table is not a CubeCL tensor".into()))
}

/// The Q8_1 bytes of `x` (contiguous f32, whole blocks of 32) in the `q8_1_quantize_w` layout
/// (`konyok_ops::q8` scratch: `[codes 8·n | scales n | sums n]` words): per block the 8 code words of
/// the kernel's warp packing, the f16-rounded scale and the sum of the codes.
fn q8_1_bytes(x: &[f32]) -> Vec<u8> {
    let blocks = crate::act::quantize_q8_1_cuda(x);
    let mut out = vec![0u8; blocks.len() * 40];
    for (b, blk) in blocks.iter().enumerate() {
        let o = b * 40;
        for wi in 0..8usize {
            let (h, i) = (wi / 4, wi % 4);
            let mut word = 0u32;
            for m in 0..4usize {
                word |= u32::from(blk.qs[16 * h + 4 * m + i] as u8) << (8 * m);
            }
            out[o + wi * 4..o + wi * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out[o + 32..o + 36].copy_from_slice(&blk.d.to_bits().to_le_bytes());
        let s: i32 = blk.qs.iter().map(|&q| i32::from(q)).sum();
        out[o + 36..o + 40].copy_from_slice(&s.to_le_bytes());
    }
    out
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:q8f.rs::qgemv_q8f"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q2_0", "pq2_0"]
    }
    fn backend(&self) -> &'static str {
        "cuda"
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
                rows: 248_320,
                cols: 5_120,
                t: 1,
            },
            KkShape {
                fmt: "pq2_0".into(),
                rows: 248_320,
                cols: 5_120,
                t: 4,
            },
            KkShape {
                fmt: "pq2_0".into(),
                rows: 248_320,
                cols: 5_120,
                t: 512,
            },
        ]
    }
    fn check(&self, dev: &Device, shape: &KkShape) -> Result<()> {
        let format = QuantRegistry::require(&shape.fmt)?;
        let (fmt, group) = sk::fmt_of(format.codec()).ok_or_else(|| {
            Error::Unsupported(format!("b02: format {} has no skeleton", shape.fmt))
        })?;
        let rows = shape.rows.min(64) as usize;
        let cols = shape.cols as usize;
        let t = shape.t as usize;
        let (be, bb) = (format.block_elems(), format.block_bytes());
        let wb = seeded(format, rows, cols)?;
        let decoded = decode(format, &wb)?;
        let x = acts(t * cols, 0x02 ^ u64::from(shape.rows));
        let a = SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let w = words(&wb, dev)?;
        let tab = ints(sk::tab_of(fmt), dev)?;
        let xt = floats(x.clone(), t, cols, dev)?;

        let out = floats(vec![f32::NAN; t * rows], t, rows, dev)?;
        gemv_into(&a, true, &w, &tab, &xt, &out)?;
        let got = konyok_kernel::read_f32(out.clone())?;
        for ti in 0..t {
            for r in 0..rows {
                let (wr, xr) = (
                    &decoded[r * cols..(r + 1) * cols],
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
                        "b02: {} ({rows}, {cols}, {t}) out[{ti}, {r}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }

        let Some(l) = LaunchRegistry::get(INCUMBENT_LAUNCHER) else {
            return Ok(());
        };
        let client = xt.client.clone();
        let caps = konyok_backend::devcaps::dev_caps(
            &client,
            &konyok_backend::BackendCaps {
                kind: konyok_backend::DeviceKind::Cpu,
                cubecl_kernels: true,
                ..Default::default()
            },
        );
        let rb = cols / be * bb;
        let args = [rows as u32, rb as u32, group, t as u32, cols as u32];
        if l.describe(&args, &caps).is_none() {
            return Ok(());
        }
        let n_blocks = t * cols / 32;
        let qx = words(&q8_1_bytes(&x), dev)?;
        let (xq, xd, xs) = konyok_ops::q8::views(&qx, n_blocks);
        let cx = LaunchCx {
            client: &client,
            device: dev,
            caps: &caps,
        };
        let bufs = [w.clone(), xq, xd, xs, out.clone()];
        match l.launch(&cx, &args, &bufs) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == ErrorKind::Unsupported => Ok(()),
            Err(e) => Err(e),
        }
    }
    fn time(&self, _dev: &Device, _shape: &KkShape) -> Result<KkTime> {
        Err(Error::Unsupported(
            "b02: the cold medians are a gate job (M4-J1..J3)".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
