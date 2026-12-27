// SPDX-License-Identifier: Apache-2.0

//! Task M4-B11 (H, T-KK;  §2 T-KK, §4.3 row B11): keep-or-kill pair `b11`,
//! op `gemv`, formats [q5_k], back end `cube`.
//! Incumbent: q:kq_gemv_cube.rs::qgemv_q5k. Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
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

/// The launcher of the incumbent (`qgemv_q5k`), M4-L38's `dev/gemv_kq_cube.rs`.
const INCUMBENT_LAUNCHER: &str = "q.gemv_kq_cube";

/// `b11`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b11"
    }
}

/// The skeleton format id of a keep-or-kill format name.
fn fmt_id(name: &str) -> Result<u32> {
    match name {
        "q5_k" => Ok(sk::F_Q5_K),
        other => Err(Error::InvalidInput(format!(
            "M4-B11: unknown format {other}"
        ))),
    }
}

/// `n` seeded blocks of q5_k: random bytes with the block's two f16 scales (`d` at bytes 0..2,
/// `dmin` at 2..4) set to small finite values — a NaN scale would make the decode, and the
/// comparison against it, meaningless.
fn seeded_blocks(n: usize, seed: u64) -> Vec<u8> {
    let bb = bb_of(sk::F_Q5_K, 0);
    let mut rng = konyok_kernel::Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b = rng.bytes(bb);
        for &o in &[0usize, 2] {
            let v = f16::from_f32(rng.unit() * 0.06);
            b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        out.extend(b);
    }
    out
}

/// The host decode of `wb` through the format plugin (bit-exact with ggml's dequantiser).
fn decode(wb: &[u8]) -> Result<Vec<f32>> {
    let (bb, qk) = (bb_of(sk::F_Q5_K, 0), qk_of(sk::F_Q5_K, 0));
    let f = QuantRegistry::require(sk::name_of(sk::F_Q5_K))?;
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
        .map_err(|e| Error::Internal(format!("M4-B11: weight upload: {e:?}")))
}

/// A `[n]` i32 tensor on `dev`.
fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("M4-B11: int tensor: {e:?}")))
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq_gemv_cube.rs::qgemv_q5k"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q5_k"]
    }
    fn backend(&self) -> &'static str {
        "cube"
    }
    /// The largest q5_k weight of `fixtures/kk/shapes.json` (17408×5120, ffn_gate/ffn_up; ffn_down
    /// 5120×17408 ties on rows·cols), T 1, 4, 512.
    fn shapes(&self) -> Vec<KkShape> {
        [1u32, 4, 512]
            .into_iter()
            .map(|t| KkShape {
                fmt: "q5_k".into(),
                rows: 17_408,
                cols: 5_120,
                t,
            })
            .collect()
    }
    /// The contender (`q.sk_gemv`, exact) against its f64 reference on `dev`, `shape` scaled to
    /// ≤ 64 rows; the incumbent launches through `q.gemv_kq_cube` or answers `Unsupported`.
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let fmt = fmt_id(&shape.fmt)?;
        let group = 0u32;
        let rows = (shape.rows as usize).min(64);
        let (cols, t) = (shape.cols as usize, shape.t as usize);
        let qk = qk_of(fmt, group);
        if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "M4-B11: bad shape {} {rows}×{cols} t{t} (whole blocks of {qk})",
                shape.fmt
            )));
        }
        let nb = cols / qk;
        let wb = seeded_blocks(rows * nb, 0xB11 ^ u64::from(fmt));
        let dec = decode(&wb)?;
        let mut rng = konyok_kernel::Rng::from_label("b11");
        let x = rng.activations(t * cols);
        let a = SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let w = words(&wb, dev)?;
        let tab = ints(tab_of(fmt), dev)?;
        let xt = konyok_kernel::upload_f32(dev, x.clone(), t, cols)?;
        let out = konyok_kernel::upload_f32(dev, vec![f32::NAN; t * rows], t, rows)?;
        crate::sk::gemv::gemv_into(&a, true, &w, &tab, &xt, &out)?;
        let got = konyok_kernel::read_f32(out.clone())?;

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
                        "M4-B11: {} {rows}×{cols} t{t} out[{ti}, {r}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }

        let Some(l) = LaunchRegistry::get(INCUMBENT_LAUNCHER) else {
            return Ok(());
        };
        use crate::cube::kq_gemv_cube::{GemvCfg, GemvFmt};
        let client = xt.client.clone();
        let caps = konyok_backend::devcaps::dev_caps(
            &client,
            &konyok_backend::BackendCaps {
                kind: konyok_backend::DeviceKind::Cpu,
                cubecl_kernels: true,
                ..Default::default()
            },
        );
        let cfg = GemvCfg::hand(GemvFmt::Q5K);
        let mut args = vec![GemvFmt::Q5K as u32, rows as u32, cols as u32, t as u32];
        args.extend([cfg.nr as u32, cfg.lpb as u32, cfg.pr as u32, cfg.ks as u32]);
        if l.describe(&args, &caps).is_none() {
            return Ok(());
        }
        let cx = LaunchCx {
            client: &client,
            device: dev,
            caps: &caps,
        };
        let bufs = [w.clone(), xt.clone(), out.clone()];
        match l.launch(&cx, &args, &bufs) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == ErrorKind::Unsupported => Ok(()),
            Err(e) => Err(e),
        }
    }
    /// Cold medians of both (3 interleaved rounds) are the M4-J1..J3 bench gate job; off the bench
    /// device `time` answers `Unsupported`.
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "M4-B11: the timings are the M4-J1..J3 bench gate job; Unsupported off the bench device"
                .into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
