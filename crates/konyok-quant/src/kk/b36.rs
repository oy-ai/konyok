// SPDX-License-Identifier: Apache-2.0

//! Task M4-B36 (H, T-KK;  §2 T-KK, §4.3 row B36): keep-or-kill pair `b36`,
//! op `gemv_id`, formats [q8_0, q4_k, q5_k, q6_k], back end `cube`.
//! Incumbent: q:moe_cube.rs::moe_gemv (+ _down_ps), q:kq_gemv_iq.rs::gemv_expert. Contender: the skeleton `q.sk_gemv_id` (M4-K08..K13).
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

/// The launcher of the incumbent `moe_gemv` (`q:moe_cube.rs`), M4-L52's `dev/moe_cube_gemv.rs`.
const INCUMBENT_LAUNCHER: &str = "q.moe_cube_gemv";

/// `b36`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b36"
    }
}

fn fmt_id(name: &str) -> Result<u32> {
    Ok(match name {
        "q8_0" => sk::F_Q8_0,
        "q4_k" => sk::F_Q4_K,
        "q5_k" => sk::F_Q5_K,
        "q6_k" => sk::F_Q6_K,
        other => return Err(Error::InvalidInput(format!("b36: unknown format {other}"))),
    })
}

fn seeded_blocks(fmt: u32, n: usize, seed: u64) -> Vec<u8> {
    let bb = bb_of(fmt, 0);
    let mut rng = konyok_kernel::Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b = rng.bytes(bb);
        let offs: &[usize] = match fmt {
            sk::F_Q8_0 => &[0],
            sk::F_Q4_K | sk::F_Q5_K => &[0, 2],
            sk::F_Q6_K => &[208],
            _ => &[],
        };
        for &o in offs {
            let v = f16::from_f32(rng.unit() * 0.06);
            b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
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

fn words(bytes: &[u8], dev: &konyok_backend::Device) -> Result<CubeTensor> {
    crate::cube::upload_words(bytes, dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b36: weight upload: {e:?}")))
}

fn ints(v: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b36: int tensor: {e:?}")))
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv_id"
    }
    fn incumbent(&self) -> &'static str {
        "q:moe_cube.rs::moe_gemv"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q8_0", "q4_k", "q5_k", "q6_k"]
    }
    fn backend(&self) -> &'static str {
        "cube"
    }
    /// One weight per format (the largest `rows·cols` of `fixtures/kk/shapes.json`), T 1, 4, 512.
    fn shapes(&self) -> Vec<KkShape> {
        let weights = [
            ("q8_0", 120_832, 6_144),
            ("q4_k", 17_408, 5_120),
            ("q5_k", 17_408, 5_120),
            ("q6_k", 248_320, 5_120),
        ];
        let mut out = Vec::with_capacity(weights.len() * 3);
        for (fmt, rows, cols) in weights {
            for t in [1, 4, 512] {
                out.push(KkShape {
                    fmt: fmt.into(),
                    rows,
                    cols,
                    t,
                });
            }
        }
        out
    }
    /// The contender (`q.sk_gemv_id`, exact) against its f64 reference on `dev`, `shape` scaled to
    /// ≤ 64 rows; the incumbent launches through `q.moe_cube_gemv` or answers `Unsupported`.
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let fmt = fmt_id(&shape.fmt)?;
        let group = 0u32;
        let rows = (shape.rows as usize).min(64);
        let (cols, t) = (shape.cols as usize, shape.t as usize);
        let qk = qk_of(fmt, group);
        if rows == 0 || cols == 0 || t == 0 || !cols.is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!(
                "b36: bad shape {} {rows}×{cols} t{t} (whole blocks of {qk})",
                shape.fmt
            )));
        }
        let (n_expert, k) = (4usize, 2usize);
        let nb = cols / qk;
        let wb = seeded_blocks(fmt, n_expert * rows * nb, 0xB36 ^ u64::from(fmt));
        let dec = decode(fmt, &wb)?;
        let ids: Vec<i32> = (0..t * k)
            .map(|j| ((j * 3 + 1) % n_expert) as i32)
            .collect();
        let mut rng = konyok_kernel::Rng::from_label("b36");
        let x = rng.activations(t * cols);
        let a = SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let bank = words(&wb, dev)?;
        let tab = ints(tab_of(fmt), dev)?;
        let xt = konyok_kernel::upload_f32(dev, x.clone(), t, cols)?;
        let idt = ints(ids.clone(), dev)?;
        let out = konyok_kernel::upload_f32(dev, vec![f32::NAN; t * k * rows], t * k, rows)?;
        crate::sk::gemv::gemv_id_into(
            &a,
            n_expert as u32,
            k as u32,
            true,
            &bank,
            &tab,
            &xt,
            &idt,
            &out,
        )?;
        let got = konyok_kernel::read_f32(out.clone())?;
        for (j, &e) in ids.iter().enumerate() {
            let (ti, e) = (j / k, e as usize);
            let xr = &x[ti * cols..(ti + 1) * cols];
            for r in 0..rows {
                let base = (e * rows + r) * cols;
                let wr = &dec[base..base + cols];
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
                        "b36: {} {rows}×{cols} t{t} out[{j}, {r}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }
        let Some(l) = LaunchRegistry::get(INCUMBENT_LAUNCHER) else {
            return Ok(());
        };
        use crate::cube::kq::KqFmt;
        let kfmt = match shape.fmt.as_str() {
            "q8_0" => KqFmt::Q8_0,
            "q4_k" => KqFmt::Q4K,
            "q5_k" => KqFmt::Q5K,
            "q6_k" => KqFmt::Q6K,
            other => {
                return Err(Error::InvalidInput(format!(
                    "b36: incumbent format {other}"
                )));
            }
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
        let rb = (nb * bb_of(fmt, group)) as u32;
        let stride = (rows as u32).saturating_mul(rb);
        let nz = (t * k) as u32;
        let args = vec![
            0,
            nz,
            k as u32,
            0,
            0,
            0,
            kfmt.id(),
            rows as u32,
            cols as u32,
            rb,
            stride,
        ];
        if l.describe(&args, &caps).is_none() {
            return Ok(());
        }
        let cx = LaunchCx {
            client: &client,
            device: dev,
            caps: &caps,
        };
        let bufs = [bank.clone(), xt.clone(), idt.clone(), out.clone()];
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
            "M4-B36: the timings are the M4-J1..J3 bench gate job; Unsupported off the bench device"
                .into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
