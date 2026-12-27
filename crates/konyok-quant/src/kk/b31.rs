// SPDX-License-Identifier: Apache-2.0

//! Task M4-B31 (H, T-KK;  §2 T-KK, §4.3 row B31): keep-or-kill pair `b31`,
//! op `gemm`, formats [q8_0, q4_k, q5_k, q6_k], back end `metal`.
//! Incumbent: q:kq.rs konyok_kq_gemm (tops and sg8). Contender: the skeleton `q.sk_gemm_cmma` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::sk::kk_prelude::*;

/// `b31`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b31"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemm_cmma"
    }
    fn incumbent(&self) -> &'static str {
        "q:kq.rs"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q8_0", "q4_k", "q5_k", "q6_k"]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    fn shapes(&self) -> Vec<KkShape> {
        WEIGHTS
            .iter()
            .flat_map(|&(fmt, rows, cols)| {
                [1u32, 4, 512].map(move |t| KkShape {
                    fmt: fmt.to_string(),
                    rows,
                    cols,
                    t,
                })
            })
            .collect()
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let f = QuantRegistry::require(&shape.fmt)?;
        let (fmt, group) = crate::sk::fmt_of(f.codec()).ok_or_else(|| {
            Error::InvalidInput(format!("b31: {} is not a skeleton format", shape.fmt))
        })?;
        let rows = shape.rows.min(64);
        let (cols, t) = (shape.cols, shape.t);
        let qk = crate::sk::qk_of(fmt, group);
        if rows == 0 || cols == 0 || t == 0 || !(cols as usize).is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!("b31: shape {shape:?}")));
        }
        let nb = cols as usize / qk;
        let wb = seeded(fmt, group, rows as usize * nb, 0xC33A ^ u64::from(fmt));
        let dec = decode(fmt, group, &wb)?;
        let mut ar = Rng(17);
        let x: Vec<f32> = (0..t as usize * cols as usize).map(|_| ar.unit()).collect();
        let (wt, tab) = (words(&wb, dev)?, ints(crate::sk::tab_of(fmt), dev)?);
        let xt = floats(x.clone(), t as usize, cols as usize, dev)?;
        let out = floats(
            vec![f32::NAN; t as usize * rows as usize],
            t as usize,
            rows as usize,
            dev,
        )?;

        let args = crate::sk::gemv::SkArgs {
            fmt,
            group,
            rows,
            cols,
            t,
        };
        crate::sk::gemm_cmma::gemm_cmma_into(&args, &wt, &tab, &xt, &out)?;
        let (got, h) = (host(&out)?, |v: f32| half::f16::from_f32(v).to_f32());
        for (i, &g) in got.iter().enumerate() {
            let (ti, r) = (i / rows as usize, i % rows as usize);
            let c = cols as usize;
            let (wr, xr) = (&dec[r * c..][..c], &x[ti * c..][..c]);
            let (mut want, mut scale) = (0.0f64, 0.0f64);
            for (w, x) in wr.iter().zip(xr) {
                let (w, x) = (f64::from(h(*w)), f64::from(h(*x)));
                want += w * x;
                scale += (w * x).abs();
            }
            if (f64::from(g) - want).abs() > 1e-4 * scale.max(1e-30) {
                return Err(Error::Internal(format!(
                    "b31: {} ({rows}, {cols}, {t}) out[{ti}, {r}]: {g} vs {want}",
                    shape.fmt
                )));
            }
        }

        let Some(l) = LaunchRegistry::get("q.kq_gemm") else {
            return Err(Error::Unsupported(format!(
                "b31: incumbent {} has no launcher",
                self.incumbent()
            )));
        };
        let client = wt.client.clone();
        let caps = konyok_backend::devcaps::dev_caps(
            &client,
            &konyok_backend::BackendCaps {
                kind: konyok_backend::DeviceKind::Cpu,
                cubecl_kernels: true,
                ..Default::default()
            },
        );
        let kfmt = match shape.fmt.as_str() {
            "q8_0" => crate::cube::kq::KqFmt::Q8_0,
            "q4_k" => crate::cube::kq::KqFmt::Q4K,
            "q5_k" => crate::cube::kq::KqFmt::Q5K,
            "q6_k" => crate::cube::kq::KqFmt::Q6K,
            other => {
                return Err(Error::InvalidInput(format!(
                    "b31: incumbent format {other}"
                )));
            }
        };
        let tile = crate::cube::tensor_ops::TopsTile::new(64, 64, 4, 32, false);
        let rb = (nb * crate::sk::bb_of(fmt, group)) as u32;
        let mut a = vec![
            tile.ra as u32,
            tile.rt as u32,
            tile.sg as u32,
            tile.ks as u32,
        ];
        a.extend([
            u32::from(tile.db),
            1,
            0,
            1,
            0,
            cols,
            t,
            kfmt.id(),
            rows,
            rb,
            1,
        ]);
        if l.describe(&a, &caps).is_none() {
            return Ok(());
        }
        let inv = floats(vec![0.0], 1, 1, dev)?;
        let bufs = [xt.clone(), inv, wt.clone(), out.clone()];
        let cx = LaunchCx {
            client: &client,
            device: dev,
            caps: &caps,
        };
        match l.launch(&cx, &a, &bufs) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == ErrorKind::Unsupported => Ok(()),
            Err(e) => Err(e),
        }
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b31: the bench is M4-J1..J3's gate job; `time` stays `Unsupported` off it".into(),
        ))
    }
}

/// `n` seeded blocks of `fmt` with finite f16 scales, as the skeleton tests seed them.
fn seeded(fmt: u32, group: u32, n: usize, seed: u64) -> Vec<u8> {
    let (bb, mut r) = (crate::sk::bb_of(fmt, group), Rng(seed));
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
        let scales: &[usize] = match fmt {
            crate::sk::F_Q4_K | crate::sk::F_Q5_K => &[0, 2],
            crate::sk::F_Q6_K => &[208],
            _ => &[0],
        };
        for &o in scales {
            let v = half::f16::from_f32(r.unit() * 0.06);
            b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        out.extend(b);
    }
    out
}

/// The host decode of `blocks` through the format's `decode_block`.
fn decode(fmt: u32, group: u32, blocks: &[u8]) -> Result<Vec<f32>> {
    let f = QuantRegistry::require(crate::sk::name_of(fmt))?;
    let (bb, qk) = (crate::sk::bb_of(fmt, group), crate::sk::qk_of(fmt, group));
    let mut out = Vec::new();
    for c in blocks.chunks_exact(bb) {
        let mut v = vec![0f32; qk];
        f.decode_block(c, &mut v)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

/// `bytes` as packed words (+ the two guard words) on `dev`, and `v` as an int / f32 tensor.
fn words(bytes: &[u8], dev: &burn::tensor::Device) -> Result<CubeTensor> {
    crate::cube::upload_words(bytes, dev)
        .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
        .map_err(|_| Error::Unsupported("b31: not a cube device".into()))
}

fn ints(v: Vec<i32>, dev: &burn::tensor::Device) -> Result<CubeTensor> {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
        .map_err(|_| Error::Unsupported("b31: not a cube device".into()))
}

fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &burn::tensor::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<konyok_backend::burn_cubecl::CubeBackend>()
        .map_err(|_| Error::Unsupported("b31: not a cube device".into()))
}

/// The f32 values of `t` on the host.
fn host(t: &CubeTensor) -> Result<Vec<f32>> {
    let b = t
        .client
        .read_one(t.handle.clone())
        .map_err(|_| Error::Internal("b31: reading the output back".into()))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&b).to_vec())
}

konyok_core::register!(KkRegistry, Pair);
