// SPDX-License-Identifier: Apache-2.0

//! Task M4-B27 (H, T-KK;  §2 T-KK, §4.3 row B27): keep-or-kill pair `b27`,
//! op `gemm`, formats [q2_0, pq2_0], back end `cube`.
//! Incumbent: q:kernels.rs::qgemm_f32_sg. Contender: the skeleton `q.sk_gemm_cmma` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! Replace every `not_yet` stub and `// STUB` marker of M4-B27.

use crate::sk::kk_prelude::*;

/// `b27`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b27"
    }
}

/// The skeleton format id and affine group of a weight format (`sk/mod.rs::name_of`: `affine2`
/// is `q2_0` at group 64, `pq2_0` at 128).
fn affine(name: &str) -> Option<(u32, u32)> {
    match name {
        "q2_0" => Some((crate::sk::F_AFFINE2, 64)),
        "pq2_0" => Some((crate::sk::F_AFFINE2, 128)),
        _ => None,
    }
}

/// `n` seeded blocks of the affine format at `group` (`tests/sk_common::seeded_blocks`: random
/// bytes, the f16 scale at byte 0 set to a small finite value).
fn blocks(group: u32, n: usize, seed: u64) -> Vec<u8> {
    let bb = crate::sk::bb_of(crate::sk::F_AFFINE2, group);
    let mut r = Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
        b[0..2].copy_from_slice(&half::f16::from_f32(r.unit() * 0.06).to_le_bytes());
        out.extend(b);
    }
    out
}

/// The f32 tensor `[rows, cols]` of `v` on `dev`.
fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|e| Error::Internal(format!("b27: not a CubeCL tensor ({e:?})")))
}

impl Pair {
    /// The incumbent launches through its launcher `q.gemm_f32_sg` (M4-S5f's id of
    /// `q:kernels.rs::qgemm_f32_sg`; the M4-J0 fixtures instantiate it), args `[rows, k, tokens,
    /// rb, group, kind, ft, fr, sg_t, sg_r]`, bufs `[w, x, padded]`, or answers `Unsupported`.
    fn launch_incumbent(
        &self,
        dev: &konyok_backend::Device,
        shape: &KkShape,
        w: &CubeTensor,
        x: &CubeTensor,
    ) -> Result<()> {
        let Some(l) = LaunchRegistry::get("q.gemm_f32_sg") else {
            return Ok(());
        };
        let burn::backend::DispatchDevice::Cube(d) = dev.as_dispatch() else {
            return Ok(());
        };
        let Some((fmt, group)) = affine(&shape.fmt) else {
            return Ok(());
        };
        let client = d.client();
        let bc = konyok_backend::BackendCaps {
            kind: konyok_backend::DeviceKind::Cpu,
            cubecl_kernels: true,
            ..Default::default()
        };
        let caps = konyok_backend::devcaps::dev_caps(&client, &bc);
        let cx = LaunchCx {
            client: &client,
            device: dev,
            caps: &caps,
        };
        let rows = shape.rows.min(64);
        let tile = crate::cube::SgTile::for_shape(shape.t as usize, shape.cols as usize);
        let a = [
            rows,
            shape.cols,
            shape.t,
            crate::sk::bb_of(fmt, group) as u32,
            group,
            crate::cube::kernels::KIND_AFFINE2,
            tile.ft as u32,
            tile.fr as u32,
            tile.sg_t as u32,
            tile.sg_r as u32,
        ];
        if l.describe(&a, &caps).is_none() {
            return Ok(());
        }
        let tiles_t = (shape.t as usize).div_ceil(tile.tokens());
        let padded = floats(
            vec![0.0; tiles_t * tile.tokens() * rows as usize],
            tiles_t * tile.tokens(),
            rows as usize,
            dev,
        )?;
        match l.launch(&cx, &a, &[w.clone(), x.clone(), padded]) {
            Ok(()) | Err(Error::Unsupported(_)) => {}
            Err(e) => return Err(e),
        }
        Ok(())
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemm_cmma"
    }
    fn incumbent(&self) -> &'static str {
        "q:kernels.rs::qgemm_f32_sg"
    }
    fn formats(&self) -> &'static [&'static str] {
        &["q2_0", "pq2_0"]
    }
    fn backend(&self) -> &'static str {
        "cube"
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
        let Some((fmt, group)) = affine(&shape.fmt) else {
            return Err(Error::InvalidInput(format!(
                "b27: unknown format {}",
                shape.fmt
            )));
        };
        let (rows, cols, t) = (
            shape.rows.min(64) as usize,
            shape.cols as usize,
            shape.t as usize,
        );
        let qk = crate::sk::qk_of(fmt, group);
        let bb = crate::sk::bb_of(fmt, group);
        let wb = blocks(
            group,
            rows * (cols / qk),
            0xC33A ^ u64::from(fmt) ^ (rows as u64) << 8,
        );
        let mut dec = vec![0f32; rows * cols];
        for (i, c) in wb.chunks_exact(bb).enumerate() {
            crate::decode_2bit(&shape.fmt, c, &mut dec[i * qk..(i + 1) * qk], qk)?;
        }
        let mut r = Rng(77 + rows as u64);
        let x: Vec<f32> = (0..t * cols).map(|_| r.unit()).collect();
        let a = crate::sk::gemv::SkArgs {
            fmt,
            group,
            rows: rows as u32,
            cols: cols as u32,
            t: t as u32,
        };
        let w = crate::cube::upload_words(&wb, dev)
            .try_into_primitive::<CubeBackend>()
            .map_err(|e| Error::Internal(format!("b27: w ({e:?})")))?;
        let (tab_v, xt) = (crate::sk::tab_of(fmt), floats(x.clone(), t, cols, dev)?);
        let n = tab_v.len();
        let tab = Tensor::<1, Int>::from_data(TensorData::new(tab_v, [n]), dev)
            .try_into_primitive::<CubeBackend>()
            .map_err(|e| Error::Internal(format!("b27: tab ({e:?})")))?;
        let out = floats(vec![f32::NAN; t * rows], t, rows, dev)?;
        crate::sk::gemm_cmma::gemm_cmma_into(&a, &w, &tab, &xt, &out)?;
        let h = |v: f32| half::f16::from_f32(v).to_f32();
        let got = out
            .client
            .read_one(out.handle.clone())
            .map_err(|e| Error::Internal(format!("b27: read_one ({e:?})")))
            .map(|b| bytemuck::cast_slice::<u8, f32>(&b).to_vec())?;
        for ti in 0..t {
            for ri in 0..rows {
                let (wr, xr) = (
                    &dec[ri * cols..(ri + 1) * cols],
                    &x[ti * cols..(ti + 1) * cols],
                );
                let want: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(w, xv)| f64::from(h(*w)) * f64::from(h(*xv)))
                    .sum();
                let scale: f64 = wr
                    .iter()
                    .zip(xr)
                    .map(|(w, xv)| (f64::from(h(*w)) * f64::from(h(*xv))).abs())
                    .sum::<f64>()
                    .max(1e-30);
                let g = f64::from(got[ti * rows + ri]);
                if (g - want).abs() > 1e-4 * scale {
                    return Err(Error::Internal(format!(
                        "b27: {} ({rows}, {cols}, {t}) out[{ti}, {ri}]: {g} vs {want}",
                        shape.fmt
                    )));
                }
            }
        }
        self.launch_incumbent(dev, shape, &w, &xt)
    }
    fn time(&self, _dev: &konyok_backend::Device, _shape: &KkShape) -> Result<KkTime> {
        Err(Error::Unsupported(
            "b27: timings are the M4-J1..J3 bench job".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
