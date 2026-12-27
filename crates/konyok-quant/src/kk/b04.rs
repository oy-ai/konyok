// SPDX-License-Identifier: Apache-2.0

//! Task M4-B04 (H, T-KK;  §2 T-KK, §4.3 row B04): keep-or-kill pair `b04`,
//! op `gemv`, formats [q2_0, pq2_0], back end `cube`.
//! Incumbent: q:kernels.rs::qgemv_plane. Contender: the skeleton `q.sk_gemv` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.

use crate::sk::kk_prelude::*;

/// `n` seeded blocks of `fmt` at `group` (`sk_common::seeded_blocks`; the affine2 f16 scale at
/// byte 0 is set to a small finite value, so every decoded value is finite).
fn seeded(fmt: u32, group: u32, n: usize, seed: u64) -> Vec<u8> {
    let bb = crate::sk::bb_of(fmt, group);
    let mut r = Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
        let d = half::f16::from_f32(r.unit() * 0.06);
        b[0..2].copy_from_slice(&d.to_le_bytes());
        out.extend(b);
    }
    out
}

/// The host decode of `blocks` (`sk_common::decode`, through `QuantFormat::decode_block`).
fn decode(name: &str, blocks: &[u8]) -> Result<Vec<f32>> {
    let f = crate::QuantRegistry::require(name)?;
    let qk = f.block_elems();
    let mut out = Vec::with_capacity(blocks.len() / f.block_bytes() * qk);
    let mut v = vec![0f32; qk];
    for c in blocks.chunks_exact(f.block_bytes()) {
        f.decode_block(c, &mut v)?;
        out.extend_from_slice(&v);
    }
    Ok(out)
}

/// `w` as a 1-D tensor on `dev` (`sk_common::ints`).
fn on_dev(w: Vec<i32>, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    let n = w.len();
    Tensor::<1, Int>::from_data(TensorData::new(w, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Internal("b04: not a CubeCL tensor".into()))
}

/// Packed words of `bytes` (+ the two zero words of the upload; `sk_common::words`).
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
    on_dev(w, dev)
}

/// `v` as a [rows, cols] f32 tensor on `dev` (`sk_common::floats`).
fn floats(v: Vec<f32>, rows: u32, cols: u32, dev: &konyok_backend::Device) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(v, [rows as usize, cols as usize]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Internal("b04: not a CubeCL tensor".into()))
}

/// The f32 values of `t` on the host (`sk_common::host`).
fn host(t: &CubeTensor) -> Result<Vec<f32>> {
    let b = t
        .client
        .read_one(t.handle.clone())
        .map_err(|_| Error::Internal("b04: reading the output back".into()))?;
    Ok(bytemuck::cast_slice::<u8, f32>(&b).to_vec())
}

/// `b04`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b04"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "q.sk_gemv"
    }
    fn incumbent(&self) -> &'static str {
        "q:kernels.rs::qgemv_plane"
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
        let group = match shape.fmt.as_str() {
            "q2_0" => 64u32,
            "pq2_0" => 128u32,
            f => return Err(Error::InvalidInput(format!("b04: format {f}"))),
        };
        let (fmt, rows, cols, t) = (
            crate::sk::F_AFFINE2,
            shape.rows.min(64),
            shape.cols,
            shape.t,
        );
        let qk = crate::sk::qk_of(fmt, group);
        if rows == 0 || t == 0 || cols == 0 || !(cols as usize).is_multiple_of(qk) {
            return Err(Error::InvalidInput(format!("b04: shape {shape:?}")));
        }
        let nb = rows as usize * cols as usize / qk;
        let blocks = seeded(
            fmt,
            group,
            nb,
            0xC0FFEE ^ u64::from(fmt) ^ u64::from(rows) << 8,
        );
        let dec = decode(&shape.fmt, &blocks)?;
        let mut r = Rng(77 + u64::from(rows));
        let x: Vec<f32> = (0..t as usize * cols as usize).map(|_| r.unit()).collect();
        let w = words(&blocks, dev)?;
        let tab = on_dev(crate::sk::tab_of(fmt), dev)?;
        let xt = floats(x.clone(), t, cols, dev)?;
        let out = floats(vec![f32::NAN; t as usize * rows as usize], t, rows, dev)?;
        crate::sk::gemv::gemv_into(
            &crate::sk::gemv::SkArgs {
                fmt,
                group,
                rows,
                cols,
                t,
            },
            true,
            &w,
            &tab,
            &xt,
            &out,
        )?;
        let got = host(&out)?;
        for ti in 0..t {
            for row in 0..rows {
                let (i, j) = (ti as usize * cols as usize, row as usize * cols as usize);
                let wr = &dec[j..j + cols as usize];
                let xr = &x[i..i + cols as usize];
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
                let g = f64::from(got[ti as usize * rows as usize + row as usize]);
                if !g.is_finite() || (g - want).abs() > 1e-4 * scale {
                    return Err(Error::Internal(format!(
                        "b04: out[{ti}, {row}] is {g}, the f64 reference is {want} ({shape:?})"
                    )));
                }
            }
        }
        let Some(l) = LaunchRegistry::get("q.plane") else {
            return Err(Error::Unsupported(format!(
                "b04: no launcher for {}",
                self.incumbent()
            )));
        };
        let client = match dev.as_dispatch() {
            burn::backend::DispatchDevice::Cube(d) => d.client(),
            _ => {
                return Err(Error::Unsupported(format!(
                    "b04: {} is not a CubeCL device",
                    self.backend()
                )));
            }
        };
        let bc = konyok_backend::BackendCaps {
            kind: konyok_backend::DeviceKind::Cpu,
            cubecl_kernels: true,
            ..Default::default()
        };
        let caps = konyok_backend::devcaps::dev_caps(&client, &bc);
        let rb = cols as usize / qk * crate::sk::bb_of(fmt, group);
        let a = [
            rows,
            cols,
            t,
            rb as u32,
            group,
            crate::cube::kernels::MODE_F32,
        ];
        if l.describe(&a, &caps).is_none() {
            return Ok(());
        }
        let cx = LaunchCx {
            client: &client,
            device: dev,
            caps: &caps,
        };
        let xq = on_dev(vec![0; 4], dev)?;
        let xd = on_dev(vec![0; 1], dev)?;
        let out2 = floats(vec![0.0; t as usize * rows as usize], t, rows, dev)?;
        l.launch(&cx, &a, &[w, xq, xd, xt, out2])?;
        Ok(())
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b04: the cold medians are the M4-J1..J3 bench job".into(),
        ))
    }
}

konyok_core::register!(KkRegistry, Pair);
