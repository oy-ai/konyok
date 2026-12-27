// SPDX-License-Identifier: Apache-2.0

//! Task M4-B40 (H, T-KK;  §2 T-KK, §4.3 row B40): keep-or-kill pair `b40`,
//! op `gdn, norm`, formats [–], back end `metal`.
//! Incumbent: konyok_gdn_scan vs gdn_chunk_scan; gdn_step_warp vs gdn_step; konyok_add_rms_norm vs add_rms_norm_cube. Contender: the skeleton `gdn.chunk` (M4-K08..K13).
//! Recipe: `shapes` = the entries of `fixtures/kk/shapes.json` (M4-C7, `tools/gates/kk-shapes.py`)
//! whose `fmt` is one of `formats()`: one weight per format (the largest rows·cols), each with
//! T 1, 4 and 512, as `KkShape` literals; `check` = the contender against its f64 reference on
//! `dev` on `shape` scaled to ≤ 64 rows (the `SkProblem` harness of M4-C5), and the incumbent
//! launches through its launcher (`konyok_kernel::launch::LaunchRegistry`) or answers `Unsupported`
//! (an incumbent of another back end than cube-cpu answers `Unsupported`); `time` = cold medians of
//! both, 3 interleaved rounds (CubeCL stamps; `Enc` GPU times for a Metal-native M3 kernel) — the
//! bench is a gate job (M4-J1..J3), `time` may stay `Unsupported` off the bench device.
//! The `M4-B40` stubs are replaced by the recipe above.

use konyok_kernel::kk::prelude::*;
use konyok_kernel::kk::prelude::SplitMix as Rng;
use konyok_ops::NumericsProfile;
use konyok_ops::kernel::KernelCtx;

use crate::cube_kernels::GdnCubeChunked;
use crate::{GdnGates, GdnInputs, GdnKernel, GdnShape};

/// `b40`.
#[derive(Debug)]
pub(crate) struct Pair;

impl Plugin for Pair {
    fn id(&self) -> &'static str {
        "b40"
    }
}

impl KeepOrKill for Pair {
    fn contender(&self) -> &'static str {
        "gdn.chunk"
    }
    fn incumbent(&self) -> &'static str {
        "konyok_gdn_scan"
    }
    fn formats(&self) -> &'static [&'static str] {
        &[]
    }
    fn backend(&self) -> &'static str {
        "metal"
    }
    fn shapes(&self) -> Vec<KkShape> {
        let mut v = Vec::new();
        for t in [4u32, 1, 512] {
            v.push(KkShape {
                fmt: "bf16".into(),
                rows: 4,
                cols: 128,
                t,
            });
        }
        v
    }
    fn check(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<()> {
        let hv = shape.rows as usize;
        let d = shape.cols as usize;
        let t = shape.t as usize;
        let hk = 2usize;
        if hv == 0 || d == 0 || t == 0 || !hv.is_multiple_of(hk) {
            return Err(Error::InvalidInput(format!(
                "b40: shape {shape:?} is not a GDN problem"
            )));
        }
        let (batch, scale) = (1usize, 1.0f64 / (d as f64).sqrt());
        let mut rng = Rng(0x0000_0000_00B4_0B40);
        let q: Vec<f32> = (0..batch * t * hk * d).map(|_| rng.unit()).collect();
        let k: Vec<f32> = (0..batch * t * hk * d).map(|_| rng.unit()).collect();
        let v: Vec<f32> = (0..batch * t * hv * d).map(|_| rng.unit()).collect();
        let state: Vec<f32> = (0..batch * hv * d * d).map(|_| rng.unit()).collect();
        let g: Vec<f32> = (0..batch * t * hv).map(|_| -0.5 * rng.pos()).collect();
        let beta: Vec<f32> = (0..batch * t * hv).map(|_| 0.1 + 0.8 * rng.pos()).collect();

        let gshape = GdnShape {
            d_state: d,
            n_k_heads: hk,
            n_v_heads: hv,
            d_conv: 4,
        };
        let inputs = GdnInputs {
            q: ten(&q, [batch, t, hk, d], dev),
            k: ten(&k, [batch, t, hk, d], dev),
            v: ten(&v, [batch, t, hv, d], dev),
            gates: GdnGates::Activated {
                g: ten(&g, [batch, t, hv], dev),
                beta: ten(&beta, [batch, t, hv], dev),
            },
            state: ten(&state, [batch, hv, d, d], dev),
        };
        let ctx = KernelCtx {
            caps: konyok_backend::BackendCaps::default(),
            numerics: NumericsProfile::F32,
        };
        let (out, new_state) = GdnCubeChunked.forward(&gshape, inputs, &ctx)?;
        let got = host(out)?;
        let got_state = host(new_state)?;

        let mut want = vec![0f64; batch * t * hv * d];
        let mut want_state = vec![0f64; batch * hv * d * d];
        for row in 0..batch * hv {
            let (b, h) = (row / hv, row % hv);
            let mut m: Vec<f64> = state[row * d * d..(row + 1) * d * d]
                .iter()
                .map(|x| f64::from(*x))
                .collect();
            for ti in 0..t {
                let gi = (b * t + ti) * hv + h;
                let decay = f64::from(g[gi]).exp();
                let bt = f64::from(beta[gi]);
                let qb = ((b * t + ti) * hk + h % hk) * d;
                let vb = ((b * t + ti) * hv + h) * d;
                for x in m.iter_mut() {
                    *x *= decay;
                }
                let mut delta = vec![0f64; d];
                for j in 0..d {
                    let s: f64 = (0..d).map(|i| m[j * d + i] * f64::from(k[qb + i])).sum();
                    delta[j] = (f64::from(v[vb + j]) - s) * bt;
                }
                for j in 0..d {
                    for i in 0..d {
                        m[j * d + i] += delta[j] * f64::from(k[qb + i]);
                    }
                }
                for j in 0..d {
                    want[(vb) + j] = (0..d)
                        .map(|i| m[j * d + i] * f64::from(q[qb + i]))
                        .sum::<f64>()
                        * scale;
                }
            }
            want_state[row * d * d..(row + 1) * d * d].copy_from_slice(&m);
        }
        rel_check("out", &got, &want)?;
        rel_check("state", &got_state, &want_state)
    }
    fn time(&self, dev: &konyok_backend::Device, shape: &KkShape) -> Result<KkTime> {
        let _ = (dev, shape);
        Err(Error::Unsupported(
            "b40: the timings are the M4-J1..J3 bench job; none off the bench device".into(),
        ))
    }
}

/// `v` as an f32 tensor of shape `dims` on `dev`.
fn ten<const D: usize>(v: &[f32], dims: [usize; D], dev: &konyok_backend::Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v.to_vec(), dims), dev)
}

/// The f32 values of `t` on the host.
fn host<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    t.into_data()
        .try_into_vec::<f32>()
        .map_err(|e| Error::Backend(format!("b40: read back ({e:?})")))
}

/// `got` within `rel 1e-4` of the f64 reference `want` (the `SkProblem` bar of M4-C5).
fn rel_check(what: &str, got: &[f32], want: &[f64]) -> Result<()> {
    let m = want.iter().fold(0f64, |m, x| m.max(x.abs())).max(1e-30);
    let e = got
        .iter()
        .zip(want)
        .fold(0f64, |e, (g, w)| e.max((f64::from(*g) - w).abs()));
    if e > 1e-4 * m {
        return Err(Error::Backend(format!(
            "b40: {what} {e:.3e} vs the f64 reference (rel 1e-4, max {m:.3e})"
        )));
    }
    Ok(())
}

konyok_core::register!(KkRegistry, Pair);
