// SPDX-License-Identifier: Apache-2.0

//! Shared test helpers: the pre-registered tolerances, the dump reader, devices, random inputs.
#![allow(dead_code)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_backend::BackendCaps;
use konyok_gdn::{GdnGates, GdnInputs, GdnShape};
use konyok_ops::{KernelCtx, NumericsProfile};
use std::path::{Path, PathBuf};

pub fn prereg() -> toml::Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/preregistration.toml");
    toml::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

pub fn tol(section: &str, key: &str) -> f32 {
    let v = prereg();
    let x = &v[section][key];
    x.as_float()
        .map(|f| f as f32)
        .or_else(|| x.as_integer().map(|i| i as f32))
        .unwrap_or_else(|| panic!("prereg {section}.{key}"))
}

/// max |a - b| / max(max |b|, 1e-30)
pub fn rel(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let m = want.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-30);
    let e = got.iter().zip(want).fold(0.0f32, |e, (x, y)| {
        if x.is_nan() || y.is_nan() {
            f32::INFINITY
        } else {
            e.max((x - y).abs())
        }
    });
    e / m
}

/// The devices to test on: flex always; the CubeCL CPU runtime when compiled, else Metal;
/// `KONYOK_GDN_DEVICES` (comma separated selectors, e.g. `cuda:0`) overrides.
pub fn devices() -> Vec<(String, Device, BackendCaps)> {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    let sel: Vec<String> = match konyok_gdn::knobs::test::get().devices.as_deref() {
        Some(s) if !s.is_empty() => s.split(',').map(|x| x.trim().to_string()).collect(),
        _ => {
            let mut v = vec!["flex".to_string()];
            let cube = ["cpu", "metal"]
                .into_iter()
                .find(|name| konyok_backend::BackendRegistry::get(name).is_some());
            v.extend(cube.map(str::to_string));
            v
        }
    };
    sel.into_iter()
        .map(|s| {
            let (d, caps) = konyok_backend::open_with_caps(&s.parse().unwrap()).unwrap();
            (s, d, caps)
        })
        .collect()
}

pub fn ctx(caps: BackendCaps, numerics: NumericsProfile) -> KernelCtx {
    KernelCtx { caps, numerics }
}

/// Every registered GDN kernel that can run on `caps` (priority Some).
pub fn gdn_kernels(caps: BackendCaps) -> Vec<&'static dyn konyok_gdn::GdnKernel> {
    let c = ctx(caps, NumericsProfile::F32);
    konyok_gdn::GdnRegistry::all()
        .into_iter()
        .filter(|k| (!k.needs_cubecl() || caps.cubecl_kernels) && k.priority(&c).is_some())
        .collect()
}

pub fn conv_kernels(caps: BackendCaps) -> Vec<&'static dyn konyok_gdn::ShortConvKernel> {
    let c = ctx(caps, NumericsProfile::F32);
    konyok_gdn::ShortConvRegistry::all()
        .into_iter()
        .filter(|k| (!k.needs_cubecl() || caps.cubecl_kernels) && k.priority(&c).is_some())
        .collect()
}

pub fn t<const D: usize>(data: &[f32], dims: [usize; D], dev: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(data.to_vec(), dims), dev)
}

pub fn host<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data().try_into_vec::<f32>().unwrap()
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
    pub fn normed(&mut self, rows: usize, d: usize) -> Vec<f32> {
        let mut v = self.vec(rows * d, 1.0);
        for r in v.chunks_mut(d) {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            r.iter_mut().for_each(|x| *x /= n);
        }
        v
    }
}

/// Host data of one random GDN call with realistic raw gates (bonsai-like ranges).
#[derive(Clone)]
pub struct Case {
    pub shape: GdnShape,
    pub batch: usize,
    pub seq: usize,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub alpha: Vec<f32>,
    pub beta: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,
    pub state: Vec<f32>,
}

impl Case {
    pub fn random(shape: GdnShape, batch: usize, seq: usize, seed: u64) -> Self {
        let mut r = Rng::new(seed);
        let (hk, hv, d) = (shape.n_k_heads, shape.n_v_heads, shape.d_state);
        Case {
            shape,
            batch,
            seq,
            q: r.normed(batch * seq * hk, d),
            k: r.normed(batch * seq * hk, d),
            v: r.vec(batch * seq * hv * d, 1.0),
            alpha: r.vec(batch * seq * hv, 4.0),
            beta: r.vec(batch * seq * hv, 4.0),
            dt_bias: r.vec(hv, 2.0),
            a: (0..hv).map(|_| -(r.f().abs() * 8.0 + 0.05)).collect(),
            state: r.vec(batch * hv * d * d, 0.05),
        }
    }

    pub fn inputs(&self, dev: &Device) -> GdnInputs {
        let (b, s) = (self.batch, self.seq);
        let (hk, hv, d) = (
            self.shape.n_k_heads,
            self.shape.n_v_heads,
            self.shape.d_state,
        );
        GdnInputs {
            q: t(&self.q, [b, s, hk, d], dev),
            k: t(&self.k, [b, s, hk, d], dev),
            v: t(&self.v, [b, s, hv, d], dev),
            gates: GdnGates::Raw {
                alpha: t(&self.alpha, [b, s, hv], dev),
                beta: t(&self.beta, [b, s, hv], dev),
                dt_bias: t(&self.dt_bias, [hv], dev),
                a: t(&self.a, [hv], dev),
            },
            state: t(&self.state, [b, hv, d, d], dev),
        }
    }

    /// The same call with gates activated on the host (the fork's formulas).
    pub fn activated_inputs(&self, dev: &Device) -> GdnInputs {
        let (b, s, hv) = (self.batch, self.seq, self.shape.n_v_heads);
        let mut g = vec![0.0f32; b * s * hv];
        let mut be = vec![0.0f32; b * s * hv];
        for i in 0..b * s * hv {
            let h = i % hv;
            g[i] = konyok_gdn::ggml::raw_log_decay(self.alpha[i], self.dt_bias[h], self.a[h]);
            be[i] = konyok_gdn::ggml::sigmoid(self.beta[i]);
        }
        let mut inp = self.inputs(dev);
        inp.gates = GdnGates::Activated {
            g: t(&g, [b, s, hv], dev),
            beta: t(&be, [b, s, hv], dev),
        };
        inp
    }
}

/// Where full dumps are: `$KONYOK_GDN_GOLDEN`, else `$KONYOK_GOLDEN_DIR/gdn`.
pub fn dump_root() -> Option<PathBuf> {
    let t = konyok_gdn::knobs::test::get();
    if let Some(p) = &t.golden {
        return Some(p.clone());
    }
    t.golden_dir
        .as_ref()
        .map(|p| p.join("gdn"))
        .filter(|p| p.join("provenance.json").exists())
}

/// The committed subset (one layer, one value head).
pub fn subset_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fork-subset")
}

pub struct Call {
    pub dir: PathBuf,
    pub meta: serde_json::Value,
}

impl Call {
    pub fn ne(&self, name: &str) -> Option<[usize; 4]> {
        let ne = self.meta["files"][name]["ne"].as_array()?;
        let mut out = [0usize; 4];
        for (o, v) in out.iter_mut().zip(ne) {
            *o = v.as_u64()? as usize;
        }
        Some(out)
    }
    pub fn has(&self, name: &str) -> bool {
        self.dir.join(format!("{name}.f32")).exists()
    }
    pub fn load(&self, name: &str) -> Vec<f32> {
        let p = self.dir.join(format!("{name}.f32"));
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
}

/// Calls of `op` ("gdn" | "conv") of one layer, in call order.
pub fn calls(root: &Path, layer: usize, op: &str) -> Vec<Call> {
    let dir = root.join(format!("L{layer}")).join(op);
    let mut v: Vec<(usize, Call)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let n: usize = name.strip_prefix('c')?.parse().ok()?;
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(e.path().join("meta.json")).ok()?).ok()?;
            Some((
                n,
                Call {
                    dir: e.path(),
                    meta,
                },
            ))
        })
        .collect();
    v.sort_by_key(|(n, _)| *n);
    v.into_iter().map(|(_, c)| c).collect()
}

pub fn layers(root: &Path) -> Vec<usize> {
    let mut v: Vec<usize> = std::fs::read_dir(root)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| {
                    e.file_name()
                        .into_string()
                        .ok()?
                        .strip_prefix('L')?
                        .parse()
                        .ok()
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}
