// SPDX-License-Identifier: Apache-2.0

//! Shared helpers for konyok-graph integration tests.
#![allow(dead_code)]

use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::SharedBytes;
use konyok_graph::{AdapterHook, LinearFactory, LinearParts};
use konyok_loader::transform::InputTransform;
use konyok_ops::{KernelCtx, NumericsProfile};
use konyok_quant::{QWeight, QuantRegistry};

pub fn dev() -> Device {
    konyok_backend::open(&"flex".parse().unwrap()).unwrap()
}

pub fn kctx() -> KernelCtx {
    KernelCtx {
        caps: konyok_backend::BackendCaps::default(),
        numerics: NumericsProfile::F32,
    }
}

pub fn factory(d: &Device) -> LinearFactory {
    LinearFactory::new(kctx(), d)
}

/// Deterministic pseudo-random values in [-scale, scale].
pub fn vals(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

pub fn f32_weight(name: &str, rows: usize, cols: usize, w: &[f32]) -> QWeight {
    assert_eq!(w.len(), rows * cols);
    let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    QWeight {
        name: name.into(),
        format: QuantRegistry::get("f32").unwrap(),
        rows,
        cols,
        host: SharedBytes::from_vec(bytes),
        device: None,
        ternary: false,
    }
}

pub fn t2(v: Vec<f32>, rows: usize, cols: usize, d: &Device) -> Tensor<2> {
    Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), d)
}

pub fn t1(v: Vec<f32>, d: &Device) -> Tensor<1> {
    let n = v.len();
    Tensor::<1>::from_data(TensorData::new(v, [n]), d)
}

pub fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().try_into_vec::<f32>().unwrap()
}

pub fn parts(
    site: &str,
    rows: usize,
    cols: usize,
    seed: u32,
    bias: Option<Tensor<1>>,
    tr: Option<InputTransform>,
) -> LinearParts {
    LinearParts {
        site: site.into(),
        weight: f32_weight(site, rows, cols, &vals(rows * cols, seed, 0.5)),
        bias,
        input_transform: tr,
    }
}

/// A dense test adapter: `delta(site, x) = x · Dᵀ · scale` for its own sites, `None` elsewhere.
pub struct DenseAdapter {
    pub name: String,
    pub sites: Vec<(String, Tensor<2>)>,
    pub scale: f32,
}

impl AdapterHook for DenseAdapter {
    fn id(&self) -> &str {
        &self.name
    }

    fn delta(&self, site: &str, x: &Tensor<2>) -> konyok_core::Result<Option<Tensor<2>>> {
        Ok(self
            .sites
            .iter()
            .find(|(s, _)| s == site)
            .map(|(_, d)| x.clone().matmul(d.clone().transpose()) * self.scale))
    }
}
