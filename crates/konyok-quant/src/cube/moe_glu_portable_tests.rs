// SPDX-License-Identifier: Apache-2.0

//! FIX-moe-glu-msl-on-cuda: off Metal, [`gemv_id_glu_merged`] runs the portable GEMV-id and the
//! gated activation instead of the hand-written MSL `konyok_moe_glu` (whose launch failed to compile
//! on CUDA: "carries msl source, but this compiler expects llvm"), and every MSL launcher refuses
//! a non-Metal client with `Unsupported`. Values against a host reference (dequantised Q8_0 bank
//! through [`decode_probe`]). Needs a device the portable MoE kernels run on (CUDA / Vulkan; on
//! Metal the portable path is forced): `KONYOK_QUANT_TEST_DEVICE` (default `cuda:0`); without one the
//! tests return early (not a proof).

use super::*;
use crate::cube::kq_gemv_cube::{GemvFmt, random_weight};
use konyok_kernel::Rng;

const NE: usize = 4;
const HALF: usize = 64;
const COLS: usize = 256;

fn device() -> Option<burn::tensor::Device> {
    let name = std::env::var("KONYOK_QUANT_TEST_DEVICE").unwrap_or_else(|_| "cuda:0".into());
    let dev = konyok_backend::open(&name.parse().ok()?).ok()?;
    let probe = to_cube_f(Tensor::<2>::zeros([1, 1], &dev), "glu probe").ok()?;
    mc::runs_on(&probe.client).then_some(dev)
}

fn gelu_tanh(gate: f32) -> f32 {
    0.5 * gate * (1.0 + (0.797_884_6 * gate * (1.0 + 0.044_715 * gate * gate)).tanh())
}

#[test]
fn glu_portable_merged_matches_the_host_reference() {
    let Some(dev) = device() else { return };
    with_portable(true, || {
        let host = random_weight(
            &mut Rng::from_label("moe-glu-portable"),
            GemvFmt::Q8_0,
            NE * 2 * HALF,
            COLS,
        );
        let w = DeviceBank::upload(
            &crate::formats::Q8_0,
            &SharedBytes::from_vec(host),
            NE,
            2 * HALF,
            COLS,
            &dev,
        )
        .unwrap()
        .unwrap();
        let wd = decode_probe(&w).unwrap();
        let (t, k) = (2usize, 2usize);
        let ids_v: Vec<i32> = (0..t)
            .flat_map(|i| (0..k).map(move |s| ((i + 3 * s) % NE) as i32))
            .collect();
        let ids = Tensor::<2, Int>::from_data(TensorData::new(ids_v.clone(), [t, k]), &dev);
        for (act, xdiv) in [(GluAct::Silu, k), (GluAct::GeluTanh, 1)] {
            let xr = t * k / xdiv;
            let xv = Rng::from_label("moe-glu-portable-input").activations(xr * COLS);
            let x = Tensor::<2>::from_data(TensorData::new(xv.clone(), [xr, COLS]), &dev);
            let got = gemv_id_glu_merged(&w, &x, &ids, xdiv, act).unwrap();
            assert_eq!(got.dims(), [t * k, HALF]);
            let got = got.into_data().try_into_vec::<f32>().unwrap();
            let mut max = 0f32;
            for z in 0..t * k {
                let e = ids_v[z] as usize;
                let xz = &xv[(z / xdiv) * COLS..(z / xdiv + 1) * COLS];
                let dot = |r: usize| -> f64 {
                    let row = &wd[(e * 2 * HALF + r) * COLS..(e * 2 * HALF + r + 1) * COLS];
                    row.iter()
                        .zip(xz)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum()
                };
                for r in 0..HALF {
                    let (g, u) = (dot(r) as f32, dot(HALF + r) as f32);
                    let a = match act {
                        GluAct::Silu => g / (1.0 + (-g).exp()),
                        GluAct::GeluTanh => gelu_tanh(g),
                    };
                    let d = (a * u - got[z * HALF + r]).abs() / (a * u).abs().max(1.0);
                    max = max.max(d);
                }
            }
            assert!(
                max < 1e-3,
                "{act:?}: max rel |d| {max:e} against the host reference"
            );
        }
    });
}

#[test]
fn msl_launchers_refuse_a_device_that_is_not_metal() {
    let Some(dev) = device() else { return };
    let gu = into_contiguous(to_cube_f(Tensor::<2>::zeros([2, 2 * HALF], &dev), "glu").unwrap());
    let xa = gu.client.empty(4 * HALF);
    let r = glu_half_into(&gu, GluAct::GeluTanh, [HALF, 2 * HALF], &xa);
    assert!(matches!(r, Err(Error::Unsupported(_))), "{r:?}");
}
