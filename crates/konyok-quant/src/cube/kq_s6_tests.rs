// SPDX-License-Identifier: Apache-2.0

//! M4-S6a..d accept tests (konyok-m4 §3.1 S6, `q:kq.rs`): each `<name>_into` writes, into
//! outputs passed in (pre-filled with NaN), the bits its old wrapper (`launch_gemv`,
//! `launch_gemm`, `swiglu_gemv`, `add_rms_norm`) writes, on `metal:0` with hand-written MSL.
//! They fail on the stubs (`Err(not_yet)`). Off Metal they return early (not a proof). Run:
//! `cargo test -p konyok-quant --lib --features konyok-backend/metal -- s6_`. Do not edit (O-owned).

use super::*;
use crate::cube::kq_gemv_cube::{GemvFmt, random_weight};
use burn::tensor::{Int, Tensor as BTensor, TensorData};
use konyok_kernel::Rng;

type Dev = burn::tensor::Device;

fn metal() -> Option<(Dev, cubecl::client::Client)> {
    let dev = konyok_backend::open(&"metal:0".parse().unwrap()).ok()?;
    let probe = BTensor::<1, Int>::from_data(TensorData::new(vec![0i32; 4], [4]), &dev);
    let client = probe.try_into_primitive::<CubeBackend>().ok()?.client;
    tensor_ops::runs_msl(&client).then_some((dev, client))
}

fn words(bytes: &[u8], dev: &Dev) -> CubeTensor {
    into_contiguous(
        super::super::upload_words(bytes, dev)
            .try_into_primitive::<CubeBackend>()
            .unwrap(),
    )
}

fn f32s(v: Vec<f32>, shape: [usize; 2], dev: &Dev) -> CubeTensor {
    BTensor::<2>::from_data(TensorData::new(v, shape), dev)
        .try_into_primitive::<CubeBackend>()
        .unwrap()
}

fn nan(shape: [usize; 2], dev: &Dev) -> CubeTensor {
    f32s(vec![f32::NAN; shape[0] * shape[1]], shape, dev)
}

fn bytes(client: &cubecl::client::Client, t: &CubeTensor) -> Vec<u8> {
    client.read_one(t.handle.clone()).unwrap().to_vec()
}

const FMTS: [(KqFmt, GemvFmt); 3] = [
    (KqFmt::Q8_0, GemvFmt::Q8_0),
    (KqFmt::Q4K, GemvFmt::Q4K),
    (KqFmt::Q6K, GemvFmt::Q6K),
];

/// Weights of `FMTS[i]` with `rows[i]` rows over `k` columns.
fn weights(rng: &mut Rng, dev: &Dev, rows: &[usize], k: usize) -> Vec<Wt> {
    rows.iter()
        .zip(FMTS)
        .map(|(&r, (kf, gf))| Wt {
            words: words(&random_weight(rng, gf, r, k), dev),
            fmt: kf,
            rows: r,
            rb: gf.row_bytes(k),
        })
        .collect()
}

fn tuples(ws: &[Wt]) -> Vec<KqW<'_>> {
    ws.iter().map(|w| (&w.words, w.fmt, w.rows, w.rb)).collect()
}

#[test]
fn s6_a_kq_gemv() {
    let Some((dev, client)) = metal() else { return };
    let mut rng = Rng(61);
    let k = 512;
    for (rows, tokens) in [
        (vec![96usize, 200, 64], 1usize),
        (vec![130], 3),
        (vec![64, 33], 8),
    ] {
        let ws = weights(&mut rng, &dev, &rows, k);
        let xt = f32s(rng.activations(tokens * k), [tokens, k], &dev);
        let want: Vec<CubeTensor> = rows.iter().map(|&r| nan([tokens, r], &dev)).collect();
        launch_gemv(&client, &ws, &xt, &want, k, tokens).unwrap();
        let got: Vec<CubeTensor> = rows.iter().map(|&r| nan([tokens, r], &dev)).collect();
        kq_gemv_into(
            &xt,
            &tuples(&ws),
            &got.iter().collect::<Vec<_>>(),
            k,
            tokens,
        )
        .unwrap();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                bytes(&client, g) == bytes(&client, w),
                "kq_gemv {rows:?} t{tokens}: weight {i} differs"
            );
        }
    }
}

#[test]
fn s6_b_kq_gemm() {
    let Some((dev, client)) = metal() else { return };
    let mut rng = Rng(62);
    let k = 768;
    for (rows, tokens) in [(vec![128usize, 200], 77usize), (vec![64], 33)] {
        let ws = weights(&mut rng, &dev, &rows, k);
        let xt = f32s(rng.activations(tokens * k), [tokens, k], &dev);
        for mode in [TopsMode::Half, TopsMode::HiLo] {
            let xp = prepare(&client, mode, &xt.handle, tokens, k).unwrap();
            let tile = gemm_tile(ws[0].fmt, ws[0].rows, k);
            let want: Vec<CubeTensor> = rows.iter().map(|&r| nan([tokens, r], &dev)).collect();
            launch_gemm(&client, &xp, tile, &ws.iter().collect::<Vec<_>>(), &want).unwrap();
            let got: Vec<CubeTensor> = rows.iter().map(|&r| nan([tokens, r], &dev)).collect();
            kq_gemm_into(
                &client,
                &xp,
                tile,
                &tuples(&ws),
                &got.iter().collect::<Vec<_>>(),
            )
            .unwrap();
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    bytes(&client, g) == bytes(&client, w),
                    "kq_gemm {rows:?} t{tokens} {mode:?}: weight {i} differs"
                );
            }
        }
    }
}

#[test]
fn s6_c_kq_swiglu() {
    use crate::{QWeight, QuantRegistry};
    use konyok_core::SharedBytes;
    let Some((dev, client)) = metal() else { return };
    let Some(qf) = QuantRegistry::get("q8_0") else {
        return;
    };
    let mut rng = Rng(63);
    let (rows, k) = (200usize, 1024usize);
    let q = |rng: &mut Rng, name: &str| {
        let b = random_weight(rng, GemvFmt::Q8_0, rows, k);
        let device = Some(super::super::upload_words(&b, &dev));
        QWeight {
            name: name.into(),
            format: qf,
            rows,
            cols: k,
            host: SharedBytes::from_vec(b),
            device,
            ternary: false,
        }
    };
    let (up, gate) = (q(&mut rng, "up"), q(&mut rng, "gate"));
    let x = BTensor::<2>::from_data(TensorData::new(rng.activations(k), [1, k]), &dev);
    let ctx = KernelCtx {
        caps: konyok_backend::BackendCaps::default(),
        numerics: NumericsProfile::F32,
    };
    let Some(want) = swiglu_gemv(&up, &gate, &x, &ctx).unwrap() else {
        return;
    };
    let want = into_contiguous(want.try_into_primitive::<CubeBackend>().unwrap());
    let w = |q: &QWeight| {
        into_contiguous(
            q.device
                .clone()
                .unwrap()
                .try_into_primitive::<CubeBackend>()
                .unwrap(),
        )
    };
    let (wu, wg) = (w(&up), w(&gate));
    let xt = into_contiguous(x.try_into_primitive::<CubeBackend>().unwrap());
    let got = nan([1, rows], &dev);
    let rb = GemvFmt::Q8_0.row_bytes(k);
    kq_swiglu_into(
        [&wu, &wg, &xt],
        [&got],
        [KqFmt::Q8_0, KqFmt::Q8_0],
        [k, rows],
        [rb, rb],
    )
    .unwrap();
    assert!(
        bytes(&client, &got) == bytes(&client, &want),
        "kq_swiglu {rows}x{k}: differs"
    );
}

#[test]
fn s6_d_add_rms_norm() {
    let Some((dev, client)) = metal() else { return };
    let mut rng = Rng(64);
    let (rows, n, eps) = (5usize, 2048usize, 1e-6f32);
    let t2 = |rng: &mut Rng| {
        BTensor::<2>::from_data(TensorData::new(rng.activations(rows * n), [rows, n]), &dev)
    };
    let (a, b) = (t2(&mut rng), t2(&mut rng));
    let w = BTensor::<1>::from_data(TensorData::new(rng.activations(n), [n]), &dev);
    let cube = |t: BTensor<2>| into_contiguous(t.try_into_primitive::<CubeBackend>().unwrap());
    let (at, bt) = (cube(a.clone()), cube(b.clone()));
    let wt = into_contiguous(w.clone().try_into_primitive::<CubeBackend>().unwrap());
    for has_b in [true, false] {
        let Some((s, y)) = add_rms_norm(&a, has_b.then_some(&b), &w, eps).unwrap() else {
            return;
        };
        let (gs, gy) = (nan([rows, n], &dev), nan([rows, n], &dev));
        let ins = [&at, if has_b { &bt } else { &at }, &wt];
        add_rms_norm_into(
            ins,
            [if has_b { &gs } else { &gy }, &gy],
            [rows, n],
            eps,
            has_b,
        )
        .unwrap();
        assert!(
            bytes(&client, &gy) == bytes(&client, &cube(y)),
            "add_rms_norm has_b {has_b}: y differs"
        );
        if let Some(s) = s {
            assert!(
                bytes(&client, &gs) == bytes(&client, &cube(s)),
                "add_rms_norm: s differs"
            );
        }
    }
}
