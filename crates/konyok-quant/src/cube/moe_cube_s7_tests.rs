// SPDX-License-Identifier: Apache-2.0

//! M4-S7k..q accept tests (konyok-m4 §3.1 S7, `moe_cube.rs` half): each `<name>_into` writes,
//! into outputs passed in (pre-filled with NaN / -1), the bits its wrapper (`route`, `map`,
//! `swiglu`, `combine`, `add_rms_norm`, `quant_q8`, `gemv`, `gemm_id`, `gemm_id_q8`,
//! `gemm_id_q8_swiglu`) returns, on every cube device of the build. They fail on the stubs. Run:
//! `cargo test -p konyok-quant --lib --features konyok-backend/cube-cpu -- s7_<x>` (k, l, m, p: cube-cpu);
//! `s7_n`, `s7_o`, `s7_q` need a GPU cube device (`--features konyok-backend/metal` on Apple M-series, `--features
//! cuda` on the Linux CUDA box) and fail with "no device" on a cube-cpu-only build. Do not edit (O-owned).

use super::super::s5_tests::bits;
use super::*;
use burn_cubecl::kernel::into_contiguous;

type Cb = konyok_backend::burn_cubecl::CubeBackend;

fn devices() -> Vec<(String, Device)> {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    konyok_kernel::devices()
}

/// `v` as a contiguous `[rows, cols]` tensor: `from_data` pads the rows on CUDA and the kernels
/// index their inputs and outputs linearly.
fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &Device) -> CubeTensor {
    into_contiguous(
        BTensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
            .try_into_primitive::<Cb>()
            .unwrap(),
    )
}

fn nan(rows: usize, cols: usize, dev: &Device) -> CubeTensor {
    floats(vec![f32::NAN; rows * cols], rows, cols, dev)
}

fn ints(v: Vec<i32>, dev: &Device) -> CubeTensor {
    let n = v.len();
    BTensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<Cb>()
        .unwrap()
}

fn same(what: &str, got: &CubeTensor, want: &CubeTensor) {
    assert!(
        bits(got) == bits(want),
        "{what}: _into differs from the wrapper"
    );
}

/// Seeded values in about [-3, 3].
fn vals(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng::from_label(&format!("s7-{seed}"));
    (0..n).map(|_| 3.0 * r.unit()).collect()
}

/// `z` ids in `0..e` with repeats; the upper half of the experts stays empty.
fn ids_of(z: usize, e: usize) -> Vec<i32> {
    (0..z)
        .map(|i| ((i * 7 + i / 3 * 5) % (e / 2)) as i32)
        .collect()
}

/// A bank of `experts` random `rows × cols` weights of `fmt` (a `GemvFmt` and its `FMT_*` id).
fn bank(
    fmt: (GemvFmt, u32),
    experts: usize,
    rows: usize,
    cols: usize,
    seed: &str,
    dev: &Device,
) -> BankRef {
    let mut rng = Rng::from_label(seed);
    let w = random_weight(&mut rng, fmt.0, experts * rows, cols);
    let words = to_cube(upload_words(&w, dev), "s7 bank").unwrap();
    let rb = cols / qk_of(fmt.1) * bb_of(fmt.1);
    BankRef {
        words,
        fmt: fmt.1,
        rb,
        stride: rows * rb,
        rows,
        cols,
    }
}

#[test]
fn s7_k_route_map() {
    for (spec, dev) in devices() {
        for (t, e, k, norm, scale) in [
            (3usize, 40usize, 4usize, true, 2.5f32),
            (2, 70, 6, false, 1.0),
        ] {
            let logits = floats(vals(t * e, e as u64), t, e, &dev);
            let (ids, wts) = route(&logits, t, e, k, norm, scale).unwrap();
            let (gi, gw) = (ints(vec![-1; t * k], &dev), nan(t, k, &dev));
            let r = route_into(&logits, [&gi, &gw], [t, e, k], norm, scale);
            assert!(r.is_ok(), "{spec} route_into: {r:?}");
            same(&format!("{spec} route ids e={e}"), &gi, &ids);
            same(&format!("{spec} route weights e={e}"), &gw, &wts);
        }
        let (e, k, z) = (24usize, 4usize, 20usize);
        let ids = ints(ids_of(z, e), &dev);
        let (xr, inv, tab) = map(&ids, z, e, k).unwrap();
        let outs = [
            ints(vec![-1; z], &dev),
            ints(vec![-1; z], &dev),
            ints(vec![-1; 3 * e], &dev),
        ];
        let r = map_into(&ids, [&outs[0], &outs[1], &outs[2]], [z, e, k]);
        assert!(r.is_ok(), "{spec} map_into: {r:?}");
        same(&format!("{spec} map xrows"), &outs[0], &xr);
        same(&format!("{spec} map inv"), &outs[1], &inv);
        same(&format!("{spec} map tab"), &outs[2], &tab);
    }
}

#[test]
fn s7_l_swiglu_combine() {
    for (spec, dev) in devices() {
        let (z, f) = (5usize, 300usize);
        let (g, u) = (
            floats(vals(z * f, 1), z, f, &dev),
            floats(vals(z * f, 2), z, f, &dev),
        );
        let want = swiglu(&g, &u, z, f).unwrap();
        let out = nan(z, f, &dev);
        let r = swiglu_into([&g, &u], &out, [z, f]);
        assert!(r.is_ok(), "{spec} swiglu_into: {r:?}");
        same(&format!("{spec} swiglu"), &out, &want);

        let (t, k, e, nexp) = (3usize, 4usize, 70usize, 24usize);
        let z = t * k;
        let ids = ints(ids_of(z, nexp), &dev);
        let (_, inv, _) = map(&ids, z, nexp, k).unwrap();
        let y = floats(vals(z * e, 31), z, e, &dev);
        let w = floats(vals(z, 32), t, k, &dev);
        let (sh, gl) = (
            floats(vals(t * e, 33), t, e, &dev),
            floats(vals(t, 34), t, 1, &dev),
        );
        for (gathered, shared) in [(true, true), (false, false), (true, false), (false, true)] {
            let (inv_o, sh_o) = (gathered.then_some(&inv), shared.then_some((&sh, &gl)));
            let want = combine(&y, inv_o, &w, sh_o, t, k, e).unwrap();
            let out = nan(t, e, &dev);
            let r = combine_into(&y, inv_o, &w, sh_o, &out, [t, k, e]);
            assert!(r.is_ok(), "{spec} combine_into: {r:?}");
            same(
                &format!("{spec} combine gathered {gathered} shared {shared}"),
                &out,
                &want,
            );
        }
    }
}

#[test]
fn s7_m_add_rms_norm_quant_q8() {
    for (spec, dev) in devices() {
        let (rows, n) = (3usize, 512usize);
        let (a, b, w) = (
            floats(vals(rows * n, 3), rows, n, &dev),
            floats(vals(rows * n, 4), rows, n, &dev),
            floats(vals(n, 5), 1, n, &dev),
        );
        for has_b in [false, true] {
            let (s, y) = add_rms_norm(&a, has_b.then_some(&b), &w, rows, n, 1e-6).unwrap();
            let (gs, gy) = (nan(rows, n, &dev), nan(rows, n, &dev));
            let r = add_rms_norm_into(
                &a,
                has_b.then_some(&b),
                &w,
                has_b.then_some(&gs),
                &gy,
                [rows, n],
                1e-6,
            );
            assert!(r.is_ok(), "{spec} add_rms_norm_into: {r:?}");
            same(&format!("{spec} add_rms_norm y (b {has_b})"), &gy, &y);
            if let Some(s) = s {
                same(&format!("{spec} add_rms_norm sum"), &gs, &s);
            }
        }
        let (n, k) = (3usize, 256usize);
        let (x, g) = (
            floats(vals(n * k, 6), n, k, &dev),
            floats(vals(n * k, 7), n, k, &dev),
        );
        for has_g in [false, true] {
            let q = quant_q8(&x, has_g.then_some(&g), n, k).unwrap();
            let (xq, xs) = (
                ints(vec![-1; n * k / 4], &dev),
                nan(1, 2 * n * k / 32, &dev),
            );
            let r = quant_q8_into(&x, has_g.then_some(&g), [&xq, &xs], [n, k]);
            assert!(r.is_ok(), "{spec} quant_q8_into: {r:?}");
            same(&format!("{spec} quant_q8 codes (g {has_g})"), &xq, &q.xq);
            same(&format!("{spec} quant_q8 scales (g {has_g})"), &xs, &q.xs);
        }
    }
}

#[test]
fn s7_n_gemv() {
    let mut ran = 0;
    for (spec, dev) in devices() {
        let (e, rows, k, t, top) = (8usize, 64usize, 256usize, 3usize, 4usize);
        let z = t * top;
        let q8 = (GemvFmt::Q8_0, FMT_Q8);
        let w = bank(q8, e, rows, k, "s7n-w", &dev);
        if !runs_on(&w.words.client) {
            eprintln!("{spec}: no portable MoE GEMV here (plane ops), skipped");
            continue;
        }
        ran += 1;
        let gate = bank(q8, e, rows, k, "s7n-g", &dev);
        let ids = ints(ids_of(z, e), &dev);
        let x = floats(vals(t * k, 8), t, k, &dev);
        for g in [None, Some(&gate)] {
            let want = gemv(&w, g, &x, &ids, z, top, None, None).unwrap();
            let out = nan(z, rows, &dev);
            let r = gemv_into(&w, g, &x, &ids, [z, top], None, None, &out);
            assert!(r.is_ok(), "{spec} gemv_into: {r:?}");
            same(&format!("{spec} gemv (gate {})", g.is_some()), &out, &want);
        }
        let mid = floats(vals(z * k, 9), z, k, &dev);
        let wts = floats(vals(z, 10), t, top, &dev);
        let sb = bank(q8, 1, rows, k, "s7n-s", &dev);
        let (sx, gl) = (
            floats(vals(t * k, 11), t, k, &dev),
            floats(vals(t, 12), t, 1, &dev),
        );
        for sh in [None, Some((&sb, &sx, &gl))] {
            let want = gemv(&w, None, &mid, &ids, z, 1, Some((&wts, top)), sh).unwrap();
            let out = nan(t, rows, &dev);
            let r = gemv_into(&w, None, &mid, &ids, [z, 1], Some((&wts, top)), sh, &out);
            assert!(r.is_ok(), "{spec} gemv_into down: {r:?}");
            same(
                &format!("{spec} gemv down (shared {})", sh.is_some()),
                &out,
                &want,
            );
        }
    }
    assert!(
        ran > 0,
        "s7_n: no device runs the portable MoE GEMV (needs a GPU cube device: metal / cuda / vulkan)"
    );
}

/// The grouped inputs of a GEMM-id: `(x [t, k] f32, xrows, tab, n = t·top, n_active = e)`.
fn grouped(
    t: usize,
    top: usize,
    e: usize,
    k: usize,
    dev: &Device,
) -> (CubeTensor, CubeTensor, CubeTensor, usize) {
    let z = t * top;
    let ids = ints(ids_of(z, e), dev);
    let (xrows, _, tab) = map(&ids, z, e, top).unwrap();
    (floats(vals(t * k, 13), t, k, dev), xrows, tab, z)
}

#[test]
fn s7_o_gemm_id() {
    let mut ran = 0;
    for (spec, dev) in devices() {
        let (e, rows, k, t, top) = (8usize, 64usize, 256usize, 24usize, 4usize);
        let w = bank((GemvFmt::Q8_0, FMT_Q8), e, rows, k, "s7o-w", &dev);
        if !runs_on(&w.words.client) || !gemm_ok(&w.words.client) {
            eprintln!("{spec}: no half cmma GEMM-id here, skipped");
            continue;
        }
        ran += 1;
        let (x, xrows, tab, n) = grouped(t, top, e, k, &dev);
        let typical = (2 * n).div_ceil(e);
        let want = gemm_id(&w, &x, Some(&xrows), &tab, n, e, t, typical).unwrap();
        let out = nan(n, rows, &dev);
        let r = gemm_id_into(&w, &x, Some(&xrows), &tab, [n, e, t, typical], &out);
        assert!(r.is_ok(), "{spec} gemm_id_into: {r:?}");
        same(&format!("{spec} gemm_id"), &out, &want);
    }
    assert!(
        ran > 0,
        "s7_o: no device runs the MoE GEMM-id (needs a GPU cube device with half cmma: metal / cuda)"
    );
}

#[test]
fn s7_p_gemm_id_q8() {
    for (spec, dev) in devices() {
        let (e, rows, k, t, top) = (8usize, 128usize, 256usize, 24usize, 4usize);
        let w = bank((GemvFmt::Q8_0, FMT_Q8), e, rows, k, "s7p-w", &dev);
        let (x, xrows, tab, n) = grouped(t, top, e, k, &dev);
        let q = quant_q8(&x, None, t, k).unwrap();
        let typical = (2 * n).div_ceil(e);
        let want = gemm_id_q8(&w, &q, Some(&xrows), &tab, n, e, typical).unwrap();
        let out = nan(n, rows, &dev);
        let r = gemm_id_q8_into(&w, None, &q, Some(&xrows), &tab, [n, e, typical], &out);
        assert!(r.is_ok(), "{spec} gemm_id_q8_into: {r:?}");
        same(&format!("{spec} gemm_id_q8"), &out, &want);
    }
}

#[test]
fn s7_q_gemm_id_q8s() {
    let mut ran = 0;
    for (spec, dev) in devices() {
        let (e, rows, k, t, top) = (8usize, 128usize, 512usize, 24usize, 4usize);
        let q4 = (GemvFmt::Q4K, FMT_Q4K);
        let (gate, up) = (
            bank(q4, e, rows, k, "s7q-g", &dev),
            bank(q4, e, rows, k, "s7q-u", &dev),
        );
        if !runs_on(&gate.words.client) {
            eprintln!("{spec}: no plane shuffles here, skipped");
            continue;
        }
        let (x, xrows, tab, n) = grouped(t, top, e, k, &dev);
        let q = quant_q8(&x, None, t, k).unwrap();
        let typical = (2 * n).div_ceil(e);
        let Some((tt, tm)) = q8s_shape(&gate, &q, typical) else {
            eprintln!("{spec}: KONYOK_MOE_Q8S off, skipped");
            continue;
        };
        ran += 1;
        let want = gemm_id_q8(&gate, &q, Some(&xrows), &tab, n, e, typical).unwrap();
        let out = nan(n, rows, &dev);
        let r = q8s_into(&gate, None, &q, Some(&xrows), &tab, [n, e, tt, tm], &out);
        assert!(r.is_ok(), "{spec} q8s_into: {r:?}");
        same(&format!("{spec} gemm_id_q8s"), &out, &want);
        if let Some(want) =
            gemm_id_q8_swiglu(&gate, &up, &q, Some(&xrows), &tab, n, e, typical).unwrap()
        {
            let out = nan(n, rows, &dev);
            let r = q8s_into(
                &gate,
                Some(&up),
                &q,
                Some(&xrows),
                &tab,
                [n, e, tt, 2],
                &out,
            );
            assert!(r.is_ok(), "{spec} q8s_into pair: {r:?}");
            same(&format!("{spec} gemm_id_q8s pair"), &out, &want);
        }
    }
    assert!(
        ran > 0,
        "s7_q: no device runs the streamed MoE GEMM-id (needs a GPU cube device: metal / cuda / vulkan)"
    );
}
