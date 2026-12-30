// SPDX-License-Identifier: Apache-2.0

//! M4-S7a..h accept tests (konyok-m4 §3.1 S7, `moe.rs` half): each hand-MSL MoE wrapper's
//! `<name>_into`, given outputs of the shape the wrapper allocates (f32 buffers of the same element count pre-filled with NaN: the MSL
//! kernels bind handles only, so the I32 outputs use them too),
//! writes the bits the old wrapper returns. Metal only (the MSL kernels): elsewhere every test
//! returns early (not a proof). They fail on the stubs (`Err(not_yet)`). Run:
//! `cargo test -p konyok-quant --lib --features konyok-backend/metal -- s7_`. Do not edit (O-owned).

use super::*;

const NE: usize = 4;
const ROWS: usize = 64;
const COLS: usize = 256;

/// `metal:0` running the MSL kernels (not the portable ones), or `None`.
fn device() -> Option<burn::tensor::Device> {
    let dev = konyok_backend::open(&"metal:0".parse().ok()?).ok()?;
    let probe = to_cube_f(Tensor::<2>::zeros([1, 1], &dev), "s7 probe").ok()?;
    tensor_ops::runs_msl(&probe.client).then_some(dev)
}

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i + 13 * seed) * 7919 % 1013) as f32) / 300.0 - 1.7)
        .collect()
}

fn t2(v: Vec<f32>, shape: [usize; 2], dev: &burn::tensor::Device) -> Tensor<2> {
    Tensor::<2>::from_data(TensorData::new(v, shape), dev)
}

fn cube2(t: &Tensor<2>) -> CubeTensor {
    into_contiguous(to_cube_f(t.clone(), "s7").unwrap())
}

fn nan2(shape: [usize; 2], dev: &burn::tensor::Device) -> CubeTensor {
    cube2(&t2(vec![f32::NAN; shape[0] * shape[1]], shape, dev))
}

fn ids2(v: Vec<i32>, shape: [usize; 2], dev: &burn::tensor::Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(v, shape), dev)
}

/// The raw words of a device buffer.
fn words(client: &cubecl::client::Client, h: &cubecl::server::Handle) -> Vec<u32> {
    let bytes = client.read_one(h.clone()).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn bits(t: &CubeTensor) -> Vec<u32> {
    words(&t.client, &t.handle)
}

fn same(what: &str, got: &CubeTensor, want: &CubeTensor) {
    assert!(
        bits(got) == bits(want),
        "{what}: _into differs from the wrapper"
    );
}

fn prim(t: &Tensor<2>) -> CubeTensor {
    t.clone().try_into_primitive::<CubeBackend>().unwrap()
}

fn prim_i(t: &Tensor<1, Int>) -> CubeTensor {
    t.clone().try_into_primitive::<CubeBackend>().unwrap()
}

/// Q8_0 blocks with sane scales.
fn q8_bytes(n_blocks: usize, seed: u32) -> Vec<u8> {
    let mut b: Vec<u8> = (0..n_blocks * 34)
        .map(|i| ((i as u32).wrapping_add(seed).wrapping_mul(2_654_435_761)).rotate_right(13) as u8)
        .collect();
    for (bi, blk) in b.as_chunks_mut::<34>().0.iter_mut().enumerate() {
        blk[..2]
            .copy_from_slice(&half::f16::from_f32(0.01 + 0.001 * (bi % 7) as f32).to_le_bytes());
    }
    b
}

fn bank(rows: usize, seed: u32, dev: &burn::tensor::Device) -> DeviceBank {
    let host = q8_bytes(NE * rows * COLS / 32, seed);
    DeviceBank::upload(
        &crate::formats::Q8_0,
        &SharedBytes::from_vec(host),
        NE,
        rows,
        COLS,
        dev,
    )
    .unwrap()
    .unwrap()
}

/// `t` tokens × `k` slots: distinct experts per token.
fn routing(t: usize, k: usize) -> Vec<i32> {
    (0..t)
        .flat_map(|i| (0..k).map(move |s| ((i + 3 * s) % NE) as i32))
        .collect()
}

#[test]
fn s7_a_route() {
    let Some(dev) = device() else { return };
    with_portable(false, || {
        let (t, e, k) = (5usize, 16usize, 4usize);
        let lg = t2(data(t * e, 1), [t, e], &dev);
        let want = route(&lg, k, true, 1.5).unwrap().unwrap();
        let (ids, wts) = (nan2([t, k], &dev), nan2([t, k], &dev));
        route_into(&cube2(&lg), [t, e, k], true, 1.5, [&ids, &wts]).unwrap();
        assert!(
            bits(&ids) == bits(&prim_i(&want.ids.clone().reshape([t * k]))),
            "route ids: _into differs"
        );
        same("route weights", &wts, &prim(&want.weights));
    });
}

#[test]
fn s7_b_gemv() {
    let Some(dev) = device() else { return };
    with_portable(false, || {
        let (w, g) = (bank(ROWS, 1, &dev), bank(ROWS, 2, &dev));
        let (t, k) = (2usize, 2usize);
        let ids = ids2(routing(t, k), [t, k], &dev);
        let idt = ids_cube(&ids).unwrap();
        for (gate, xdiv) in [(None, k), (Some(&g), 1)] {
            let x = t2(data(t * k / xdiv * COLS, 3), [t * k / xdiv, COLS], &dev);
            let want = gemv_id(&w, gate, &x, &ids, xdiv).unwrap();
            let out = nan2([t * k, ROWS], &dev);
            gemv_into(&w, gate, &cube2(&x), &idt, [t * k, xdiv], &out).unwrap();
            same(&format!("gemv gate {}", gate.is_some()), &out, &prim(&want));
        }
    });
}

#[test]
fn s7_c_gemm() {
    let Some(dev) = device() else { return };
    with_portable(false, || {
        let (w, w2) = (bank(ROWS, 1, &dev), bank(ROWS, 2, &dev));
        let (t, k) = (24usize, 2usize);
        let b = Buckets::of(&routing(t, k), NE).unwrap();
        let xg = t2(data(t * k * COLS, 4), [t * k, COLS], &dev);
        let inp = gemm_id_prepare(&xg, &b, ROWS).unwrap();
        let want = gemm_id(&w, &inp).unwrap();
        let out = nan2([t * k, ROWS], &dev);
        gemm_into(&w, None, &inp, &[&out]).unwrap();
        same("gemm", &out, &prim(&want));
        let (wa, wb) = gemm_id_pair(&w, &w2, &inp).unwrap();
        let (oa, ob) = (nan2([t * k, ROWS], &dev), nan2([t * k, ROWS], &dev));
        gemm_into(&w, Some(&w2), &inp, &[&oa, &ob]).unwrap();
        same("gemm pair a", &oa, &prim(&wa));
        same("gemm pair b", &ob, &prim(&wb));
    });
}

#[test]
fn s7_d_combine() {
    let Some(dev) = device() else { return };
    with_portable(false, || {
        let (t, k, e) = (3usize, 4usize, 300usize);
        let y = t2(data(t * k * e, 1), [t * k, e], &dev);
        let w = t2(data(t * k, 2), [t, k], &dev);
        let sh = t2(data(t * e, 3), [t, e], &dev);
        let g = t2(data(t, 4), [t, 1], &dev);
        let route = Route {
            ids: ids2(routing(t, k), [t, k], &dev),
            weights: w.clone(),
            k,
        };
        let db = device_buckets(&route, NE).unwrap();
        for shared in [None, Some((&sh, &g))] {
            let want = combine(&y, &w, shared).unwrap();
            let out = nan2([t, e], &dev);
            let (shc, gc) = (cube2(&sh), cube2(&g));
            let s = shared.map(|_| [&shc, &gc]);
            combine_into([&cube2(&y), &cube2(&w)], s, [t, k, e], &out).unwrap();
            same(
                &format!("combine shared {}", shared.is_some()),
                &out,
                &prim(&want),
            );
            let want = combine_gathered(&y, &db.inv, &w, shared).unwrap();
            let out = nan2([t, e], &dev);
            let inv = into_contiguous(to_cube(db.inv.clone(), "s7").unwrap());
            combine_gathered_into([&cube2(&y), &inv, &cube2(&w)], s, [t, k, e], &out).unwrap();
            same(
                &format!("combine_gathered shared {}", shared.is_some()),
                &out,
                &prim(&want),
            );
        }
    });
}

#[test]
fn s7_e_down() {
    let Some(dev) = device() else { return };
    with_portable(false, || {
        let down = bank(ROWS, 5, &dev);
        let (t, k) = (2usize, 2usize);
        let route = Route {
            ids: ids2(routing(t, k), [t, k], &dev),
            weights: t2(data(t * k, 6), [t, k], &dev),
            k,
        };
        let mid = t2(data(t * k * COLS, 7), [t * k, COLS], &dev);
        let host = q8_bytes(ROWS * COLS / 32, 8);
        let words_t = upload_weight_words(&host, &dev);
        let sw = crate::QWeight {
            name: "s7 shared".into(),
            format: &crate::formats::Q8_0,
            rows: ROWS,
            cols: COLS,
            host: SharedBytes::from_vec(host),
            device: Some(words_t.clone()),
            ternary: false,
        };
        let smid = t2(data(t * COLS, 9), [t, COLS], &dev);
        let sg = t2(data(t, 10), [t, 1], &dev);
        let ins = [
            cube2(&mid),
            ids_cube(&route.ids).unwrap(),
            cube2(&route.weights),
        ];
        let wc = into_contiguous(to_cube(words_t, "s7").unwrap());
        let (smc, sgc) = (cube2(&smid), cube2(&sg));
        for with_shared in [false, true] {
            let shared = with_shared.then_some(SharedDown {
                weight: &sw,
                mid: &smid,
                gate: &sg,
            });
            let want = down_combine(&down, &mid, &route, shared).unwrap().unwrap();
            let out = nan2([t, ROWS], &dev);
            let s = with_shared.then(|| {
                (
                    &wc,
                    KqFmt::Q8_0,
                    [COLS, row_bytes(&crate::formats::Q8_0, COLS).unwrap()],
                    [&smc, &sgc],
                )
            });
            down_into(&down, [&ins[0], &ins[1], &ins[2]], s, [t, k], &out).unwrap();
            same(&format!("down shared {with_shared}"), &out, &prim(&want));
        }
    });
}

#[test]
fn s7_f_map() {
    let Some(dev) = device() else { return };
    with_portable(false, || {
        let (t, k) = (7usize, 2usize);
        let route = Route {
            ids: ids2(routing(t, k), [t, k], &dev),
            weights: t2(data(t * k, 1), [t, k], &dev),
            k,
        };
        let want = device_buckets(&route, NE).unwrap();
        let outs = [
            nan2([t * k, 1], &dev),
            nan2([t * k, 1], &dev),
            nan2([3 * NE, 1], &dev),
        ];
        map_into(
            &ids_cube(&route.ids).unwrap(),
            [t * k, NE, k],
            [&outs[0], &outs[1], &outs[2]],
        )
        .unwrap();
        assert!(
            bits(&outs[0]) == bits(&prim_i(&want.xrows)),
            "map xrows: _into differs"
        );
        assert!(
            bits(&outs[1]) == bits(&prim_i(&want.inv)),
            "map inv: _into differs"
        );
        assert!(bits(&outs[2]) == bits(&want.tab), "map tab: _into differs");
    });
}

/// The half operand of an MSL GEMM-id input.
fn xa_of(inp: &GemmIdInput) -> cubecl::server::Handle {
    let GemmX::Msl(p) = &inp.x else {
        return inp.tab.handle.clone();
    };
    p.xa.clone()
}

#[test]
fn s7_g_gather_swiglu_glu_half() {
    let Some(dev) = device() else { return };
    with_portable(false, || {
        let (t, k, hint) = (6usize, 2usize, 16_384usize);
        let z = t * k;
        let route = Route {
            ids: ids2(routing(t, k), [t, k], &dev),
            weights: t2(data(z, 1), [t, k], &dev),
            k,
        };
        let b = device_buckets(&route, NE).unwrap();
        let x = t2(data(t * COLS, 2), [t, COLS], &dev);
        let xt = cube2(&x);
        let client = xt.client.clone();
        let Some(want) = gemm_id_gather_dev(&x, &b, hint).unwrap() else {
            eprintln!("s7_g: no half mode for the MoE GEMM on this device: skipped");
            return;
        };
        let xa = nan2([z * COLS / 2, 1], &dev);
        let rows = into_contiguous(to_cube(b.xrows.clone(), "s7").unwrap());
        gather_half_into(&xt, &rows, [z, COLS], &xa.handle).unwrap();
        assert!(
            words(&client, &xa.handle) == words(&client, &xa_of(&want)),
            "gather half: _into differs"
        );

        let (g, u) = (
            t2(data(z * COLS, 3), [z, COLS], &dev),
            t2(data(z * COLS, 4), [z, COLS], &dev),
        );
        let want = gemm_id_swiglu_dev(&g, &u, &b, hint).unwrap().unwrap();
        let xa = nan2([z * COLS / 2, 1], &dev);
        swiglu_half_into([&cube2(&g), &cube2(&u)], z * COLS, &xa.handle).unwrap();
        assert!(
            words(&client, &xa.handle) == words(&client, &xa_of(&want)),
            "swiglu half: _into differs"
        );

        let gu = t2(data(z * 2 * COLS, 5), [z, 2 * COLS], &dev);
        for act in [GluAct::Silu, GluAct::GeluTanh] {
            let want = glu_merged_half_dev(&gu, &b, hint, act).unwrap().unwrap();
            let xa = nan2([z * COLS / 2, 1], &dev);
            glu_half_into(&cube2(&gu), act, [COLS, z * COLS], &xa.handle).unwrap();
            assert!(
                words(&client, &xa.handle) == words(&client, &xa_of(&want)),
                "glu half {act:?}: _into differs"
            );
        }
    });
}

/// More rows than one grid dimension holds (65,535 groups of 256 values, or of 256 vectors of four): the
/// last rows have the bits of a launch of their own.
#[test]
fn activations_of_a_long_step_fill_a_second_grid_row() {
    let Some(dev) = device() else { return };
    let last = 3usize;
    let tail = |out: &CubeTensor, from: usize| words(&out.client, &out.handle)[from..].to_vec();
    let glu = |rows: usize| (rows * COLS).div_ceil(256);
    let rows = 65_535 + 2 * last;
    assert!(glu(rows) > 65_535);
    let input = data(2 * COLS * last, 5);
    let mut long = vec![0.5; 2 * COLS * (rows - last)];
    long.extend_from_slice(&input);
    let (long, short) = (
        t2(long, [rows, 2 * COLS], &dev),
        t2(input, [last, 2 * COLS], &dev),
    );
    for act in [GluAct::Silu, GluAct::GeluTanh] {
        let (whole, own) = (
            nan2([rows * COLS / 2, 1], &dev),
            nan2([last * COLS / 2, 1], &dev),
        );
        glu_half_into(&cube2(&long), act, [COLS, rows * COLS], &whole.handle).unwrap();
        glu_half_into(&cube2(&short), act, [COLS, last * COLS], &own.handle).unwrap();
        assert!(
            tail(&whole, (rows - last) * COLS / 2) == tail(&own, 0),
            "{act:?}"
        );
    }
    let rows = 4 * 65_535 + 2 * last;
    let gate = data(COLS * last, 3);
    let mut long = vec![0.5; COLS * (rows - last)];
    long.extend_from_slice(&gate);
    let (long, short) = (
        cube2(&t2(long, [rows, COLS], &dev)),
        cube2(&t2(gate, [last, COLS], &dev)),
    );
    let (whole, own) = (
        nan2([rows * COLS / 2, 1], &dev),
        nan2([last * COLS / 2, 1], &dev),
    );
    swiglu_half_into([&long, &long], rows * COLS, &whole.handle).unwrap();
    swiglu_half_into([&short, &short], last * COLS, &own.handle).unwrap();
    assert!(tail(&whole, (rows - last) * COLS / 2) == tail(&own, 0));
}

#[test]
fn s7_h_glu_merged() {
    let Some(dev) = device() else { return };
    with_portable(false, || {
        let w = bank(2 * ROWS, 6, &dev);
        let (t, k) = (2usize, 2usize);
        let ids = ids2(routing(t, k), [t, k], &dev);
        let idt = ids_cube(&ids).unwrap();
        for (act, xdiv) in [(GluAct::Silu, k), (GluAct::GeluTanh, 1)] {
            let x = t2(data(t * k / xdiv * COLS, 7), [t * k / xdiv, COLS], &dev);
            let want = gemv_id_glu_merged(&w, &x, &ids, xdiv, act).unwrap();
            let out = nan2([t * k, ROWS], &dev);
            glu_merged_into(&w, &cube2(&x), &idt, act, [t * k, xdiv], &out).unwrap();
            same(&format!("glu merged {act:?}"), &out, &prim(&want));
        }
    });
}
