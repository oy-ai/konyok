// SPDX-License-Identifier: Apache-2.0

//! M4-S1a..f accept tests (konyok-m4 §3.1 S1): each `<name>_into` writes, into outputs passed in
//! (pre-filled with NaN), the bits its wrapper (`OpsCube::<name>_fused`, `launch_rms_norm_on`)
//! returns, on every cube device of the build. They fail on the stubs (outputs left NaN). Run:
//! `cargo test -p konyok-ops --lib --features konyok-backend/cube-cpu -- s1_`. Do not edit (O-owned).

use super::*;
use burn::tensor::TensorData;

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i + 13 * seed) * 7919 % 1013) as f32) / 300.0 - 1.7)
        .collect()
}

fn up(v: Vec<f32>, dev: &Device) -> CubeTensor {
    let n = v.len();
    Tensor::<1>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .unwrap()
}

fn nan(n: usize, dev: &Device) -> CubeTensor {
    up(vec![f32::NAN; n], dev)
}

fn ints(v: Vec<i32>, dev: &Device) -> CubeTensor {
    let n = v.len();
    Tensor::<1, burn::tensor::Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .unwrap()
}

fn bits(t: &CubeTensor) -> Vec<u32> {
    let n = t.meta.shape().num_elements();
    let flat: Tensor<1> = match t.meta.shape().num_dims() {
        4 => Tensor::<4>::from_primitive::<CubeBackend>(t.clone()).reshape([n]),
        _ => Tensor::<1>::from_primitive::<CubeBackend>(t.clone()),
    };
    konyok_kernel::read_f32(flat.try_into_primitive::<CubeBackend>().unwrap())
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn same(what: &str, got: &CubeTensor, want: &CubeTensor) {
    assert!(
        bits(got) == bits(want),
        "{what}: _into differs from the wrapper"
    );
}

fn devices() -> Vec<(String, Device)> {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    konyok_kernel::devices()
}

#[test]
fn s1_a_rms_norm_swiglu_sigmoid_gate_hadamard() {
    for (spec, dev) in devices() {
        let (rows, n) = (3usize, 2048usize);
        let (x, w) = (up(data(rows * n, 1), &dev), up(data(n, 2), &dev));
        let threads = rms_norm_threads(n, rows);
        let want = launch_rms_norm(&x, &w, rows, n, 1e-6, threads);
        let out = nan(rows * n, &dev);
        rms_norm_into([&x, &w], [&out], [rows, n], 1e-6, threads);
        same(&format!("{spec} rms_norm"), &out, &want);

        let (g, u) = (up(data(rows * n, 3), &dev), up(data(rows * n, 4), &dev));
        let want = <CubeBackend as OpsCube>::swiglu_fused(g.clone(), u.clone(), rows * n);
        let out = nan(rows * n, &dev);
        swiglu_into([&g, &u], [&out], rows * n);
        same(&format!("{spec} swiglu"), &out, &want);

        let (a, gt) = (up(data(rows * 256, 5), &dev), up(data(rows * 512, 6), &dev));
        let gate = [64, 128, 64];
        let want =
            <CubeBackend as OpsCube>::sigmoid_gate_fused(a.clone(), gt.clone(), rows * 256, gate);
        let out = nan(rows * 256, &dev);
        sigmoid_gate_into([&a, &gt], [&out], rows * 256, gate);
        same(&format!("{spec} sigmoid_gate"), &out, &want);

        let signs = up(
            data(n, 7)
                .iter()
                .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
                .collect(),
            &dev,
        );
        for (has_signs, inverse) in [(false, false), (true, false), (true, true)] {
            let want = <CubeBackend as OpsCube>::hadamard_fused(
                x.clone(),
                signs.clone(),
                has_signs,
                rows,
                n,
                1024,
                [1, 1, 1],
                inverse,
            );
            let out = nan(rows * n, &dev);
            hadamard_into(
                [&x, &signs],
                [&out],
                [rows, n, 1024],
                [1, 1, 1],
                [has_signs, inverse],
            );
            same(
                &format!("{spec} hadamard {has_signs} {inverse}"),
                &out,
                &want,
            );
        }
    }
}

#[test]
fn s1_b_norm_hadamard() {
    for (spec, dev) in devices() {
        let (rows, n, block) = (2usize, 2048usize, 1024usize);
        let (a, b, w) = (
            up(data(rows * n, 1), &dev),
            up(data(rows * n, 2), &dev),
            up(data(n, 3), &dev),
        );
        let signs = up(
            data(n, 4)
                .iter()
                .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
                .collect(),
            &dev,
        );
        for has_b in [false, true] {
            let flags = [has_b, true, false, false];
            let (sum, normed, out) = <CubeBackend as OpsCube>::norm_hadamard_fused(
                a.clone(),
                b.clone(),
                w.clone(),
                signs.clone(),
                flags,
                rows,
                n,
                block,
                1e-6,
            );
            let s2 = nan(if has_b { rows * n } else { 1 }, &dev);
            let (n2, o2) = (nan(rows * n, &dev), nan(rows * n, &dev));
            norm_hadamard_into(
                [&a, &b, &w, &signs],
                [&s2, &n2, &o2],
                None,
                [rows, n, block],
                1e-6,
                flags,
            );
            if has_b {
                same(&format!("{spec} norm_hadamard sum"), &s2, &sum);
            }
            same(
                &format!("{spec} norm_hadamard normed {has_b}"),
                &n2,
                &normed,
            );
            same(&format!("{spec} norm_hadamard out {has_b}"), &o2, &out);
        }
    }
}

#[test]
fn s1_c_swiglu_hadamard_gate_hadamard() {
    for (spec, dev) in devices() {
        let (rows, n, block) = (2usize, 2048usize, 1024usize);
        let (g, u) = (up(data(rows * n, 1), &dev), up(data(rows * n, 2), &dev));
        let signs = up(
            data(n, 3)
                .iter()
                .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
                .collect(),
            &dev,
        );
        let (mid, out) = <CubeBackend as OpsCube>::swiglu_hadamard_fused(
            g.clone(),
            u.clone(),
            signs.clone(),
            [true, false],
            rows,
            n,
            block,
        );
        let (m2, o2) = (nan(rows * n, &dev), nan(rows * n, &dev));
        swiglu_hadamard_into(
            [&g, &u, &signs],
            [&m2, &o2],
            None,
            [rows, n, block],
            [true, false],
        );
        same(&format!("{spec} swiglu_hadamard mid"), &m2, &mid);
        same(&format!("{spec} swiglu_hadamard out"), &o2, &out);

        let gt = up(data(rows * 2 * n, 4), &dev);
        let gate = [256, 512, 256];
        let (gated, out) = <CubeBackend as OpsCube>::gate_hadamard_fused(
            g.clone(),
            gt.clone(),
            signs.clone(),
            [true, false],
            rows,
            n,
            block,
            gate,
        );
        let (g2, o2) = (nan(rows * n, &dev), nan(rows * n, &dev));
        gate_hadamard_into(
            [&g, &gt, &signs],
            [&g2, &o2],
            None,
            [rows, n, block],
            gate,
            [true, false],
        );
        same(&format!("{spec} gate_hadamard gated"), &g2, &gated);
        same(&format!("{spec} gate_hadamard out"), &o2, &out);
    }
}

#[test]
fn s1_d_rms_norm_gated_norm_gated_hadamard() {
    for (spec, dev) in devices() {
        let (rows, d) = (3usize, 128usize);
        let n = 8 * d;
        let (x, z, w) = (
            up(data(rows * n, 1), &dev),
            up(data(rows * n, 2), &dev),
            up(data(d, 3), &dev),
        );
        let want = <CubeBackend as OpsCube>::rms_norm_gated_fused(
            x.clone(),
            w.clone(),
            z.clone(),
            rows * 8,
            d,
            1e-6,
        );
        let out = nan(rows * n, &dev);
        rms_norm_gated_into([&x, &w, &z], [&out], [rows * 8, d], 1e-6);
        same(&format!("{spec} rms_norm_gated"), &out, &want);

        let signs = up(
            data(n, 4)
                .iter()
                .map(|v| if *v < 0.0 { -1.0 } else { 1.0 })
                .collect(),
            &dev,
        );
        let (y, out) = <CubeBackend as OpsCube>::norm_gated_hadamard_fused(
            x.clone(),
            w.clone(),
            z.clone(),
            signs.clone(),
            [true, false],
            rows,
            n,
            d,
            1024,
            [8, 1],
            1e-6,
        );
        let (y2, o2) = (nan(rows * n, &dev), nan(rows * n, &dev));
        norm_gated_hadamard_into(
            [&x, &w, &z, &signs],
            [&y2, &o2],
            [rows, n, d, 1024],
            [8, 1],
            1e-6,
            [true, false],
        );
        same(&format!("{spec} norm_gated_hadamard y"), &y2, &y);
        same(&format!("{spec} norm_gated_hadamard out"), &o2, &out);
    }
}

#[test]
fn s1_e_kv_store() {
    for (spec, dev) in devices() {
        let (pages, heads, pt, d, m) = (2usize, 2usize, 16usize, 64usize, 3usize);
        let pool = |seed| up(data(pages * heads * pt * d, seed), &dev);
        let kv = |seed| {
            Tensor::<1>::from_primitive::<CubeBackend>(up(data(heads * m * d, seed), &dev))
                .reshape([heads, m, d])
                .try_into_primitive::<CubeBackend>()
                .unwrap()
        };
        let (k, v) = (kv(1), kv(2));
        let step = ints(vec![0; 4], &dev);
        let shape = |t: CubeTensor| {
            Tensor::<1>::from_primitive::<CubeBackend>(t)
                .reshape([pages, heads, pt, d])
                .try_into_primitive::<CubeBackend>()
                .unwrap()
        };
        let at = [0, m, 1, 5];
        let (kp, vp) = <CubeBackend as OpsCube>::kv_store_fused(
            k.clone(),
            v.clone(),
            shape(pool(3)),
            shape(pool(4)),
            step.clone(),
            step.clone(),
            at,
            0,
            false,
            false,
        );
        let (kp2, vp2) = (shape(pool(3)), shape(pool(4)));
        kv_store_into([&k, &v, &step, &step], [&kp2, &vp2], at, 0, [false, false]).unwrap();
        same(&format!("{spec} kv_store k_pool"), &kp2, &kp);
        same(&format!("{spec} kv_store v_pool"), &vp2, &vp);
        let host = |seed, pool_seed| {
            let (src, mut want) = (data(heads * m * d, seed), data(pages * heads * pt * d, pool_seed));
            for h in 0..heads {
                let (from, to) = (h * m * d, ((at[2] * heads + h) * pt + at[3]) * d);
                want[to..to + m * d].copy_from_slice(&src[from..from + m * d]);
            }
            want.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        assert!(bits(&kp2) == host(1, 3), "{spec} kv_store k_pool: not the host append");
        assert!(bits(&vp2) == host(2, 4), "{spec} kv_store v_pool: not the host append");
    }
}

#[test]
fn s1_f_ngpt_residual_glu_norm() {
    for (spec, dev) in devices() {
        let (rows, n) = (3usize, 1024usize);
        let (x, f) = (up(data(rows * n, 1), &dev), up(data(rows * n, 2), &dev));
        let (alpha, w) = (
            up(data(n, 3), &dev),
            up(data(n, 4).iter().map(|v| v * 0.5 + 1.0).collect(), &dev),
        );
        for renorm in [false, true] {
            let want = <CubeBackend as OpsCube>::ngpt_residual_fused(
                x.clone(),
                f.clone(),
                alpha.clone(),
                w.clone(),
                rows,
                n,
                1e-6,
                renorm,
            );
            let out = nan(rows * n, &dev);
            ngpt_residual_into([&x, &f, &alpha, &w], [&out], [rows, n], 1e-6, renorm);
            same(&format!("{spec} ngpt_residual {renorm}"), &out, &want);
        }
        let (gs, us) = (up(data(n, 5), &dev), up(data(n, 6), &dev));
        for flags in [[false, false], [true, true]] {
            let want = <CubeBackend as OpsCube>::glu_norm_fused(
                x.clone(),
                gs.clone(),
                f.clone(),
                us.clone(),
                w.clone(),
                rows,
                n,
                1e-6,
                flags,
            );
            let out = nan(rows * n, &dev);
            glu_norm_into([&x, &gs, &f, &us, &w], [&out], [rows, n], 1e-6, flags);
            same(&format!("{spec} glu_norm {flags:?}"), &out, &want);
        }
    }
}
