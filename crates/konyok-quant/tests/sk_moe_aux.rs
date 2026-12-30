// SPDX-License-Identifier: Apache-2.0

//! konyok M4-K04 (rows K04a: `aux_route`, K04b: `aux_map aux_swiglu aux_combine`): the moved MoE
//! auxiliaries `konyok_quant::sk::moe_aux::*` write, bit for bit on cube-cpu, what the old copies in
//! `konyok_quant::cube::moe_cube` write (their host wrappers `route`, `map`, `swiglu`, `combine`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "it/sk_common/mod.rs"]
    mod sk_common;

    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_backend::cubecl::prelude::*;
    use konyok_quant::cube::moe_cube as old;
    use konyok_quant::sk::moe_aux;
    use sk_common::*;

    fn host_i32(t: &CubeTensor) -> Vec<i32> {
        bytemuck::pod_collect_to_vec(&host_bytes(t))
    }

    fn same_f32(what: &str, a: &CubeTensor, b: &CubeTensor) {
        let (x, y) = (host(a), host(b));
        assert_eq!(x.len(), y.len(), "{what}: length");
        assert!(x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()), "{what}: differs from the old kernel");
    }

    /// A seeded, non-trivial vector (acts(): uniform in [-1, 1]).
    fn v(n: usize, seed: u64) -> Vec<f32> {
        acts(n, seed).into_iter().map(|x| x * 3.0).collect()
    }

    /// `z` ids in `0..e` with repeats; the upper half of the experts stays empty.
    fn ids_of(z: usize, e: usize) -> Vec<i32> {
        (0..z).map(|i| ((i * 7 + i / 3 * 5) % (e / 2)) as i32).collect()
    }

    #[test]
    fn aux_route() {
        let dev = dev();
        for (t, e, k, norm, scale) in [(3usize, 40usize, 4usize, true, 2.5f32), (2, 70, 6, false, 1.0)] {
            let logits = floats(v(t * e, 5 + e as u64), t, e, &dev);
            let (want_ids, want_w) = old::route(&logits, t, e, k, norm, scale).unwrap();
            let client = logits.client.clone();
            let units = e.next_power_of_two().clamp(32, 256);
            let per = e.div_ceil(units);
            let ids = ints(vec![-1; t * k], &dev);
            let wts = floats(vec![-1.0; t * k], t, k, &dev);
            // SAFETY: the same launch as `old::route`: cube t reads logits row t, writes ids / wts t·k .. t·k + k.
            unsafe {
                moe_aux::moe_route::launch_unchecked(
                    &client,
                    CubeCount::Static(t as u32, 1, 1),
                    CubeDim::new_1d(units as u32),
                    logits.clone().into_tensor_arg(),
                    ids.clone().into_tensor_arg(),
                    wts.clone().into_tensor_arg(),
                    e as u32,
                    k as u32,
                    u32::from(norm),
                    u32::from(scale != 0.0 && scale != 1.0),
                    scale,
                    units,
                    per,
                );
            }
            assert_eq!(host_i32(&ids), host_i32(&want_ids), "route ids (e={e})");
            same_f32("route weights", &wts, &want_w);
        }
    }

    #[test]
    fn aux_map() {
        let dev = dev();
        let (e, k, z) = (24usize, 4usize, 20usize);
        let ids_v = ids_of(z, e);
        let ids = ints(ids_v, &dev);
        let (w_x, w_inv, w_tab) = old::map(&ids, z, e, k).unwrap();
        let client = ids.client.clone();
        let (xrows, inv, tab) = (ints(vec![-1; z], &dev), ints(vec![-1; z], &dev), ints(vec![-1; 3 * e], &dev));
        // SAFETY: the same launch as `old::map`.
        unsafe {
            moe_aux::moe_map::launch_unchecked(
                &client,
                CubeCount::Static(e as u32, 1, 1),
                CubeDim::new_1d(256),
                ids.clone().into_tensor_arg(),
                xrows.clone().into_tensor_arg(),
                inv.clone().into_tensor_arg(),
                tab.clone().into_tensor_arg(),
                z as u32,
                k as u32,
                256usize,
            );
        }
        assert_eq!(host_i32(&xrows), host_i32(&w_x), "map xrows");
        assert_eq!(host_i32(&inv), host_i32(&w_inv), "map inv");
        assert_eq!(host_i32(&tab), host_i32(&w_tab), "map tab");
        assert!(host_i32(&tab).chunks(3).any(|c| c[2] > 1), "the case must group several rows");
    }

    #[test]
    fn aux_swiglu() {
        let dev = dev();
        let (z, f) = (5usize, 37usize);
        let g = floats(v(z * f, 21), z, f, &dev);
        let u = floats(v(z * f, 22), z, f, &dev);
        let want = old::swiglu(&g, &u, z, f).unwrap();
        let out = floats(vec![-1.0; z * f], z, f, &dev);
        let n = z * f;
        // SAFETY: the same launch as `old::swiglu`: unit i < n reads g[i], u[i], writes out[i].
        unsafe {
            moe_aux::moe_swiglu::launch_unchecked(
                &g.client,
                CubeCount::Static(n.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                g.clone().into_tensor_arg(),
                u.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                n as u32,
            );
        }
        same_f32("swiglu", &out, &want);
    }

    #[test]
    fn aux_combine() {
        let dev = dev();
        let (t, k, e, nexp) = (3usize, 4usize, 70usize, 24usize);
        let z = t * k;
        let ids = ints(ids_of(z, nexp), &dev);
        let (_, inv, _) = old::map(&ids, z, nexp, k).unwrap();
        let y = floats(v(z * e, 31), z, e, &dev);
        let w = floats(v(z, 32), t, k, &dev);
        let (sh, g) = (floats(v(t * e, 33), t, e, &dev), floats(v(t, 34), t, 1, &dev));
        for (gathered, shared) in [(true, true), (false, false), (true, false)] {
            let want = old::combine(&y, gathered.then_some(&inv), &w, shared.then_some((&sh, &g)), t, k, e).unwrap();
            let out = floats(vec![-1.0; t * e], t, e, &dev);
            let (sh_a, g_a) = if shared { (sh.clone(), g.clone()) } else { (y.clone(), w.clone()) };
            let inv_a = if gathered { inv.clone() } else { w.clone() };
            // SAFETY: the same launch as `old::combine`.
            unsafe {
                moe_aux::moe_combine::launch_unchecked(
                    &y.client,
                    CubeCount::Static(e.div_ceil(256) as u32, t as u32, 1),
                    CubeDim::new_1d(256),
                    y.clone().into_tensor_arg(),
                    inv_a.into_tensor_arg(),
                    w.clone().into_tensor_arg(),
                    sh_a.into_tensor_arg(),
                    g_a.into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    e as u32,
                    k as u32,
                    gathered,
                    shared,
                );
            }
            same_f32(&format!("combine (gathered {gathered}, shared {shared})"), &out, &want);
        }
    }
}
