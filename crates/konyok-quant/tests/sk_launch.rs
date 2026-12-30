// SPDX-License-Identifier: Apache-2.0

//! konyok M4 rows K08..K13: the skeleton launchers `q.sk_*`. Registered; `describe` is
//! `Some` on the cube-cpu caps for a small case; for gemv / gemm_x / gemm_cmma the launch writes
//! what the direct `_into` call writes, bit for bit (cube-cpu).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    #[path = "it/sk_common/mod.rs"]
    mod sk_common;

    use konyok_kernel::launch::{LaunchCx, LaunchRegistry};
    use konyok_quant::sk::{self, gemv::SkArgs};
    use sk_common::*;

    const ROWS: usize = 7;
    const T: usize = 3;

    fn caps(dev: &burn::tensor::Device) -> (konyok_backend::cubecl::client::Client, konyok_backend::devcaps::DevCaps) {
        let client = match dev.as_dispatch() {
            burn::backend::DispatchDevice::Cube(d) => d.client(),
            _ => panic!("not a CubeCL device"),
        };
        let bc = konyok_backend::BackendCaps { kind: konyok_backend::DeviceKind::Cpu, cubecl_kernels: true, ..Default::default() };
        let c = konyok_backend::devcaps::dev_caps(&client, &bc);
        (client, c)
    }

    /// `id` against the direct call `direct` on a Q8_0 weight of ROWS × 3·32, T rows.
    fn same(id: &str, direct: &dyn Fn(&SkArgs, &[konyok_backend::burn_cubecl::tensor::CubeTensor]) -> konyok_core::Result<()>, extra: &[u32]) {
        let dev = dev();
        let (client, c) = caps(&dev);
        let l = LaunchRegistry::get(id).unwrap_or_else(|| panic!("launcher {id} is not registered"));
        let (fmt, group, cols) = (sk::F_Q8_0, 0u32, 96usize);
        let a = SkArgs { fmt, group, rows: ROWS as u32, cols: cols as u32, t: T as u32 };
        let mut args = vec![fmt, group, ROWS as u32, cols as u32, T as u32];
        args.extend_from_slice(extra);
        assert!(l.describe(&args, &c).is_some(), "{id}: describe refuses {args:?}");
        let wb = seeded_blocks(fmt, group, ROWS * 3, 11);
        let (w, tab, x) = (words(&wb, &dev), ints(sk::tab_of(fmt), &dev), floats(acts(T * cols, 12), T, cols, &dev));
        let (o1, o2) = (floats(vec![0.0; T * ROWS], T, ROWS, &dev), floats(vec![0.0; T * ROWS], T, ROWS, &dev));
        let cx = LaunchCx { client: &client, device: &dev, caps: &c };
        l.launch(&cx, &args, &[w.clone(), tab.clone(), x.clone(), o1.clone()]).unwrap();
        direct(&a, &[w, tab, x, o2.clone()]).unwrap();
        let (g, want) = (host(&o1), host(&o2));
        assert!(g.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{id}: launch differs from the direct call");
    }

    #[test]
    fn q_sk_gemv() {
        same("q.sk_gemv", &|a, b| sk::gemv::gemv_into(a, true, &b[0], &b[1], &b[2], &b[3]), &[1]);
    }

    #[test]
    fn q_sk_gemm_x() {
        same("q.sk_gemm_x", &|a, b| sk::gemm_x::gemm_x_into(a, &b[0], &b[1], &b[2], &b[3]), &[]);
    }

    #[test]
    fn q_sk_gemm_cmma() {
        same("q.sk_gemm_cmma", &|a, b| sk::gemm_cmma::gemm_cmma_into(a, &b[0], &b[1], &b[2], &b[3]), &[]);
    }

    fn registered(id: &str, a: &[u32]) {
        let dev = dev();
        let (_, c) = caps(&dev);
        let l = LaunchRegistry::get(id).unwrap_or_else(|| panic!("launcher {id} is not registered"));
        assert!(l.describe(a, &c).is_some(), "{id}: describe refuses {a:?}");
    }

    #[test]
    fn q_sk_gemv_id() {
        registered("q.sk_gemv_id", &[sk::F_Q8_0, 0, 8, 64, 2, 4, 2, 1]);
    }

    #[test]
    fn q_sk_gemm_id() {
        registered("q.sk_gemm_id", &[sk::F_Q8_0, 0, 8, 64, 4, 2]);
    }

    #[test]
    fn q_sk_moe() {
        registered("q.sk_moe", &[0, 2, 8, 2, 1, 1.0f32.to_bits()]);
    }
}
