// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C3b / C3e (m4a 12-11): the launch recorder on a real CubeCL runtime. A burn op
//! inside a scope is filed under it, with its shape on wgpu (`-- wgpu`, C3b) and by name on the
//! CPU runtime (`-- cpu`, C3e). Run with `--test-threads=1` (the recorder is process-global).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

konyok_backend::with_cube! {
    use burn::tensor::Tensor;
    use konyok_backend::ltrace;

    fn one(spec: &str) -> Option<ltrace::Rec> {
        let Ok(device) = konyok_backend::open(&spec.parse().unwrap()) else {
            return None;
        };
        let x = Tensor::<1>::ones([1024], &device);
        let _ = (x.clone() + 1.0).into_data();
        ltrace::begin();
        let y = {
            let _s = ltrace::scope("t.add", &[1024]);
            x + 1.0
        };
        let _ = y.into_data();
        let mut recs = ltrace::end();
        assert_eq!(recs.len(), 1, "{recs:?}");
        Some(recs.remove(0))
    }

    #[test]
    fn cpu() {
        let Some(r) = one("cpu") else { return };
        assert_eq!(r.w, "t.add");
        assert!(!r.d.is_empty(), "no dispatch filed under the scope");
        assert!(r.d.iter().all(|d| !d.name.is_empty()));
    }

    #[test]
    fn wgpu() {
        for spec in ["metal", "vulkan"] {
            let Some(r) = one(spec) else { continue };
            assert!(!r.d.is_empty(), "{spec}: no dispatch filed under the scope");
            for d in &r.d {
                assert!(d.grid.iter().all(|&g| g > 0), "{spec}: {d:?} has no grid");
                assert!(!d.sizes.is_empty(), "{spec}: {d:?} has no bindings");
            }
            return;
        }
        panic!("no wgpu runtime in this build (run with --features metal or vulkan)");
    }
}
