// SPDX-License-Identifier: Apache-2.0

//! `dry_unit`: `cube::dry` over a hand plan with a test launcher.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "it/common/mod.rs"]
mod common;

konyok_backend::with_cube! {
    use common::region;
    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_backend::devcaps::DevCaps;
    use konyok_backend::ltrace::{Disp, Rec};
    use konyok_core::{Error, Plugin, Result};
    use konyok_exec::cube;
    use konyok_ir::kernel::{Backend, BufId, BufRef, Encoder, KernelDecl, Launch, LoadCx, Numerics, Prep, Ran, RunCx};
    use konyok_ir::{Kernel, Match, Pat, SelectCx};
    use konyok_kernel::launch::{LaunchCx, LaunchRegistry, Launcher};
    use smallvec::smallvec;

    /// `test.unit`: one dispatch of grid `[a0, 1, 1]`; refuses `a0 == 0`.
    #[derive(Debug)]
    struct UnitL;

    impl Plugin for UnitL {
        fn id(&self) -> &'static str {
            "test.unit"
        }
    }

    impl Launcher for UnitL {
        fn describe(&self, a: &[u32], _caps: &DevCaps) -> Option<Vec<Disp>> {
            let n = *a.first()?;
            (n > 0).then(|| {
                vec![Disp {
                    name: "unit".into(),
                    grid: [n, 1, 1],
                    sizes: vec![4 * u64::from(n); 2],
                    info: vec![],
                }]
            })
        }
        fn launch(&self, _cx: &LaunchCx<'_>, _a: &[u32], _bufs: &[CubeTensor]) -> Result<()> {
            Err(Error::Unsupported("test launcher".into()))
        }
    }

    konyok_core::register!(LaunchRegistry, UnitL);

    static PAT: Pat = Pat::Op {
        brick: "rms_norm",
        args: &[Pat::Any("x")],
        bind: "n",
        export: false,
    };
    static DECL: KernelDecl = KernelDecl {
        pat: &PAT,
        backend: Backend::Cube,
        formats: &[],
        numerics: Numerics::Exact,
        rank: 1000,
        lifted: false,
    };

    /// Emits `test.unit` with params `ps` (two launches when `ps` has two entries).
    #[derive(Debug)]
    struct UnitK(&'static [u64]);

    impl Plugin for UnitK {
        fn id(&self) -> &'static str {
            "test_unit_rule"
        }
    }

    impl Kernel for UnitK {
        fn decl(&self) -> &'static KernelDecl {
            &DECL
        }
        fn guard(&self, _m: &Match, _cx: &SelectCx<'_>) -> bool {
            true
        }
        fn prepare(&self, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
            Ok(Prep(Box::new(())))
        }
        fn run(&self, _m: &Match, _p: &Prep, _cx: &mut RunCx<'_, '_>) -> Result<Ran> {
            Ok(Ran::Declined)
        }
        fn emit(&self, m: &Match, _p: &Prep, e: &mut dyn Encoder) -> Result<()> {
            let x = m.vals[0].1;
            for &p in self.0 {
                let pso = e.pso("test.unit")?;
                e.launch(Launch {
                    name: "test.unit".into(),
                    pso,
                    bufs: smallvec![BufRef { id: BufId::Val(x, 0), off: 0, len: 64 }],
                    writes: 0,
                    params: smallvec![p, 3],
                    grid: [1, 1, 1],
                    threads: 0,
                });
            }
            Ok(())
        }
    }

    static K_OK: UnitK = UnitK(&[7, 9]);
    static K_REFUSED: UnitK = UnitK(&[0]);
    static K_WIDE: UnitK = UnitK(&[1 << 32]);

    /// A one-step plan of `k` at the first `rms_norm` of tiny toyllama's graph.
    fn plan(k: &'static dyn Kernel) -> konyok_plan::plan::Plan {
        let path = common::tiny("toyllama", false);
        let (_, r) = common::resolved("toyllama", &path);
        let g = region::graph_raw(&r);
        let used = vec![false; g.nodes.len()];
        let root = g.nodes.iter().position(|n| n.op == "rms_norm").unwrap() as u32;
        let m = konyok_ir::pat::find(&g, k.decl().pat, root, &used).unwrap();
        konyok_plan::plan::Plan {
            class: region::class_of("decode").0,
            steps: vec![konyok_plan::Step { kernel: k, m }],
            preps: vec![Prep(Box::new(()))],
            arena: Default::default(),
            decl: Default::default(),
            bytes: Default::default(),
        }
    }

    #[test]
    fn dry_unit() {
        common::link();
        let caps = DevCaps::default();
        let recs = cube::dry(&plan(&K_OK), &caps).unwrap();
        let want: Vec<Rec> = [7u32, 9]
            .iter()
            .map(|&n| Rec {
                w: "test.unit".into(),
                a: vec![n, 3],
                d: UnitL.describe(&[n, 3], &caps).unwrap(),
            })
            .collect();
        assert_eq!(recs, want);
        let e = cube::dry(&plan(&K_REFUSED), &caps).unwrap_err();
        assert!(e.to_string().contains("test.unit"), "{e}");
        assert!(cube::dry(&plan(&K_WIDE), &caps).is_err());
    }

    #[test]
    fn dry_unit_unknown_launcher() {
        common::link();
        #[derive(Debug)]
        struct Ghost;
        impl Plugin for Ghost {
            fn id(&self) -> &'static str {
                "test_ghost"
            }
        }
        impl Kernel for Ghost {
            fn decl(&self) -> &'static KernelDecl {
                &DECL
            }
            fn guard(&self, _m: &Match, _cx: &SelectCx<'_>) -> bool {
                true
            }
            fn prepare(&self, _m: &Match, _ld: &mut LoadCx<'_>) -> Result<Prep> {
                Ok(Prep(Box::new(())))
            }
            fn run(&self, _m: &Match, _p: &Prep, _cx: &mut RunCx<'_, '_>) -> Result<Ran> {
                Ok(Ran::Declined)
            }
            fn emit(&self, _m: &Match, _p: &Prep, e: &mut dyn Encoder) -> Result<()> {
                let pso = e.pso("test.ghost")?;
                e.launch(Launch {
                    name: "test.ghost".into(),
                    pso,
                    bufs: smallvec![],
                    writes: 0,
                    params: smallvec![1],
                    grid: [1, 1, 1],
                    threads: 0,
                });
                Ok(())
            }
        }
        static G: Ghost = Ghost;
        let e = cube::dry(&plan(&G), &DevCaps::default()).unwrap_err();
        assert!(e.to_string().contains("test.ghost"), "{e}");
    }
}
