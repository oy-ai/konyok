// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C2: accept test of M4-E06 (`konyok_exec::cube::island`): one island per eager
//! single-brick kernel (same pattern, `Backend::Cube`, rank `i32::MIN`), and a plan of islands only
//! equals the eager path on tiny toyllama, both on single-brick kernels.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    use konyok_exec::cube::island::islands;
    use konyok_ir::kernel::{Backend, Numerics};
    use konyok_ir::{Kernel, KernelRegistry, Pat};

    fn singles() -> Vec<&'static dyn Kernel> {
        common::link();
        KernelRegistry::all()
            .into_iter()
            .filter(|k| {
                let d = k.decl();
                d.backend == Backend::Burn && !d.lifted && matches!(d.pat, Pat::Op { .. }) && is_single(d.pat)
            })
            .collect()
    }

    /// `op(any, ..)`: one brick over plain inputs.
    fn is_single(p: &Pat) -> bool {
        match p {
            Pat::Op { args, .. } => args.iter().all(|a| !matches!(a, Pat::Op { .. })),
            _ => false,
        }
    }

    #[test]
    fn one_island_per_single_kernel() {
        let is = islands();
        let ss = singles();
        assert!(!ss.is_empty());
        assert_eq!(is.len(), ss.len(), "islands vs eager single-brick kernels");
        for s in ss {
            let i = is
                .iter()
                .find(|i| format!("{:?}", i.decl().pat) == format!("{:?}", s.decl().pat))
                .unwrap_or_else(|| panic!("no island for {}", s.id()));
            let d = i.decl();
            assert_eq!(d.backend, Backend::Cube, "{}", i.id());
            assert_eq!(d.rank, i32::MIN, "{}", i.id());
            assert_eq!(d.numerics, Numerics::Exact, "{}", i.id());
            assert!(!d.lifted, "{}", i.id());
        }
    }

    #[test]
    fn islands_only_equal_eager() {
        common::region::on_cube(|| common::region::check_plan_diff("toyllama", islands()));
    }
}
