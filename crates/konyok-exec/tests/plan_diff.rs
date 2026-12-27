// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C2: accept test of M4-E05 (`-- toyllama`) and M4-E08 (all six): the Cube plan (every
//! Cube rule and the islands) equals the eager path bit for bit on the tiny checkpoints, on
//! cube-cpu (`KONYOK_EXEC_DEVICE=cpu --features konyok-backend/cube-cpu --test-threads=1`; slow: the
//! S gate M4-T1 runs it in a quiet window). M4-N01 / N02 add `taps` and `adapters`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    macro_rules! archs {
        ($($a:ident;)+) => {
            $(
                #[test]
                fn $a() {
                    common::region::on_cube(|| {
                        common::region::check_plan_diff(stringify!($a), konyok_exec::cube::kernels(false));
                    });
                }
            )+
        };
    }

    archs! {
        toyllama;
        qwen3;
        qwen35;
        qwen35moe;
        gemma4;
        dory;
    }

    /// A route rule under islands: the eager `linear_id` and `combine` read the picks it wrote.
    #[test]
    fn picks_reach_islands() {
        common::region::on_cube(|| {
            for arch in ["gemma4", "qwen35moe"] {
                let mut kernels = konyok_exec::cube::island::islands();
                kernels.push(common::region::rule("route_cube"));
                common::region::check_plan_diff(arch, kernels);
            }
        });
    }
}
