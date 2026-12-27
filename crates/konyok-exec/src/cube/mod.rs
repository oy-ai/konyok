// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O, konyok M4-C2). The CubeCL plan executor ( §3): an
//! [`konyok_plan::plan::Plan`] whose steps are Cube rules (`src/c/*.rs`, M4 template T-R) and islands
//! ([`island`]), run on any CubeCL device through the device launchers of
//! `konyok_kernel::launch::LaunchRegistry`. The names it builds on are [`seam`] (M4-C0).
//!
//! `CubeBatch` steps several live sequences in one call (`batch.rs`).
//!
//! Files: `mod.rs`, `seam.rs` and the contract part of `replay.rs` are O files; the others
//! are the `out` files of M4-E02 (`arena.rs`), E03 (`loader.rs`), E04 (`dry.rs`), E05 (`exec.rs`),
//! E06 (`island.rs`), P01 (`Replayer` in `replay.rs`) and P02 (`capture.rs`); their stubs return
//! `Error::not_yet("M4-<id>")`. `replay_wgpu.rs` is the wgpu `replay::Capture`.
//!
//! A Cube plan's launches ([`seam`]): `Launch::name` = launcher id, `pso` = [`Encoder::pso`] of
//! that id, `params` = the launcher args, `grid = [1, 1, 1]`, `threads = 0`; the launcher's
//! `describe` gives the dispatches. `BufRef`s name plan values (bound to [`Arena`] views or, when
//! the value has no slot, to the value's own tensor), loader buffers (`W`), states and scratch.

pub mod seam;

konyok_backend::with_cube! {
    mod arena;
    mod batch;
    mod capture;
    mod dry;
    mod exec;
    pub mod island;
    mod loader;
    pub mod replay;
    mod replay_wgpu;
    pub mod rules;

    pub use arena::Arena;
    pub use batch::{CubeBatch, FEW_ROWS};
    pub use capture::CubeCapture;
    pub use dry::{dry, dry_rows};
    pub use exec::run;
    pub use loader::CubeLoader;
    pub use replay_wgpu::{WgpuCapture, plan_key};

    use konyok_backend::burn_cubecl::tensor::CubeTensor;
    use konyok_backend::devcaps::DevCaps;
    use konyok_core::{Result, declare_registry};
    use konyok_graph::{ActivationTap, SequenceCache};
    use konyok_ir::kernel::Encoder;
    use konyok_ir::ty::{Graph, SeqRows, ValId};
    use konyok_ir::{CallClass, Kernel, Match};
    use konyok_plan::plan::Plan;

    /// The device form of a value.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Form {
        F32,
        /// Half (the half GEMM's input).
        F16,
        /// F32 with published Q8_1 codes (`konyok_ops::q8`).
        Q8,
    }

    /// A value of a Cube run.
    #[derive(Debug, Clone)]
    pub struct Val {
        pub t: CubeTensor,
        pub form: Form,
    }

    /// A kernel of the Cube plan (`cube_rule!`, M4-C4). A producer writes `F16` / `Q8` only if
    /// every reader accepts it.
    pub trait CubeRule: Kernel {
        /// The forms this rule reads its input `input` in.
        fn accepts(&self, _m: &Match, _input: ValId) -> &'static [Form] {
            &[Form::F32]
        }
    }

    declare_registry!(
        /// Every Cube rule (`src/c/*.rs`) and island (registered here and in
        /// `konyok_ir::KernelRegistry`).
        pub CubeRuleRegistry => dyn CubeRule
    );

    /// What one call of a Cube plan reads and writes.
    pub struct CubeRun<'a, 'c> {
        /// The graph the plan was tiled from (M4-E05: islands run on it).
        pub g: &'a Graph,
        /// The sequences of the call in row order.
        pub seqs: &'a [SeqRows],
        /// `caches[seq.slot]` belongs to `seqs[i]`.
        pub caches: &'a mut [&'c mut dyn SequenceCache],
        pub tap: Option<&'a mut dyn ActivationTap>,
        /// Per graph value: its device value once written (`vals[0]` = the input, set by the caller).
        pub vals: &'a mut [Option<Val>],
        pub arena: &'a Arena,
        pub ld: &'a CubeLoader,
    }

    impl std::fmt::Debug for CubeRun<'_, '_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CubeRun")
                .field("seqs", &self.seqs)
                .field("vals", &self.vals.len())
                .finish()
        }
    }

    /// The Cube rules ([`CubeRuleRegistry`] ids in `konyok_ir::KernelRegistry`) and the islands
    /// ([`island::islands`]) of a plan on back end `cuda` (`true`: the `Cuda` rules join
    /// the `Cube` ones, seam 6), in registry order.
    pub fn kernels(cuda: bool) -> Vec<&'static dyn Kernel> {
        use konyok_ir::kernel::Backend;
        konyok_ir::KernelRegistry::all()
            .into_iter()
            .filter(|k| {
                k.decl().backend == Backend::Cube || (cuda && k.decl().backend == Backend::Cuda)
            })
            .chain(island::islands())
            .collect()
    }

    /// Tiles `g` for `class` with `ks` (normally [`kernels`]) under `caps` (`SelectCx::caps`) and
    /// builds the plan (`konyok_plan::plan::build`, `ld` the load context of the Cube rules).
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        g: &Graph,
        class: CallClass,
        numerics: konyok_ir::kernel::Numerics,
        ks: &[&'static dyn Kernel],
        off: &std::collections::BTreeSet<&str>,
        caps: &DevCaps,
        ld: &mut CubeLoader,
        max_t: usize,
        max_ctx: usize,
    ) -> Result<Plan> {
        let cx = konyok_ir::SelectCx {
            g,
            class,
            numerics,
            backend: konyok_ir::kernel::Backend::Cube,
            caps: Some(caps),
        };
        let steps = konyok_plan::fuse::tile(g, ks, &cx, off)?;
        let mut lcx = konyok_ir::kernel::LoadCx { g, x: ld };
        let mut p = konyok_plan::plan::build(g, steps, &mut lcx, max_t, max_ctx)?;
        p.class = class;
        Ok(p)
    }

    /// Emits every step of `plan` into `e` (the body both [`run`] and [`dry`] share).
    pub fn emit(plan: &Plan, e: &mut dyn Encoder) -> Result<()> {
        for (s, p) in plan.steps.iter().zip(&plan.preps) {
            s.kernel.emit(&s.m, p, e)?;
        }
        Ok(())
    }
}
