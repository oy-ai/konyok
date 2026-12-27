// SPDX-License-Identifier: Apache-2.0
#![allow(
    missing_docs,
    rustdoc::private_intra_doc_links,
    rustdoc::redundant_explicit_links
)]

//! The eager executor ( §3, M2a): a typed graph ([`konyok_ir::Graph`]) runs
//! as a tiling of kernels ([`konyok_plan`]) on burn tensors. Single-brick kernels live in `src/k/`,
//! composites lifted unchanged from the qwen35 plugin in `src/f/` (both found by `build.rs`,
//! registered in [`konyok_ir::KernelRegistry`]). [`model::GraphModel`] is a `CausalLm` for any
//! resolved MDF, [`arch::GraphArch`] its `ModelArch`, [`mod@reference`] the host interpreter over
//! `Brick::eval`, [`replay`] the CUDA-graph decode runner.
//!
//! [`geom::geometry`]: a vision MDF's preprocess geometry (seam S6) for both vision encoders.
//!
//! M5: [`sources::MdfSources`] (the weight source of an MDF naming several sources) and
//! [`open::resolve`] (the one path from a weight source to a resolved model definition).
//!
//! M4: [`cube`] the CubeCL plan executor (konyok-m4.md; M4-C0 seams, M4-C2 contract).
//!
//! M3 (Apple only): [`plan`] the plan executor over a Metal tiling, [`metal`] its device layer;
//! private `src/mk/` (plan kernels and fragments) and `src/msl/` (MSL parts), found by `build.rs`.
//!
//! Contract files (O only): `lib.rs`, `eager/{mod,cx,vals}.rs`, `seams.rs`, `taps.rs`,
//! `plan/{mod,cx,frag}.rs`, `metal/mod.rs`. Every other file is the `out` file of one task; its
//! stubs return `Error::not_yet("<task id>")`.

/// Declares the eager kernels of a `src/k` or `src/f` file: per entry a registered static `$st`
/// with its id, pattern, rank, `lifted` and lead bind name. The file defines `guard`, `prepare`
/// and `run` (`fn(&K, ..)`, the `Kernel` methods' arguments); `emit` is `Unsupported` (eager only).
macro_rules! eager_kernels {
    ($($st:ident = $id:literal, $pat:expr, $rank:literal, $lifted:literal, $lead:expr;)+) => {
        /// A kernel of this file.
        #[derive(Debug)]
        pub struct K {
            /// The registered id of the kernel.
            pub id: &'static str,
            /// The kernel declaration: pattern, rank, `lifted`.
            pub decl: &'static konyok_ir::KernelDecl,
            /// The bind name of the lead linear (`Kernel::lead`).
            pub lead: Option<&'static str>,
        }
        $(
            /// The registered kernel of this file.
            pub static $st: K = K {
                id: $id,
                decl: &$crate::eager::cx::decl(&$pat, $rank, $lifted),
                lead: $lead,
            };
            konyok_core::register!(konyok_ir::KernelRegistry, $st);
        )+
        impl konyok_core::Plugin for K {
            fn id(&self) -> &'static str {
                self.id
            }
        }
        impl konyok_ir::Kernel for K {
            fn decl(&self) -> &'static konyok_ir::KernelDecl {
                self.decl
            }
            fn guard(&self, m: &konyok_ir::Match, cx: &konyok_ir::SelectCx<'_>) -> bool {
                guard(self, m, cx)
            }
            fn lead(&self, m: &konyok_ir::Match) -> Option<konyok_ir::NodeId> {
                let b = self.lead?;
                m.nodes.iter().find(|n| n.bind == b).map(|n| n.id)
            }
            fn prepare(
                &self,
                m: &konyok_ir::Match,
                ld: &mut konyok_ir::kernel::LoadCx<'_>,
            ) -> konyok_core::Result<konyok_ir::kernel::Prep> {
                prepare(self, m, ld)
            }
            fn run(
                &self,
                m: &konyok_ir::Match,
                p: &konyok_ir::kernel::Prep,
                cx: &mut konyok_ir::kernel::RunCx<'_, '_>,
            ) -> konyok_core::Result<konyok_ir::kernel::Ran> {
                run(self, m, p, cx)
            }
            fn emit(
                &self,
                _m: &konyok_ir::Match,
                _p: &konyok_ir::kernel::Prep,
                _e: &mut dyn konyok_ir::kernel::Encoder,
            ) -> konyok_core::Result<()> {
                Err(konyok_core::Error::Unsupported(format!("{}: eager only", self.id)))
            }
        }
    };
}

/// Declares the Cube rule of a `src/c/<stem>.rs` file: a registered static `$st` with id
/// `c_<stem>`, the rule's pattern, rank, numerics and back end (`Cube`, or `Cuda` for a CUDA-only
/// rule). The file defines `guard(&K, &Match, &SelectCx) -> bool`, `prepare(&K, &Match, &mut
/// LoadCx) -> Result<Prep>` (a [`RulePrep`]), `emit(&K, &Match, &Prep, &mut dyn Encoder) ->
/// Result<()>` and `accepts(&K, &Match, ValId) -> &'static [Form]` (`&[Form::F32]` unless the
/// row says otherwise). `run` (the eager executor) answers `Ran::Declined`; the rule is registered
/// in `konyok_ir::KernelRegistry` and in [`super::CubeRuleRegistry`].
#[allow(unused_macros)]
macro_rules! cube_rule {
    ($st:ident = $stem:literal, $pat:expr, $rank:expr, $numerics:expr, $backend:expr;) => {
        /// The rule of this file.
        #[derive(Debug)]
        pub struct K {
            /// The registered id of the rule.
            pub id: &'static str,
            /// The kernel declaration: pattern, rank, numerics, back end.
            pub decl: &'static konyok_ir::KernelDecl,
        }
        /// The registered rule of this file.
        pub static $st: K = K {
            id: concat!("c_", $stem),
            decl: &$crate::cube::rules::decl(&$pat, $rank, $numerics, $backend),
        };
        konyok_core::register!(konyok_ir::KernelRegistry, $st);
        konyok_core::register!($crate::cube::CubeRuleRegistry, $st);
        impl konyok_core::Plugin for K {
            fn id(&self) -> &'static str {
                self.id
            }
        }
        impl konyok_ir::Kernel for K {
            fn decl(&self) -> &'static konyok_ir::KernelDecl {
                self.decl
            }
            fn guard(&self, m: &konyok_ir::Match, cx: &konyok_ir::SelectCx<'_>) -> bool {
                guard(self, m, cx)
            }
            fn prepare(
                &self,
                m: &konyok_ir::Match,
                ld: &mut konyok_ir::kernel::LoadCx<'_>,
            ) -> konyok_core::Result<konyok_ir::kernel::Prep> {
                prepare(self, m, ld)
            }
            fn run(
                &self,
                _m: &konyok_ir::Match,
                _p: &konyok_ir::kernel::Prep,
                _cx: &mut konyok_ir::kernel::RunCx<'_, '_>,
            ) -> konyok_core::Result<konyok_ir::kernel::Ran> {
                Ok(konyok_ir::kernel::Ran::Declined)
            }
            fn emit(
                &self,
                m: &konyok_ir::Match,
                p: &konyok_ir::kernel::Prep,
                e: &mut dyn konyok_ir::kernel::Encoder,
            ) -> konyok_core::Result<()> {
                emit(self, m, p, e)
            }
        }
        impl $crate::cube::CubeRule for K {
            fn accepts(
                &self,
                m: &konyok_ir::Match,
                input: konyok_ir::ValId,
            ) -> &'static [$crate::cube::Form] {
                accepts(self, m, input)
            }
        }
    };
}

pub mod arch;
pub mod arch_default;
pub mod arch_embedded;
pub mod arch_plan;
pub mod cube;
pub mod eager;
pub mod encoder;
mod force;
pub mod geom;
pub mod lock;
#[cfg(target_vendor = "apple")]
pub mod metal;
pub mod model;
pub mod open;
#[cfg(target_vendor = "apple")]
pub mod plan;
pub mod reference;
pub mod replay;
pub mod seams;
pub mod sources;
pub mod taps;
pub mod train;

/// Single-brick kernels (tasks K01–K15), one file each.
pub mod k {
    include!(concat!(env!("OUT_DIR"), "/k.rs"));
}

/// Composites lifted from the qwen35 plugin (tasks F01–F15) and the gemma4 and dory plugins
/// (konyok-m2b GM, DY), one file each.
pub mod f {
    include!(concat!(env!("OUT_DIR"), "/f.rs"));
}

/// Plan kernels (`S-*` seams, `F-*` fragments): registered in [`konyok_ir::KernelRegistry`].
#[cfg(target_vendor = "apple")]
mod mk {
    include!(concat!(env!("OUT_DIR"), "/mk.rs"));
}

konyok_backend::with_cube! {
    /// Cube rules (konyok M4 template T-R), one file each, found by `build.rs`.
    mod c {
        include!(concat!(env!("OUT_DIR"), "/c.rs"));
    }
}

/// MSL parts (`L-*`): registered in [`plan::cx::MslRegistry`].
#[cfg(target_vendor = "apple")]
mod msl {
    include!(concat!(env!("OUT_DIR"), "/msl.rs"));
}

pub use eager::cx::{Eager, Loader, Parts, Pass};
pub use eager::liveness::LivePeak;
pub use eager::vals::{Dyn, Sel};
pub use model::GraphModel;

konyok_core::plugin_anchor!();

/// Links the bricks with this crate (graphs are typed through `konyok_ir::BrickRegistry`).
pub fn link_bricks() {
    konyok_core::link_plugins!(konyok_bricks);
}
