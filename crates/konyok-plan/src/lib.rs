// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]
#![allow(rustdoc::private_intra_doc_links)]

//! The planner of konyok: tile a [`konyok_ir::Graph`] with kernels per call class
//! ([`fuse::tile`]), tune the fusion per device ([`fuse_tune`]), print the result
//! ([`trace::text`]), cache it ([`cache::Plans`]).
//! A [`plan::Plan`] per call class feeds the plan executor, with its arena ([`arena`]),
//! bytes ([`mem`]), lock file ([`lock`]) and trace oracle ([`tracecmp`]).

pub mod arena;
pub mod cache;
pub mod fuse;
pub mod fuse_tune;
pub mod lock;
pub mod mem;
pub mod plan;
pub mod trace;
pub mod tracecmp;

use konyok_ir::{Kernel, Match};

/// One tile: a kernel and where it matched.
#[derive(Clone)]
pub struct Step {
    /// The kernel that serves the matched fragment.
    pub kernel: &'static dyn Kernel,
    /// Where the pattern matched in the graph.
    pub m: Match,
}

impl std::fmt::Debug for Step {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Step")
            .field("kernel", &self.kernel.id())
            .field("m", &self.m)
            .finish()
    }
}
