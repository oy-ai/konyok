// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! The typed IR of konyok: a resolved model definition becomes a flat typed [`Graph`]
//! ([`build`]); bricks give it meaning ([`Brick`]), kernels give it speed ([`Kernel`]), matched
//! by patterns ([`Pat`]) per call class ([`CallClass`]).

pub mod brick;
pub mod build;
pub mod class;
pub mod graph;
pub mod kernel;
pub mod lower;
pub mod pat;
pub mod print;
pub mod seam;
pub mod ty;

pub use brick::{Brick, BrickRegistry};
pub use class::{CallClass, SeqBucket, TBucket};
pub use kernel::{
    BufId, BufRef, Encoder, HostIo, HostJob, Io, Kernel, KernelDecl, KernelRegistry, Launch, Pipe,
    PsoId, SelectCx, StepCx, per_seq,
};
pub use pat::{MNode, Match, Pat};
pub use ty::{Dim, Graph, Node, NodeId, Sig, VKind, VTy, ValId, Value};
