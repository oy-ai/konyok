// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file). A brick is the meaning of one op (2.2); kernels
//! are its speed ([`crate::Kernel`]).

use crate::ty::{Attrs, HostState, HostVal, HostW, SeqRows, Sig, VTy};
use konyok_core::{Plugin, Result, declare_registry};

/// The semantics of one op of the catalog. `Plugin::id` is the op name the MDF uses.
pub trait Brick: Plugin {
    /// Output types, weight slots and state of an application to inputs of types `ins`; refuses
    /// bad attrs or input types with `Error::Format`.
    fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig>;
    /// The reference: outputs on the host. `w` follows `Sig::weights` (`None` = optional, absent).
    fn eval(
        &self,
        a: &Attrs,
        ins: &[HostVal],
        w: &[Option<HostW<'_>>],
        st: Option<&mut HostState>,
        seqs: &[SeqRows],
    ) -> Result<Vec<HostVal>>;
}

declare_registry!(
    /// Every brick (crate konyok-bricks, `src/bricks/*.rs`).
    pub BrickRegistry => dyn Brick
);
