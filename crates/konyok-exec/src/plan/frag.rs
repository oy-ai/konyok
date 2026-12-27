// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O): a fragment, the moved lines of one engine's dispatches (W3 `F-*`). `C` is the
//! kernel's context (`P`, `W`, `A` of its seam), `E` the family's wrapper over
//! `&mut dyn Encoder` (`S-*-0`). A kernel's `emit` runs its fragments in order, or only the one
//! [`konyok_ir::kernel::Encoder::only`] names.

use konyok_core::Result;

pub struct Frag<C, E> {
    pub id: &'static str,
    pub emit: fn(&mut C, &mut E) -> Result<()>,
}

impl<C, E> Clone for Frag<C, E> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C, E> Copy for Frag<C, E> {}

impl<C, E> std::fmt::Debug for Frag<C, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Frag({})", self.id)
    }
}
