// SPDX-License-Identifier: Apache-2.0

//! Whether this binary has the table that kernels look their types up in.
//!
//! `pliron` fills it at link time: every "type implements interface" is a static of its own that
//! only the section it is in connects to the rest (`linkme`). A linker that collects unreferenced
//! sections can drop the entries without a word: GNU ld does for `x86_64-pc-windows-gnu`
//! (<https://github.com/dtolnay/linkme/issues/25>). The program then starts, finds its devices and
//! panics at the first kernel.

use konyok_core::Result;

crate::with_cube! {
    /// `Err` when the table was not linked into this binary: `f32` has no size then. Needs no device.
    pub fn check() -> Result<()> {
        use crate::cubecl::ir::interfaces::SizedType;
        use crate::cubecl::ir::pliron::{context::Context, r#type::type_cast};
        use crate::cubecl::ir::types::scalar::Float32Type;

        let context = Context::new();
        let float = Float32Type::get(&context);
        if type_cast::<dyn SizedType>(&*float.deref(&context)).is_some() {
            return Ok(());
        }
        Err(konyok_core::Error::Internal(
            "the kernel type table is missing from this binary, so no kernel can run: the linker \
             dropped it (link with -Wl,--no-gc-sections)"
                .into(),
        ))
    }
}

crate::without_cube! {
    /// This build has no kernels, so it needs no table.
    pub fn check() -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_type_table_is_linked() {
        super::check().unwrap();
    }
}
