// SPDX-License-Identifier: Apache-2.0

//! Sizes the hand-written Metal kernels have fixed in their code. A model file with another size
//! would make them read or write outside their buffers, so its plan is refused when it is loaded.

use konyok_core::{Error, Result};

/// One size of the model file: its name, its value, whether the kernels take it, and what they take.
pub(crate) type Size = (&'static str, usize, bool, &'static str);

/// Refuses the first of `sizes` that the kernels of `family` do not take.
pub(crate) fn check(family: &str, sizes: &[Size]) -> Result<()> {
    match sizes.iter().find(|size| !size.2) {
        None => Ok(()),
        Some((name, got, _, takes)) => Err(Error::Unsupported(format!(
            "{family}: the model file has {name} = {got}, the Metal kernels take {takes}"
        ))),
    }
}
