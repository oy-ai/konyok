// SPDX-License-Identifier: Apache-2.0

//! 5L03 (H). Layout adapter `noop`.

use crate::adapter::ty_after;
use crate::layout::{Laid, Tensors};
use crate::resolved::VarEnv;
use crate::schema::Adapter;
use konyok_core::Result;

/// 5L03. `reshape` (new shape, same data); `transform`, `transpose(false)`, an identity `permute` (unchanged).
pub(crate) fn apply(
    a: &Adapter,
    x: Laid,
    _file: &[u8],
    _src: &str,
    _t: &dyn Tensors,
) -> Result<Laid> {
    let ty = match a {
        Adapter::Reshape(_) => ty_after(&x.ty, a, &VarEnv::default())?,
        _ => x.ty,
    };
    Ok(Laid { ty, data: x.data })
}
