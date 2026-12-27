// SPDX-License-Identifier: Apache-2.0

//! Layout adapters (2.1 `Adapter`, 2.5): the tensor type after each. Module root (contract):
//! the dispatcher routes each arm to its task. Expressions use `Limits::DEFAULT`.

use crate::resolved::{Env, TensorTy};
use crate::schema::Adapter;
use konyok_core::{GgmlType, Result};

mod a;
mod b;

pub use a::ty_after_a;
pub use b::ty_after_b;

/// The type of a tensor of type `ty` after adapter `a`.
pub fn ty_after(ty: &TensorTy, a: &Adapter, env: &dyn Env) -> Result<TensorTy> {
    match a {
        Adapter::Split { .. }
        | Adapter::Reshape(_)
        | Adapter::Transpose(_)
        | Adapter::Permute(_) => ty_after_a(ty, a, env),
        Adapter::Concat(_) | Adapter::Dequant(_) | Adapter::Scale(_) | Adapter::Transform(_) => {
            ty_after_b(ty, a, env)
        }
    }
}

/// The type after a whole `via` chain, left to right.
pub fn chain(ty: &TensorTy, via: &[Adapter], env: &dyn Env) -> Result<TensorTy> {
    let mut t = ty.clone();
    for a in via {
        t = ty_after(&t, a, env)?;
    }
    Ok(t)
}

/// A plain (non-block) float type: `f32`, `f16`, `bf16`.
pub fn is_plain(t: GgmlType) -> bool {
    t == GgmlType::F32 || t == GgmlType::F16 || t == GgmlType::BF16
}
