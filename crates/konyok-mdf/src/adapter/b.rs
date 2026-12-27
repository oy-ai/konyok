// SPDX-License-Identifier: Apache-2.0

//! M1-23 (H). Adapters concat, dequant, scale, transform.

use super::{chain, is_plain};
use crate::resolved::{Env, TensorTy};
use crate::schema::{Adapter, DequantTo, TensorSpec};
use konyok_core::{Error, GgmlType, Result};
use konyok_loader::transform::TransformRegistry;

/// Innermost-dim block size of `q8_0` (the spec's multiple-of-32 rule).
const Q8_0_BLOCK: u64 = 32;

/// M1-23. `ty` after `a` (only the four arms below; others → `Error::Internal`).
/// * `concat(list)`: each entry's name expanded (`env.expand`), typed by `env.tensor_ty`
///   (missing → error naming it) and taken through its own `via` ([`super::chain`]); every
///   part must have `ty`'s ggml type, rank and dims except dim 0; result: dim 0 = the checked sum
///   of `ty`'s and every part's dim 0.
/// * `dequant(to)`: same shape, type `F32`, `F16` or `Q8_0`; `q8_0` needs the innermost dim to
///   be a multiple of 32.
/// * `scale(t)`: `ty` must be plain ([`super::is_plain`]); the scale tensor (expanded,
///   `env.tensor_ty`) must have shape `[shape[0]]`; result unchanged.
/// * `transform(id)`: `konyok_loader::transform::TransformRegistry::get(id)` must exist, else
///   `Error::Unsupported` naming it; result unchanged.
///
/// Other errors are `Error::Format`.
pub fn ty_after_b(ty: &TensorTy, a: &Adapter, env: &dyn Env) -> Result<TensorTy> {
    match a {
        Adapter::Concat(parts) => concat(ty, parts, env),
        Adapter::Dequant(to) => dequant(ty, *to),
        Adapter::Scale(spec) => scale(ty, spec, env),
        Adapter::Transform(id) => transform(ty, id),
        other => Err(Error::Internal(format!(
            "ty_after_b called with a non-b adapter: {other:?}"
        ))),
    }
}

/// The expanded name, its type, and the type after the part's own `via` chain.
fn part_ty(spec: &TensorSpec, env: &dyn Env) -> Result<(String, TensorTy)> {
    let full = spec.full();
    let name = env.expand(&full.name)?;
    let ty = env
        .tensor_ty(&name)
        .ok_or_else(|| Error::Format(format!("tensor {name} not found")))?;
    let ty = chain(&ty, &full.via, env)?;
    Ok((name, ty))
}

fn concat(ty: &TensorTy, parts: &[TensorSpec], env: &dyn Env) -> Result<TensorTy> {
    let rank = ty.shape.len();
    let Some(&first) = ty.shape.first() else {
        return Err(Error::Format("concat needs a tensor of rank >= 1".into()));
    };
    if parts.is_empty() {
        return Err(Error::Format("concat needs at least one part".into()));
    }
    let mut dim0 = first;
    for spec in parts {
        let (name, pty) = part_ty(spec, env)?;
        let same_tail = pty.shape.len() == rank && pty.shape.get(1..) == ty.shape.get(1..);
        if pty.ggml != ty.ggml || !same_tail {
            return Err(Error::Format(format!(
                "concat part {name} is {:?} {:?}, want {:?} {:?} except dim 0",
                pty.ggml, pty.shape, ty.ggml, ty.shape
            )));
        }
        let d = pty.shape.first().copied().unwrap_or(0);
        dim0 = dim0
            .checked_add(d)
            .ok_or_else(|| Error::Format("concat dim 0 overflows".into()))?;
    }
    let mut shape = ty.shape.clone();
    if let Some(d) = shape.first_mut() {
        *d = dim0;
    }
    Ok(TensorTy {
        shape,
        ggml: ty.ggml,
    })
}

fn dequant(ty: &TensorTy, to: DequantTo) -> Result<TensorTy> {
    let ggml = match to {
        DequantTo::F32 => GgmlType::F32,
        DequantTo::F16 => GgmlType::F16,
        DequantTo::Q8_0 => {
            let inner = ty.shape.last().copied().unwrap_or(0);
            if inner == 0 || inner % Q8_0_BLOCK != 0 {
                return Err(Error::Format(format!(
                    "dequant to q8_0 needs the innermost dim a multiple of {Q8_0_BLOCK}, got {inner}"
                )));
            }
            GgmlType::Q8_0
        }
    };
    Ok(TensorTy {
        shape: ty.shape.clone(),
        ggml,
    })
}

fn scale(ty: &TensorTy, spec: &TensorSpec, env: &dyn Env) -> Result<TensorTy> {
    if !is_plain(ty.ggml) {
        return Err(Error::Format(format!(
            "scale needs a plain type, got {:?}",
            ty.ggml
        )));
    }
    let Some(&d0) = ty.shape.first() else {
        return Err(Error::Format("scale needs a tensor of rank >= 1".into()));
    };
    let (name, sty) = part_ty(spec, env)?;
    if sty.shape != [d0] {
        return Err(Error::Format(format!(
            "scale tensor {name} has shape {:?}, want [{d0}]",
            sty.shape
        )));
    }
    Ok(ty.clone())
}

fn transform(ty: &TensorTy, id: &str) -> Result<TensorTy> {
    if TransformRegistry::get(id).is_none() {
        return Err(Error::Unsupported(format!(
            "transform {id} is not registered"
        )));
    }
    Ok(ty.clone())
}
