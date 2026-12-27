// SPDX-License-Identifier: Apache-2.0

//! 5L01 (H). Plan and realise a bound weight's `via` chain.

use crate::adapter::ty_after;
use crate::layout::{Data, Laid, Planned, Tensors, copies, step, stored_bytes};
use crate::resolved::{BoundWeight, Env, TensorTy, Val};
use konyok_core::{Error, Result};

/// The file tensor of `w`: its name in the source and its type. An absent optional weight is
/// `NotFound`.
fn file_of<'a>(w: &'a BoundWeight, t: &dyn Tensors) -> Result<(&'a str, TensorTy)> {
    let file = w
        .file
        .as_deref()
        .ok_or_else(|| Error::NotFound(w.declared.clone()))?;
    let ty = t
        .ty(&w.src, file)
        .ok_or_else(|| Error::NotFound(format!("{}/{file}", w.src)))?;
    Ok((file, ty))
}

/// The environment of a bound chain: its literals are frozen (no variables), the tensors its
/// `concat` and `scale` adapters name are those of the weight's own source.
struct SourceEnv<'a> {
    source: &'a str,
    tensors: &'a dyn Tensors,
}

impl Env for SourceEnv<'_> {
    fn var(&self, _name: &str) -> Option<Val> {
        None
    }
    fn expand(&self, template: &str) -> Result<String> {
        crate::template::expand(template, &[])
    }
    fn tensor_ty(&self, name: &str) -> Option<TensorTy> {
        self.tensors.ty(self.source, name)
    }
}

/// 5L01. Fold [`crate::adapter::ty_after`] and [`crate::layout::copies`] over `w.via` (frozen
/// literals, the source's tensors); `copy_bytes` = stored bytes of the result if any step copies.
/// An absent optional weight plans as nothing (`Error::NotFound`).
pub fn plan(w: &BoundWeight, t: &dyn Tensors) -> Result<Planned> {
    let (_, mut ty) = file_of(w, t)?;
    stored_bytes(&ty)?;
    let env = SourceEnv {
        source: &w.src,
        tensors: t,
    };
    let mut copied = false;
    for a in &w.via {
        copied |= copies(a, &ty);
        ty = ty_after(&ty, a, &env)?;
    }
    let copy_bytes = if copied { stored_bytes(&ty)? } else { 0 };
    Ok(Planned { ty, copy_bytes })
}

/// 5L01. The file tensor's length must equal [`crate::layout::stored_bytes`] of its type; start
/// at `View { 0, len }`, fold [`crate::layout::step`]; the final length is checked against the
/// stored bytes of the final type.
pub fn realize(w: &BoundWeight, t: &dyn Tensors) -> Result<Laid> {
    let (file, ty) = file_of(w, t)?;
    let bytes = t.bytes(&w.src, file)?;
    let file_bytes = bytes.as_slice();
    let len = stored_bytes(&ty)?;
    if file_bytes.len() as u64 != len {
        return Err(Error::Format(format!(
            "{}/{file}: {} bytes, expected {len}",
            w.src,
            file_bytes.len()
        )));
    }
    let mut x = Laid {
        ty,
        data: Data::View { off: 0, len },
    };
    for a in &w.via {
        x = step(a, x, file_bytes, &w.src, t)?;
    }
    let got = match &x.data {
        Data::View { len, .. } => *len,
        Data::Owned(v) => v.len() as u64,
    };
    let want = stored_bytes(&x.ty)?;
    if got != want {
        return Err(Error::Format(format!(
            "{}/{file}: the chain gives {got} bytes, expected {want}",
            w.src
        )));
    }
    Ok(x)
}

/// 5L01. Sum of `copy_bytes` over `ws`, each (src, file, via) counted once.
pub fn total(ws: &[BoundWeight], t: &dyn Tensors) -> Result<u64> {
    let mut seen: Vec<&BoundWeight> = Vec::new();
    let mut sum = 0u64;
    for w in ws {
        if w.file.is_none()
            || seen
                .iter()
                .any(|s| (&s.src, &s.file, &s.via) == (&w.src, &w.file, &w.via))
        {
            continue;
        }
        seen.push(w);
        sum = sum
            .checked_add(plan(w, t)?.copy_bytes)
            .ok_or_else(|| Error::Format("total copy bytes overflow".into()))?;
    }
    Ok(sum)
}
