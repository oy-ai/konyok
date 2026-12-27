// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O; H tasks never edit this file): attr readers and type / value helpers shared by
//! the bricks. Every refusal is `Error::Format` naming the attr or input.

use konyok_core::{Error, Result};
use konyok_ir::ty::{HostVal, HostW};
use konyok_ir::{Dim, VKind, VTy};
use konyok_mdf::resolved::{AttrVal, Val};

pub use konyok_ir::ty::Attrs;

/// What a brick file (`src/bricks/<id>.rs`, task T-B) imports: `use crate::attr::prelude::*;`.
pub mod prelude {
    pub use konyok_core::{Plugin, Result};
    pub use konyok_ir::ty::{
        Attrs, HostState, HostVal, HostW, RowsPlace, RowsUse, SeqRows, Sig, StateKind, VTy, WTy,
    };
    pub use konyok_ir::{Brick, BrickRegistry, Dim, VKind};
    pub use konyok_mdf::resolved::{AttrVal, Val};
}

/// `Error::Format(msg)`.
pub fn bad(msg: impl Into<String>) -> Error {
    Error::Format(msg.into())
}

/// Refuse any attr whose name is not in `names`.
pub fn only(a: &Attrs, names: &[&str]) -> Result<()> {
    match a.0.iter().find(|(k, _)| !names.contains(&k.as_str())) {
        Some((k, _)) => Err(bad(format!("unknown attr `{k}` (known: {names:?})"))),
        None => Ok(()),
    }
}

/// A required attr.
pub fn need<T>(v: Option<T>, k: &str) -> Result<T> {
    v.ok_or_else(|| bad(format!("attr `{k}` is required")))
}

/// An integer attr in `lo..=hi`; `None` when absent.
pub fn int(a: &Attrs, k: &str, lo: i64, hi: i64) -> Result<Option<i64>> {
    match a.get(k) {
        None => Ok(None),
        Some(AttrVal::Val(Val::Int(v))) if (lo..=hi).contains(v) => Ok(Some(*v)),
        Some(v) => Err(bad(format!(
            "attr `{k}` = {v:?}: want an integer in {lo}..={hi}"
        ))),
    }
}

/// A finite number (an integer is promoted); `None` when absent.
pub fn num(a: &Attrs, k: &str) -> Result<Option<f64>> {
    match a.get(k) {
        None => Ok(None),
        Some(AttrVal::Val(Val::Float(v))) if v.is_finite() => Ok(Some(*v)),
        Some(AttrVal::Val(Val::Int(v))) => Ok(Some(*v as f64)),
        Some(v) => Err(bad(format!("attr `{k}` = {v:?}: want a number"))),
    }
}

/// A boolean attr; `None` when absent.
pub fn flag(a: &Attrs, k: &str) -> Result<Option<bool>> {
    match a.get(k) {
        None => Ok(None),
        Some(AttrVal::Val(Val::Bool(v))) => Ok(Some(*v)),
        Some(v) => Err(bad(format!("attr `{k}` = {v:?}: want true or false"))),
    }
}

/// The text of a word attr (a literal or a string); `None` when absent.
pub fn text<'a>(a: &'a Attrs, k: &str) -> Result<Option<&'a str>> {
    match a.get(k) {
        None => Ok(None),
        Some(AttrVal::Lit(s) | AttrVal::Val(Val::Str(s))) => Ok(Some(s)),
        Some(v) => Err(bad(format!("attr `{k}` = {v:?}: want a word"))),
    }
}

/// A word attr that must be one of `allowed`; `None` when absent.
pub fn word(a: &Attrs, k: &str, allowed: &[&'static str]) -> Result<Option<&'static str>> {
    match text(a, k)? {
        None => Ok(None),
        Some(s) => allowed
            .iter()
            .find(|w| **w == s)
            .copied()
            .map(Some)
            .ok_or_else(|| bad(format!("attr `{k}` = {s}: want one of {allowed:?}"))),
    }
}

/// A list of integers in `lo..=hi`; `None` when absent.
pub fn ints(a: &Attrs, k: &str, lo: i64, hi: i64) -> Result<Option<Vec<i64>>> {
    let refuse = || {
        bad(format!(
            "attr `{k}`: want a list of integers in {lo}..={hi}"
        ))
    };
    match a.get(k) {
        None => Ok(None),
        Some(AttrVal::Val(Val::List(vs))) => vs
            .iter()
            .map(|v| match v {
                Val::Int(i) if (lo..=hi).contains(i) => Ok(*i),
                _ => Err(refuse()),
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
        Some(_) => Err(refuse()),
    }
}

/// `ins` has exactly `want.len()` values of these kinds, in order.
pub fn kinds(op: &str, ins: &[VTy], want: &[VKind]) -> Result<()> {
    if ins.len() != want.len() || ins.iter().zip(want).any(|(t, k)| t.kind != *k) {
        let got: Vec<VKind> = ins.iter().map(|t| t.kind).collect();
        return Err(bad(format!("{op}: inputs {got:?}, want {want:?}")));
    }
    Ok(())
}

/// The constant dims after the leading `T` (refuses a type that does not start with `T`, has
/// another `T`, or has no dim after it).
pub fn row(t: &VTy) -> Result<Vec<u32>> {
    match t.dims.split_first() {
        Some((Dim::T, rest)) if !rest.is_empty() => rest
            .iter()
            .map(|d| match d {
                Dim::C(c) => Ok(*c),
                Dim::T => Err(bad(format!("{t:?}: only the first dim may be T"))),
            })
            .collect(),
        _ => Err(bad(format!(
            "{t:?}: want [T, ..] with at least one more dim"
        ))),
    }
}

/// The product of [`row`] (overflow refused).
pub fn row_len(t: &VTy) -> Result<u64> {
    row(t)?
        .iter()
        .try_fold(1u64, |p, &d| p.checked_mul(u64::from(d)))
        .ok_or_else(|| bad(format!("{t:?}: row size overflows")))
}

/// `kind[T, row..]`.
pub fn ty(kind: VKind, row: &[u32]) -> VTy {
    let mut t = VTy::new(kind, &[Dim::T]);
    t.dims.extend(row.iter().map(|&c| Dim::C(c)));
    t
}

/// The whole weight as f32 (decoded through konyok-quant), `Π shape` values.
pub fn weight(w: &HostW<'_>) -> Result<Vec<f32>> {
    let n = w
        .shape
        .iter()
        .try_fold(1usize, |p, &d| p.checked_mul(usize::try_from(d).ok()?))
        .ok_or_else(|| bad(format!("weight shape {:?} overflows", w.shape)))?;
    konyok_quant::decode_row(konyok_quant::format_for_ggml(w.ggml)?, w.bytes, n)
}

/// Shape and data of an f32 value, else refuse.
pub fn f32s(v: &HostVal) -> Result<(&[usize], &[f32])> {
    match v {
        HostVal::F32 { shape, data } => Ok((shape, data)),
        _ => Err(bad("want an f32 value")),
    }
}

/// Shape and data of a u32 value, else refuse.
pub fn u32s(v: &HostVal) -> Result<(&[usize], &[u32])> {
    match v {
        HostVal::U32 { shape, data } => Ok((shape, data)),
        _ => Err(bad("want a u32 value")),
    }
}
