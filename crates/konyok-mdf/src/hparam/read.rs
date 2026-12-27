// SPDX-License-Identifier: Apache-2.0

//! M1-10 (H). Read one hparam.

use crate::limits::Limits;
use crate::resolved::{TensorIndex, Val};
use crate::schema::{HParam, HType, ScalarTy};
use konyok_core::{Error, Result};
use konyok_loader::{MetaValue, Metadata};

/// M1-10. The value of hparam `name` (`name` only appears in messages).
///
/// `HParam::Key`:
/// * `key` with every `{a}` replaced by `arch`; any other `{` or `}` → error.
/// * Metadata → `Val`: `Int` → `Int`; `UInt` → `Int` (> i64::MAX → error); `Float` → `Float`
///   (non-finite → error); `Bool`, `Str`; `Array` → `List` (more than `lim.max_list`
///   elements → error, checked before the list is built; with `len: [lo, hi]` the cap is
///   `max(hi, lim.max_list)`, and `hi` > `lim.max_map` → error; nested arrays → error).
/// * `value` (an override set on this form) → it, before metadata and `default`.
/// * Absent key → `default` (`Val::from_node`; a null or map default → error); absent with no
///   default → error naming `name` and the key.
/// * `type` (checked on metadata and default alike): `uint` = `Int` ≥ 0; `int` = `Int`;
///   `float` = `Float`, or `Int` converted to `Float`; `bool`; `str`; `[uint]` / `[int]` /
///   `[float]` = a `List` whose every element passes the scalar rule (converted likewise);
///   `[bool]` and `[str]` → error. No `type`: the value as read.
/// * Bounds, per number (each element for a list): `min` ≤ v ≤ `max` when given; an `Int`
///   without `max` must be ≤ `lim.max_dim` (V3 dims ≤ 2^20).
/// * `len: [lo, hi]`: the value must be a `List` with lo ≤ len ≤ hi.
/// * `per_layer: true`: the value must be a `List` (its length is checked by [`super::finish`]).
///
/// `HParam::ShapeOf { shape_of, dim, default, .. }`: `{a}` replaced as above; `Int(shape[dim])`
/// (dim out of range → error); a tensor absent from `ti` → `default`, else error. The caller
/// passes the header of the spec's `src` ([`src`]). `HParam::Value { value }`: `Val::from_node`.
///
/// All errors are `Error::Format` and name `name`.
pub fn read(
    name: &str,
    spec: &HParam,
    arch: &str,
    meta: &Metadata,
    ti: &TensorIndex,
    lim: &Limits,
) -> Result<Val> {
    match spec {
        HParam::Key {
            key,
            ty,
            default,
            min,
            max,
            len,
            per_layer,
            value,
            ..
        } => {
            if let Some(HType::List([ScalarTy::Bool | ScalarTy::Str])) = ty {
                return Err(fail(name, "[bool] and [str] are not readable"));
            }
            let k = subst(name, key, arch)?;
            let cap = match len {
                Some([_, hi]) if *hi > lim.max_map as u64 => {
                    return Err(fail(name, format!("len {hi} exceeds {}", lim.max_map)));
                }
                Some([_, hi]) => lim.max_list.max(*hi as usize),
                None => lim.max_list,
            };
            let mut v = match (value, meta.get(&k)) {
                (Some(node), _) => Val::from_node(node)
                    .ok_or_else(|| fail(name, "a null or map value is not a value"))?,
                (None, Some(mv)) => from_meta(name, mv, cap)?,
                (None, None) => match default {
                    Some(node) => Val::from_node(node)
                        .ok_or_else(|| fail(name, "a null or map default is not a value"))?,
                    None => return Err(fail(name, format!("key {k:?} absent and no default"))),
                },
            };
            if let Some(t) = ty {
                v = convert(name, v, t)?;
            }
            check_bounds(name, &v, *min, *max, lim)?;
            if let Some(r) = len {
                let [lo, hi] = *r;
                let n = v
                    .as_list()
                    .ok_or_else(|| fail(name, format!("key {k:?} must be a list for len")))?
                    .len() as u64;
                if n < lo || n > hi {
                    return Err(fail(
                        name,
                        format!("length {n} of {k:?} not in [{lo}, {hi}]"),
                    ));
                }
            }
            if *per_layer && v.as_list().is_none() {
                return Err(fail(name, format!("per_layer key {k:?} must be a list")));
            }
            Ok(v)
        }
        HParam::ShapeOf {
            shape_of,
            dim,
            default,
            ..
        } => {
            let t = subst(name, shape_of, arch)?;
            let Some(info) = ti.get(&t) else {
                return match default {
                    Some(node) => Val::from_node(node)
                        .ok_or_else(|| fail(name, "a null or map default is not a value")),
                    None => Err(fail(name, format!("tensor {t:?} not found"))),
                };
            };
            let n = *info
                .ty
                .shape
                .get(*dim as usize)
                .ok_or_else(|| fail(name, format!("dim {dim} out of range for {t:?}")))?;
            let n = i64::try_from(n).map_err(|_| fail(name, format!("dim of {t:?} too large")))?;
            Ok(Val::Int(n))
        }
        HParam::Value { value } => {
            Val::from_node(value).ok_or_else(|| fail(name, "a null or map value is not a value"))
        }
    }
}

/// The source a spec reads (`src`, default `main`).
pub fn src(spec: &HParam) -> &str {
    match spec {
        HParam::Key { src: Some(s), .. } | HParam::ShapeOf { src: Some(s), .. } => s,
        _ => "main",
    }
}

fn fail(name: &str, msg: impl std::fmt::Display) -> Error {
    Error::Format(format!("hparam {name:?}: {msg}"))
}

/// `tmpl` with every `{a}` replaced by `arch`; any other brace is an error.
fn subst(name: &str, tmpl: &str, arch: &str) -> Result<String> {
    let s = tmpl.replace("{a}", arch);
    if s.contains(['{', '}']) {
        return Err(fail(
            name,
            format!("key {tmpl:?} has a placeholder other than {{a}}"),
        ));
    }
    Ok(s)
}

/// One metadata value; an array of at most `cap` elements becomes a list of scalars.
fn from_meta(name: &str, mv: &MetaValue, cap: usize) -> Result<Val> {
    match mv {
        MetaValue::Array(items) => {
            if items.len() > cap {
                return Err(fail(
                    name,
                    format!("array of {} elements exceeds {cap}", items.len()),
                ));
            }
            items
                .iter()
                .map(|x| scalar_meta(name, x))
                .collect::<Result<Vec<_>>>()
                .map(Val::List)
        }
        x => scalar_meta(name, x),
    }
}

fn scalar_meta(name: &str, mv: &MetaValue) -> Result<Val> {
    match mv {
        MetaValue::Bool(b) => Ok(Val::Bool(*b)),
        MetaValue::Int(i) => Ok(Val::Int(*i)),
        MetaValue::UInt(u) => i64::try_from(*u)
            .map(Val::Int)
            .map_err(|_| fail(name, format!("{u} exceeds i64::MAX"))),
        MetaValue::Float(x) if x.is_finite() => Ok(Val::Float(*x)),
        MetaValue::Float(_) => Err(fail(name, "non-finite float")),
        MetaValue::Str(s) => Ok(Val::Str(s.clone())),
        MetaValue::Array(_) => Err(fail(name, "nested array")),
    }
}

/// The `type` rule: a scalar, or a list whose elements each pass the scalar rule.
fn convert(name: &str, v: Val, t: &HType) -> Result<Val> {
    match (t, v) {
        (HType::Scalar(s), v) => {
            scalar(*s, v).ok_or_else(|| fail(name, format!("value is not {s:?}")))
        }
        (HType::List([s]), Val::List(items)) => items
            .into_iter()
            .map(|x| scalar(*s, x).ok_or_else(|| fail(name, format!("element is not {s:?}"))))
            .collect::<Result<Vec<_>>>()
            .map(Val::List),
        (HType::List(_), _) => Err(fail(name, "value is not a list")),
    }
}

/// `v` as type `s`, if it is one (an `Int` converts to `Float`).
fn scalar(s: ScalarTy, v: Val) -> Option<Val> {
    match (s, v) {
        (ScalarTy::Uint, Val::Int(i)) if i >= 0 => Some(Val::Int(i)),
        (ScalarTy::Int, Val::Int(i)) => Some(Val::Int(i)),
        (ScalarTy::Float, Val::Float(x)) => Some(Val::Float(x)),
        (ScalarTy::Float, Val::Int(i)) => Some(Val::Float(i as f64)),
        (ScalarTy::Bool, Val::Bool(b)) => Some(Val::Bool(b)),
        (ScalarTy::Str, Val::Str(x)) => Some(Val::Str(x)),
        _ => None,
    }
}

/// `min` / `max` per number, and the `max_dim` default for an `Int` without `max`.
fn check_bounds(
    name: &str,
    v: &Val,
    min: Option<f64>,
    max: Option<f64>,
    lim: &Limits,
) -> Result<()> {
    match v {
        Val::Int(i) => {
            if max.is_none() && *i > lim.max_dim {
                return Err(fail(
                    name,
                    format!("{i} exceeds the dimension bound {}", lim.max_dim),
                ));
            }
            check_num(name, *i as f64, min, max)
        }
        Val::Float(x) => check_num(name, *x, min, max),
        Val::List(items) => items
            .iter()
            .try_for_each(|x| check_bounds(name, x, min, max, lim)),
        Val::Bool(_) | Val::Str(_) => Ok(()),
    }
}

fn check_num(name: &str, x: f64, min: Option<f64>, max: Option<f64>) -> Result<()> {
    if let Some(lo) = min
        && x < lo
    {
        return Err(fail(name, format!("{x} below min {lo}")));
    }
    if let Some(hi) = max
        && x > hi
    {
        return Err(fail(name, format!("{x} above max {hi}")));
    }
    Ok(())
}

/// Kani bounded proofs (`tools/gates/kani.sh`): the V3 limits on hostile GGUF metadata.
#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use konyok_loader::gguf::kani_support::*;

    fn any_meta(float: bool) -> MetaValue {
        match kani::any::<u8>() % 5 {
            0 => MetaValue::Bool(kani::any()),
            1 => MetaValue::Int(kani::any()),
            2 => MetaValue::UInt(kani::any()),
            3 if float => MetaValue::Float(kani::any()),
            _ => MetaValue::Array(Vec::new()),
        }
    }

    /// A metadata array of 2 of any scalar against any `max_list`: no panic, and what is
    /// accepted has at most `max_list` elements, none of them a list or above i64::MAX.
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(3)]
    fn meta_array_within_max_list() {
        let n = 2u8;
        let mv = MetaValue::Array(vec![any_meta(false), any_meta(false)]);
        let lim = Limits {
            max_list: usize::from(kani::any::<u8>() % 3),
            ..Limits::DEFAULT
        };
        match ok(from_meta("h", &mv, lim.max_list)) {
            Some(Val::List(items)) => {
                assert!(items.len() <= lim.max_list && items.len() == usize::from(n));
                assert!(!items.iter().any(|x| matches!(x, Val::List(_))));
                std::mem::forget(items);
            }
            Some(v) => {
                std::mem::forget(v);
                panic!("an array read as a scalar");
            }
            None => {}
        }
        std::mem::forget(mv);
    }

    /// One metadata integer (signed or not, any value): read as an `Int` exactly when it fits
    /// i64. (The `max_dim` / `min` / `max` check converts to f64; with a symbolic i64 that runs
    /// CBMC out of memory, so it is left to the unit tests.)
    #[kani::proof]
    #[kani::stub(std::fmt::format, no_format)]
    #[kani::stub(std::str::from_utf8, utf8_ascii)]
    #[kani::unwind(3)]
    fn meta_int_fits_i64() {
        let mv = if kani::any() {
            MetaValue::Int(kani::any())
        } else {
            MetaValue::UInt(kani::any())
        };
        let fits = !matches!(mv, MetaValue::UInt(u) if u > i64::MAX as u64);
        match ok(from_meta("h", &mv, 0)) {
            Some(Val::Int(_)) => assert!(fits),
            Some(v) => {
                std::mem::forget(v);
                panic!("an integer read as another kind");
            }
            None => assert!(!fits),
        }
    }
}
