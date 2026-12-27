// SPDX-License-Identifier: Apache-2.0

//! M1-12 (H). Per-layer kinds (port of the layer-kind part of
//! `konyok_loader::arch::ArchSpec::resolve`, + `from_list`, `from_chars`).

use crate::expr::eval_str;
use crate::limits::Limits;
use crate::resolved::{HParams, Val};
use crate::schema::{Kinds, KindsOf};
use konyok_core::{Error, Result};
use konyok_loader::{MetaValue, Metadata};

/// M1-12. One kind per layer.
///
/// * `count`: [`crate::expr::eval_str`] with `hp` → `Int` in `0..=lim.max_layers`, else error.
/// * `uniform`: every layer that kind.
/// * `periodic`: `period` and `phase` evaluate to `Int`; `period ≤ 0` → error; layer `i` is
///   `kind` when `i % period == phase.rem_euclid(period)`, else `otherwise`.
/// * Metadata keys may hold `{a}` (= `general.architecture` of `meta`; absent → error).
/// * `from_bools`: an array of bools at least `count` long (the first `count` are used); a
///   missing key, a shorter array or a non-bool → error.
/// * `from_list`: an array of non-negative ints; layer `i` is `kind` when `i` is in it, else
///   `otherwise`; an element ≥ `count` or negative → error.
/// * `from_chars`: a string at least `count` chars long; char `i` → `map` (keys are single
///   chars; a longer key → error); a char not in `map` → error naming it and the layer.
///
/// All errors are `Error::Format`.
pub fn resolve(k: &Kinds, hp: &HParams, meta: &Metadata, lim: &Limits) -> Result<Vec<String>> {
    let count = layer_count(&k.count.0, hp, lim)?;
    match &k.of {
        KindsOf::Uniform(kind) => Ok(vec![kind.clone(); count]),
        KindsOf::Periodic {
            period,
            phase,
            kind,
            otherwise,
        } => {
            let period = int_expr(&period.0, hp, lim)?;
            if period <= 0 {
                return Err(Error::Format(format!(
                    "periodic: period must be positive, got {period}"
                )));
            }
            let phase = int_expr(&phase.0, hp, lim)?.rem_euclid(period);
            Ok((0..count)
                .map(|i| {
                    if i as i64 % period == phase {
                        kind.clone()
                    } else {
                        otherwise.clone()
                    }
                })
                .collect())
        }
        KindsOf::FromBools {
            key,
            if_true,
            if_false,
        } => {
            let key = key_of(key, meta)?;
            let arr = prefix(array(meta, &key)?, count, &key)?;
            arr.iter()
                .map(|v| {
                    v.as_bool()
                        .map(|b| if b { if_true.clone() } else { if_false.clone() })
                        .ok_or_else(|| {
                            Error::Format(format!("from_bools: {key:?} holds a non-bool"))
                        })
                })
                .collect()
        }
        KindsOf::FromList {
            key,
            kind,
            otherwise,
        } => {
            let key = key_of(key, meta)?;
            let mut hit = vec![false; count];
            for v in array(meta, &key)? {
                let idx = match v {
                    MetaValue::UInt(x) => usize::try_from(*x).ok(),
                    MetaValue::Int(x) => usize::try_from(*x).ok(),
                    _ => None,
                }
                .ok_or_else(|| {
                    Error::Format(format!("from_list: {key:?} holds a non-index element"))
                })?;
                if idx >= count {
                    return Err(Error::Format(format!(
                        "from_list: {key:?} names layer {idx}, but there are {count} layers"
                    )));
                }
                hit[idx] = true;
            }
            Ok(hit
                .into_iter()
                .map(|h| if h { kind.clone() } else { otherwise.clone() })
                .collect())
        }
        KindsOf::FromChars { key, map } => {
            let key = key_of(key, meta)?;
            let text = match meta.get(&key) {
                Some(MetaValue::Str(s)) => s,
                _ => {
                    return Err(Error::Format(format!(
                        "from_chars: {key:?} is missing or not a string"
                    )));
                }
            };
            let chars: Vec<char> = text.chars().collect();
            if chars.len() < count {
                return Err(Error::Format(format!(
                    "from_chars: {key:?} has {} chars, needs {count}",
                    chars.len()
                )));
            }
            let mut table: Vec<(char, &str)> = Vec::with_capacity(map.len());
            for (name, kind) in map.iter() {
                let mut it = name.chars();
                match (it.next(), it.next()) {
                    (Some(c), None) => table.push((c, kind)),
                    _ => {
                        return Err(Error::Format(format!(
                            "from_chars: map key {name:?} must be one char"
                        )));
                    }
                }
            }
            chars[..count]
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    table
                        .iter()
                        .find(|(m, _)| m == c)
                        .map(|(_, kind)| kind.to_string())
                        .ok_or_else(|| {
                            Error::Format(format!(
                                "from_chars: no map entry for {c:?} at layer {i}"
                            ))
                        })
                })
                .collect()
        }
    }
}

/// The `count` expression as a layer count in `0..=lim.max_layers`.
fn layer_count(src: &str, hp: &HParams, lim: &Limits) -> Result<usize> {
    let n = int_expr(src, hp, lim)?;
    usize::try_from(n)
        .ok()
        .filter(|&n| n <= lim.max_layers)
        .ok_or_else(|| {
            Error::Format(format!(
                "count {n} is outside 0..={} (from {src:?})",
                lim.max_layers
            ))
        })
}

/// Evaluates `src` and requires an `Int`.
fn int_expr(src: &str, hp: &HParams, lim: &Limits) -> Result<i64> {
    match eval_str(src, hp, lim)? {
        Val::Int(v) => Ok(v),
        other => Err(Error::Format(format!(
            "expected an int from {src:?}, got {other:?}"
        ))),
    }
}

/// Expands `{a}` in a metadata key to the architecture name.
fn key_of(key: &str, meta: &Metadata) -> Result<String> {
    if !key.contains("{a}") {
        return Ok(key.to_string());
    }
    let arch = meta
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .ok_or_else(|| {
            Error::Format(format!(
                "metadata key {key:?} needs general.architecture, which is absent"
            ))
        })?;
    Ok(key.replace("{a}", arch))
}

/// The metadata array at `key`.
fn array<'a>(meta: &'a Metadata, key: &str) -> Result<&'a [MetaValue]> {
    match meta.get(key) {
        Some(MetaValue::Array(v)) => Ok(v),
        Some(_) => Err(Error::Format(format!("{key:?} is not an array"))),
        None => Err(Error::Format(format!("metadata key {key:?} is absent"))),
    }
}

/// The first `count` elements of `arr`; a shorter array is an error.
fn prefix<'a>(arr: &'a [MetaValue], count: usize, key: &str) -> Result<&'a [MetaValue]> {
    if arr.len() < count {
        return Err(Error::Format(format!(
            "{key:?} has {} entries, needs {count}",
            arr.len()
        )));
    }
    Ok(&arr[..count])
}
