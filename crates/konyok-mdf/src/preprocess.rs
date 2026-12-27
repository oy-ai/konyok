// SPDX-License-Identifier: Apache-2.0

//! M1-46 (H). The `preprocess` section of a vision MDF (§2.9), checked before any image is read.

use crate::expr::eval_str;
use crate::limits::Limits;
use crate::resolved::{HParams, PreGeom, Val};
use crate::schema::{ExprText, PlanKind, Preprocess, RoundTo, V3};
use konyok_core::{Error, Result};

fn field_err(field: &str, msg: impl std::fmt::Display) -> Error {
    Error::Format(format!("preprocess.{field}: {msg}"))
}

/// Evaluate one expression; any failure names `field`.
fn ev(field: &str, e: &ExprText, hp: &HParams, lim: &Limits) -> Result<Val> {
    eval_str(&e.0, hp, lim).map_err(|err| field_err(field, format!("{:?}: {err}", e.0)))
}

/// An `Int` in `lo..=hi`, else a `Format` error naming `field`.
fn int_in(field: &str, e: &ExprText, hp: &HParams, lim: &Limits, lo: i64, hi: i64) -> Result<i64> {
    match ev(field, e, hp, lim)? {
        Val::Int(v) if (lo..=hi).contains(&v) => Ok(v),
        v => Err(field_err(
            field,
            format!("{v:?} is not an integer in {lo}..={hi}"),
        )),
    }
}

/// Three finite numbers (stored as f32); none zero when `nonzero`.
fn v3(field: &str, v: &V3, hp: &HParams, lim: &Limits, nonzero: bool) -> Result<[f32; 3]> {
    let vals: Vec<Val> = match v {
        V3::List(items) => items
            .iter()
            .map(|e| ev(field, e, hp, lim))
            .collect::<Result<_>>()?,
        V3::One(e) => match ev(field, e, hp, lim)? {
            Val::List(l) => l,
            other => return Err(field_err(field, format!("{other:?} is not a list of 3"))),
        },
    };
    if vals.len() != 3 {
        return Err(field_err(
            field,
            format!("{} values, expected 3", vals.len()),
        ));
    }
    let mut out = [0f32; 3];
    for (o, val) in out.iter_mut().zip(&vals) {
        let g = val
            .as_f64()
            .map(|f| f as f32)
            .filter(|g| g.is_finite())
            .ok_or_else(|| field_err(field, format!("{val:?} is not a finite number")))?;
        if nonzero && g == 0.0 {
            return Err(field_err(field, "every value must be non-zero"));
        }
        *o = g;
    }
    Ok(out)
}

/// M1-46. Evaluate every expression with `hp` ([`crate::expr::eval_str`], `lim`) and check:
/// * `patch`: `Int` in `1..=1024`; `merge` (default 1): `Int` in `1..=8`;
/// * `max_pixels` (default `lim.max_pixels`): `Int` ≤ `lim.max_pixels`, and for `smart_resize`
///   ≥ `(patch * merge)^2` (checked first, naming `max_pixels`); then `min_pixels` (default 0): an
///   `Int` in `0..=max_pixels` (naming `min_pixels`);
/// * `max_tokens` (default `lim.max_image_tokens`): `Int` in `1..=lim.max_image_tokens`;
/// * `tiles`: required by plans `tiles` and `fixed`, refused by the others; `size` an `Int` > 0
///   and a multiple of `patch * merge`; `max` an `Int` in `1..=lim.max_tiles`;
/// * `normalize.mean` / `.std`: `V3::One` must yield a `List` of 3 numbers, `V3::List` must hold
///   3 expressions yielding numbers; all finite; every `std` ≠ 0; stored as f32;
///   `round: bf16` → `round_bf16`.
///
/// All errors are `Error::Format` naming the field (`patch`, `merge`, `min_pixels`,
/// `max_pixels`, `max_tokens`, `tiles`, `mean`, `std`).
pub fn check(p: &Preprocess, hp: &HParams, lim: &Limits) -> Result<PreGeom> {
    let patch = int_in("patch", &p.patch, hp, lim, 1, 1024)? as u32;
    let merge = match &p.merge {
        Some(e) => int_in("merge", e, hp, lim, 1, 8)? as u32,
        None => 1,
    };
    let unit = i64::from(patch) * i64::from(merge);

    let max_pixels = match &p.max_pixels {
        Some(e) => int_in("max_pixels", e, hp, lim, 1, lim.max_pixels as i64)? as u64,
        None => lim.max_pixels,
    };
    if p.plan == PlanKind::SmartResize && max_pixels < (unit * unit) as u64 {
        return Err(field_err(
            "max_pixels",
            format!("{max_pixels} is below (patch*merge)^2 = {}", unit * unit),
        ));
    }
    let min_pixels = match &p.min_pixels {
        Some(e) => int_in("min_pixels", e, hp, lim, 0, max_pixels as i64)? as u64,
        None => 0,
    };
    let max_tokens = match &p.max_tokens {
        Some(e) => int_in("max_tokens", e, hp, lim, 1, lim.max_image_tokens as i64)? as u64,
        None => lim.max_image_tokens,
    };

    let needs_tiles = matches!(p.plan, PlanKind::Tiles | PlanKind::Fixed);
    let (tile_size, tile_max, overview) = match (&p.tiles, needs_tiles) {
        (None, true) => return Err(field_err("tiles", "this plan needs a tiles block")),
        (Some(_), false) => {
            return Err(field_err(
                "tiles",
                "only the tiles and fixed plans take a tiles block",
            ));
        }
        (None, false) => (0, 0, false),
        (Some(t), true) => {
            let size = match ev("tiles.size", &t.size, hp, lim)? {
                Val::Int(v) if v > 0 && v % unit == 0 && v <= i64::from(u32::MAX) => v as u32,
                v => {
                    return Err(field_err(
                        "tiles.size",
                        format!("{v:?} is not an integer > 0 and a multiple of {unit}"),
                    ));
                }
            };
            let max = int_in("tiles.max", &t.max, hp, lim, 1, i64::from(lim.max_tiles))? as u32;
            (size, max, t.overview)
        }
    };

    let mean = v3("mean", &p.normalize.mean, hp, lim, false)?;
    let std = v3("std", &p.normalize.std, hp, lim, true)?;

    Ok(PreGeom {
        plan: p.plan,
        patch,
        merge,
        min_pixels,
        max_pixels,
        max_tokens,
        filter: p.resize.filter,
        pad: p.resize.pad,
        tile_size,
        tile_max,
        overview,
        mean,
        std,
        round_bf16: p.normalize.round == Some(RoundTo::Bf16),
        half_even: p.half_even,
    })
}
